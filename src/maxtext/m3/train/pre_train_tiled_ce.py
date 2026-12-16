# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integer-label vocabulary-tiled CE for the m3 `pre_train` bridge.

Composes `utils/vocabulary_tiling.py`'s chunked `custom_vjp` with official m3 losses. The main and
the MTP cross-entropy both run through that one tiling path, so neither materializes a dense
`[batch, seq, vocab]` logits tensor.
"""

import inspect
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from maxtext.utils import vocabulary_tiling


class M3LossOutput(NamedTuple):
  """What a loss path hands the bridge.

  `z_loss_sum` is the single carrier of z-loss between a loss path and the bridge: the masked,
  unnormalized `z_loss_multiplier * logZ**2` sum over valid tokens as it enters the objective, i.e.
  detached iff the path already differentiates its z-loss inside the CE (the tiled path does), so
  the objective ends up with exactly one z-loss gradient. Zeros when the multiplier is 0; None when
  the path produced none.
  """

  total_loss: jax.Array
  metrics: dict[str, jax.Array]
  z_loss_sum: jax.Array | None


# m3 output head is named `lm_head`; extend the official output-head filter.
_M3_OUTPUT_HEAD_PATH_KEYS = (*vocabulary_tiling.OUTPUT_HEAD_PATH_KEYS, "lm_head")
_M3_UNTIED_OUTPUT_HEAD_PATH_KEYS = tuple(
    k for k in _M3_OUTPUT_HEAD_PATH_KEYS if k not in ("token_embedder", "shared_embedding")
)


def _output_head_path_keys(model: Any) -> tuple[str, ...]:
  """Returns output-head path keys, omitting `token_embedder` when `lm_head` is untied.

  With `vocab_tiling_ag_once=True`, including `token_embedder` on untied models (e.g. Qwen3.8-Flash-Next)
  triggers a dead All-Gather of the input embedding table on every tiled CE call (main + MTP).
  """
  cfg = getattr(model, "config", None)
  tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(cfg, "logits_via_embedding", False))
  if not tied and getattr(model, "lm_head", None) is not None:
    return _M3_UNTIED_OUTPUT_HEAD_PATH_KEYS
  return _M3_OUTPUT_HEAD_PATH_KEYS


def _supports_mtp_hidden_states(model: Any) -> bool:
  """Whether the forward accepts `return_mtp_hidden_states`.

  Probing the signature rather than the output matters because models collecting `**kwargs`
  would otherwise swallow the flag and hand back dense MTP logits.
  """
  return "return_mtp_hidden_states" in inspect.signature(type(model).__call__).parameters


def _forward_without_logits(model: Any, input_tokens, positions, segment_ids, *, return_aux: bool, with_mtp: bool):
  """One forward returning `(hidden_states, aux, mtp_hidden_states)` and no logits at all.

  `mtp_hidden_states` is None unless `with_mtp`, in which case the MTP block's hidden states come
  back in place of its logits (`[batch, seq, emb]`, position t predicting token t+1).

  `return_mtp_hidden_states` is only passed when it is needed: a family whose `__call__` declares the
  loss contract but predates that keyword (and collects no `**kwargs`) can still run the tiled path
  for its main CE as long as it has no MTP.
  """
  if with_mtp and not _supports_mtp_hidden_states(model):
    raise ValueError(
        f"num_vocab_tiling > 1 with MTP needs `{type(model).__name__}.__call__` to accept"
        " `return_mtp_hidden_states` and return the MTP block's hidden states instead of logits"
        " (see `Qwen3_8FlashNextModel.__call__`). It does not, and silently computing dense MTP"
        " logits would defeat the tiling; set `mtp_num_layers=0` or `num_vocab_tiling=1` instead."
    )
  forward_kwargs = {"return_mtp_hidden_states": True} if with_mtp else {}
  out = model(
      input_tokens,
      positions,
      segment_ids,
      return_hidden_states=True,
      return_aux=return_aux,
      return_mtp=with_mtp,
      **forward_kwargs,
  )
  if with_mtp:
    # `(aux_dict, hidden_states, mtp_hidden_states)` under return_aux, else the latter two.
    return (out[1], out[0], out[2]) if return_aux else (out[1], None, out[0])
  return (out[1], out[0], None) if return_aux else (out, None, None)


def _mtp_loss_mask(target_mask, target_tokens, segment_ids):
  """Dense-path MTP mask: valid target at t+1 inside the same non-padding document as t."""
  m = (
      target_mask[:, 1:].astype(jnp.float32)
      if target_mask is not None
      else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
  )
  if segment_ids is not None:
    m = m * ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
  return m


def tiled_cross_entropy(
    model: Any,
    input_tokens: jax.Array,
    target_tokens: jax.Array,
    *,
    config: Any,
    loss_module: Any,
    target_mask: jax.Array | None = None,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_coeff: float | None = None,
    mtp_loss_coeff: float | None = None,
    use_mtp: bool = True,
    is_train: bool = True,
    z_loss_multiplier: float,
) -> M3LossOutput:
  """`compute_total_loss`-shaped result with both cross-entropies evaluated in vocab tiles.

  `vocab_tiling_nnx_loss`'s `custom_vjp` holds one chunk's logits and differentiates
  only output-head params; the integer-label CE gradient keeps the objective unchanged.
  `z_loss_multiplier` is required and is the caller's coefficient (the only source: nothing is read
  from `config` for it). The returned z-loss sum is detached because `total_loss` already carries the
  z-loss gradient inside the tiled CE, so the bridge adds it back exactly once.

  Args:
    loss_module: The registered family's module, resolved by the bridge's capability probe.
    z_loss_multiplier: Required z-loss coefficient of the main CE; the MTP CE carries no z-loss,
      matching the dense `compute_total_loss`.

  Returns:
    `M3LossOutput` with `z_loss_sum` = masked, unnormalized, detached z-loss sum (zeros when the
    coefficient is 0).
  """
  if router_aux_coeff is None:
    router_aux_coeff = config.load_balance_loss_weight
  router_aux_coeff = float(router_aux_coeff)

  run_mtp = use_mtp and (model.mtp is not None)
  need_aux = router_aux_coeff > 0.0
  hidden_states, aux, mtp_hidden_states = _forward_without_logits(
      model, input_tokens, positions, segment_ids, return_aux=need_aux, with_mtp=run_mtp
  )

  eff_target_mask = target_mask
  if segment_ids is not None:
    seg_valid = (segment_ids != 0).astype(jnp.float32)
    eff_target_mask = seg_valid if eff_target_mask is None else (eff_target_mask.astype(jnp.float32) * seg_valid)
  eff_mask = jnp.ones_like(target_tokens, dtype=jnp.float32) if eff_target_mask is None else (eff_target_mask != 0)
  total_weights = jnp.sum(eff_mask).astype(jnp.float32)

  head_keys = _output_head_path_keys(model)
  denom = jnp.maximum(total_weights, 1.0)

  mtp_aux_mask = None
  mtp_loss = None
  use_unified_mtp = (
      run_mtp
      and mtp_hidden_states is not None
      and mtp_hidden_states.shape[1] > 1
      and bool(getattr(config, "mtp_unified_vocab_tiling", False))
  )
  if use_unified_mtp:
    mtp_aux_mask = jnp.pad(_mtp_loss_mask(target_mask, target_tokens, segment_ids), ((0, 0), (0, 1)))
    mtp_targets = jnp.pad(target_tokens[:, 1:], ((0, 0), (0, 1)))
    mtp_denom = jnp.maximum(jnp.sum(mtp_aux_mask), 1.0)
    if mtp_loss_coeff is None:
      mtp_loss_coeff = config.mtp_loss_scaling_factor
    eff_mtp_coeff = float(mtp_loss_coeff)
    combined_ce, ce_with_z_sum, z_loss_sum, mtp_sum, _ = vocabulary_tiling.vocab_tiling_nnx_dual_loss(
        model,
        hidden_states,
        {"targets": target_tokens, "targets_segmentation": eff_mask},
        mtp_hidden_states,
        {"targets": mtp_targets, "targets_segmentation": mtp_aux_mask},
        1.0 / denom,
        eff_mtp_coeff / mtp_denom,
        config,
        is_train,
        head_path_keys=head_keys,
        logits_dtype=jnp.float32,
        z_loss_multiplier=z_loss_multiplier,
        mtp_z_loss_multiplier=0.0,
    )
    z_loss = jax.lax.stop_gradient(z_loss_sum) / denom
    # Route gradients through `combined_ce` so main + MTP share ONE lm_head AG and ONE grad_head RS.
    primary_loss = jax.lax.stop_gradient(ce_with_z_sum) / denom - z_loss
    mtp_loss = jax.lax.stop_gradient(mtp_sum) / mtp_denom
    unified_ce_loss = combined_ce - z_loss
  else:
    unified_ce_loss = None
    ce_with_z_sum, z_loss_sum = vocabulary_tiling.vocab_tiling_nnx_loss(
        model,
        hidden_states,
        {"targets": target_tokens, "targets_segmentation": eff_mask},
        config,
        is_train,
        head_path_keys=head_keys,
        logits_dtype=jnp.float32,  # fp32 matches m3 cross_entropy_loss
        z_loss_multiplier=z_loss_multiplier,
    )
    # Reported to the bridge detached: the z-loss gradient already flows through `ce_with_z_sum`.
    z_loss = jax.lax.stop_gradient(z_loss_sum) / denom
    primary_loss = ce_with_z_sum / denom - z_loss

    if run_mtp:
      if mtp_hidden_states.shape[1] <= 1:
        mtp_loss = jnp.array(0.0, dtype=jnp.float32)
        mtp_aux_mask = jnp.zeros_like(target_tokens, dtype=jnp.float32)
      else:
        # Tile the full [batch, seq] MTP rows like the main CE (same tile count and rows). The last
        # position has no t+1 target and is masked out, so the masked mean equals the dense
        # `[:, :-1]` slice and the tile geometry is unchanged.
        mtp_aux_mask = jnp.pad(_mtp_loss_mask(target_mask, target_tokens, segment_ids), ((0, 0), (0, 1)))
        mtp_targets = jnp.pad(target_tokens[:, 1:], ((0, 0), (0, 1)))
        mtp_sum, _ = vocabulary_tiling.vocab_tiling_nnx_loss(
            model,
            mtp_hidden_states,
            {"targets": mtp_targets, "targets_segmentation": mtp_aux_mask},
            config,
            is_train,
            head_path_keys=head_keys,
            logits_dtype=jnp.float32,
            z_loss_multiplier=0.0,
        )
        mtp_loss = mtp_sum / jnp.maximum(jnp.sum(mtp_aux_mask), 1.0)

  router_loss = (
      loss_module.router_load_balancing_loss(
          aux,
          int(model.config.num_experts),
          mask=target_mask,
          mtp_mask=mtp_aux_mask,
          segment_ids=segment_ids,
      )
      if need_aux
      else jnp.array(0.0, dtype=jnp.float32)
  )
  if unified_ce_loss is not None:
    total_loss = unified_ce_loss + router_aux_coeff * router_loss
    metrics = {
        "total_loss": total_loss,
        "primary_loss": primary_loss,
        "router_loss": router_loss,
        "mtp_loss": mtp_loss,
    }
    return M3LossOutput(total_loss, metrics, jax.lax.stop_gradient(z_loss_sum))

  total_loss = primary_loss + router_aux_coeff * router_loss
  metrics = {
      "total_loss": total_loss,
      "primary_loss": primary_loss,
      "router_loss": router_loss,
  }

  if mtp_loss is not None:
    if mtp_loss_coeff is None:
      mtp_loss_coeff = config.mtp_loss_scaling_factor
    total_loss = total_loss + float(mtp_loss_coeff) * mtp_loss
    metrics["total_loss"], metrics["mtp_loss"] = total_loss, mtp_loss
  return M3LossOutput(total_loss, metrics, jax.lax.stop_gradient(z_loss_sum))
