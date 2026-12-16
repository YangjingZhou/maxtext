# Copyright 2025-2026 Google LLC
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

"""Functions for vocabulary tiling (VT)"""

import functools
import logging
import math

from flax import nnx

import jax
import jax.numpy as jnp
from maxtext.utils import max_logging
from maxtext.utils.sharding import (
    maybe_shard_with_name,
    create_sharding,
    get_logical_axis_rules,
    get_physical_spec_without_axes,
    FSDP_MESH_AXES,
    mesh_axes_for_dim,
)
from maxtext.common.common_types import ShardMode


# Logical axis of the flattened batch x sequence dimension that a vocab tile is cut from. Its
# logical-axis rule decides which mesh axes hold a tile's rows.
TILE_ROWS_LOGICAL_AXIS = "activation_embed_and_logits_batch_sequence"

# Fewer rows per device per tile means each scan iteration re-reads the whole output-head weight
# (lm_head + tied embedding: 2560 x 248320 x 4B = 2.54 GB for a 250k vocab) to produce only `rows`
# logits. One tile's GEMM takes `t_weight + rows * t_row`, so the re-read overhead relative to its
# compute is
#   overhead(rows) = t_weight / (rows * t_row)
#                  = (4 * emb * vocab / hbm_bytes_per_s) / (rows * 2 * emb * vocab / flops_per_s)
#                  = 2 * flops_per_s / (hbm_bytes_per_s * rows)
# On TPU 7x (one JAX device = one TensorCore: BF16 1.15e12 FLOP/s, HBM 3.69e12 B/s) that is
# 0.625 / rows: the weight read alone takes 62% of the compute time at 1 row and under 1% at 64.
# 64 thus caps the wasted lm_head GEMM time at about 1% on TPU 7x (1.75% on v6e, 0.5% on v5p; FP32
# compute at half the BF16 rate doubles these). Going lower buys smaller logits buffers
# (`rows x vocab x 4B`: 64 MB at 64 rows) at a growing per-tile cost. Soft warning only; the hard
# floor is 1 whole row per device per tile.
MIN_ROWS_PER_DEVICE_PER_TILE = 64

# Geometries already warned about in this process, so a re-trace does not spam the same line.
_LOW_ROWS_WARNED = set()

logger = logging.getLogger(__name__)


# Submodule names whose params are used by logits_from_hidden_states_for_vocab_tiling:
# the final norm, the LM-head dense, and the embedding table when logits are tied.
# vocab_tiling_nnx_loss splits these out as the only params the loss differentiates. Public so that
# callers whose model names its head differently (m3 uses `lm_head`) can extend the tuple.
OUTPUT_HEAD_PATH_KEYS = ("token_embedder", "shared_embedding", "decoder_norm", "logits_dense")


def _is_output_head_param_path(path, _value, path_keys=OUTPUT_HEAD_PATH_KEYS):
  """Filter for nnx.split: True when the param path belongs to the output head."""

  # JAX path entries differ by key type: DictKey uses .key, GetAttrKey uses .name
  # in newer Flax and .attr in older. Check all three so the filter survives
  # version upgrades.
  def _name(k):
    for attr in ("key", "attr", "name"):
      v = getattr(k, attr, None)
      if v is not None:
        return str(v)
    return str(k)

  keys = [_name(k) for k in path]
  return any(k in keys for k in path_keys)


def cross_entropy_with_integer_labels(logits, labels, z_loss=0.0):
  """Cross entropy for integer labels, plus the z-loss term and the term itself.

  Elementwise equal to one-hot `max_utils.cross_entropy_with_logits` without
  materializing a vocab-sized one-hot tensor.
  """
  logits_sum = jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
  log_softmax = logits - logits_sum
  loss = -jnp.take_along_axis(log_softmax, jnp.expand_dims(labels, -1), axis=-1).squeeze(-1)
  loss = loss.astype(jnp.float32)  # one-hot targets promote the product to fp32
  log_z = jnp.squeeze(logits_sum, axis=-1)
  total_z_loss = z_loss * jax.lax.square(log_z)
  return loss + total_z_loss, total_z_loss


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _fused_masked_ce_with_integer_labels(logits, labels, mask, z_loss=0.0):
  """Masked sum of cross-entropy + z-loss with zero-scatter fused VJP (no log_softmax save, no scatter-add)."""
  logits_f32 = logits.astype(jnp.float32)
  lse = jax.scipy.special.logsumexp(logits_f32, axis=-1, keepdims=True)
  log_z = jnp.squeeze(lse, axis=-1)
  tgt = jnp.take_along_axis(logits_f32, jnp.expand_dims(labels, -1), axis=-1).squeeze(-1)
  ce = log_z - tgt
  z_term = z_loss * jax.lax.square(log_z)
  m = mask.astype(jnp.float32)
  return jnp.sum((ce + z_term) * m), jnp.sum(z_term * m)


def _fused_masked_ce_fwd(logits, labels, mask, z_loss):
  logits_f32 = logits.astype(jnp.float32)
  lse = jax.scipy.special.logsumexp(logits_f32, axis=-1, keepdims=True)
  log_z = jnp.squeeze(lse, axis=-1)
  tgt = jnp.take_along_axis(logits_f32, jnp.expand_dims(labels, -1), axis=-1).squeeze(-1)
  ce = log_z - tgt
  z_term = z_loss * jax.lax.square(log_z)
  m = mask.astype(jnp.float32)
  return (jnp.sum((ce + z_term) * m), jnp.sum(z_term * m)), (logits, lse, labels, m)


def _fused_masked_ce_bwd(z_loss, res, cts):
  logits, lse, labels, m = res
  ct_tot, ct_z = cts
  logits_f32 = logits.astype(jnp.float32)
  probs = jnp.exp(logits_f32 - lse)
  log_z = jnp.squeeze(lse, axis=-1)
  p_scale = m * (ct_tot + 2.0 * z_loss * log_z * (ct_tot + ct_z))
  t_scale = m * ct_tot
  v_idx = jax.lax.broadcasted_iota(labels.dtype, logits.shape, logits.ndim - 1)
  is_tgt = v_idx == jnp.expand_dims(labels, -1)
  d_logits = probs * jnp.expand_dims(p_scale, -1) - jnp.where(
      is_tgt, jnp.expand_dims(t_scale, -1), jnp.zeros((), jnp.float32)
  )
  return d_logits.astype(logits.dtype), None, None


_fused_masked_ce_with_integer_labels.defvjp(_fused_masked_ce_fwd, _fused_masked_ce_bwd)


def rows_per_device_per_tile(mesh, hidden_shape, num_vocab_tiling):
  """Rows one device holds of one vocab tile, from the tile axis's live mesh axes.

  `hidden_shape` is the trace-time *logical* shape `[batch, seq, emb]`, not a per-device one:
  `train.py`'s `loss_fn` slices the data to `micro_batch_size_to_train_on = num_devices *
  per_device_batch_size`, so the traced batch spans every device. A tile holds
  `batch * seq // num_vocab_tiling` logical rows, cut from the flattened `[batch, seq]` rows that lie
  on `TILE_ROWS_LOGICAL_AXIS`; the mesh axes its logical-axis rule maps them to (size-1 axes dropped
  by `create_sharding`) split every tile. So
  `rows = per_device_batch_size * seq / num_vocab_tiling * num_devices / (product of the live axes)`,
  a replication factor that is 1 only when every device sits on a live tile axis. This is the same
  spec the loss constrains the reshaped tiles with, computed on host from static shapes only.

  Args:
    mesh: The model's device mesh.
    hidden_shape: Static logical `[batch, seq, emb]` shape of the traced hidden states.
    num_vocab_tiling: Number of vocab tiles.

  Returns:
    `(rows_per_device_per_tile, tile_rows, live_axes)`, `live_axes` being `((axis, size), ...)`.
  """
  batch_size, seq_len = hidden_shape[:2]
  tile_rows = (batch_size * seq_len) // num_vocab_tiling
  tile_spec = create_sharding(mesh, (None, TILE_ROWS_LOGICAL_AXIS)).spec
  axis_names = tile_spec[1] if tile_spec[1] is not None else ()
  axis_names = (axis_names,) if isinstance(axis_names, str) else tuple(axis_names)
  live_axes = tuple((axis, mesh.shape[axis]) for axis in axis_names if mesh.shape[axis] > 1)
  shard_size = 1
  for _, size in live_axes:
    shard_size *= size
  rows = tile_rows // shard_size
  if tile_rows % shard_size != 0 or rows < 1:
    fix = (
        "Lower `num_vocab_tiling`, raise `per_device_batch_size`, or resize the mesh so each device"
        " holds a whole number of tile rows"
    )
    raise ValueError(
        f"num_vocab_tiling={num_vocab_tiling} cuts hidden states of shape"
        f" {tuple(hidden_shape)} into {tile_rows} rows per tile, which mesh axes {live_axes} (mesh"
        f" {dict(mesh.shape)}) cannot split into >= 1 whole row per device (got"
        f" {tile_rows}/{shard_size} rows per device). {fix}."
    )
  return rows, tile_rows, live_axes


def _check_tile_geometry(mesh, hidden_shape, num_vocab_tiling):
  """Fail-fast mesh and tile-geometry contract of the tiled loss; warns once on inefficient tiling.

  `hidden_shape` is the trace-time logical shape (`num_devices * per_device_batch_size, seq, emb`),
  so the `rows` this checks and reports are per device: the logical tile rows divided by the product
  of the live tile axes (see `rows_per_device_per_tile`). Runs on the host while tracing, before any
  device computation.
  """
  if mesh is None:
    raise ValueError(
        "vocabulary tiling needs the driver's device mesh: the model holds `mesh=None`, so tile rows"
        " cannot be placed. Construct it inside the driver's mesh (`create_model(cfg, mesh=mesh)`,"
        " as `train.py` does) or set `num_vocab_tiling=1`."
    )
  if (hidden_shape[0] * hidden_shape[1]) % num_vocab_tiling != 0:
    raise ValueError(
        f"num_vocab_tiling={num_vocab_tiling} must divide batch*seq ="
        f" {hidden_shape[0] * hidden_shape[1]} of hidden states of shape {tuple(hidden_shape)}."
    )
  rows, tile_rows, live_axes = rows_per_device_per_tile(mesh, hidden_shape, num_vocab_tiling)
  # Emitted on the host while tracing (before compile), never from the device program; deduplicated
  # per geometry so retracing an identical step does not repeat it.
  geometry_key = (rows, tile_rows, num_vocab_tiling, tuple(sorted(live_axes)))
  if rows < MIN_ROWS_PER_DEVICE_PER_TILE and geometry_key not in _LOW_ROWS_WARNED:
    _LOW_ROWS_WARNED.add(geometry_key)
    max_logging.warning(
        f"num_vocab_tiling={num_vocab_tiling} leaves only {rows} row(s) per device per tile"
        f" ({tile_rows} rows per tile over mesh axes {live_axes}), below"
        f" MIN_ROWS_PER_DEVICE_PER_TILE={MIN_ROWS_PER_DEVICE_PER_TILE}: each tile re-reads the whole"
        " output-head weight for very few rows. Consider a smaller `num_vocab_tiling`."
    )
  return rows


def vocab_tiling_nnx_loss(
    model, hidden_states, data, config, is_train, head_path_keys=None, logits_dtype=None, *, z_loss_multiplier: float
):
  """Computes cross-entropy loss with vocab tiling for NNX models.

  A `custom_vjp` runs the loss in
  vocab chunks via `jax.lax.scan` so the backward only holds one chunk's logits
  at a time, matching the Linen path's memory profile. `nnx.split` separates the
  output-head params (which the loss differentiates) from everything else; the
  rest of the model is passed through but not differentiated, so the scan's
  residuals stay small.

  Args:
    model: NNX model exposing ``logits_from_hidden_states_for_vocab_tiling`` and a `mesh`.
    hidden_states: Final hidden states from the decoder.
    data: Dict with ``targets`` and ``targets_segmentation``.
    config: Model and training config.
    is_train: Whether the model is in training mode.
    head_path_keys: Optional override of `OUTPUT_HEAD_PATH_KEYS` for `nnx.split`;
      m3 models pass a set that also covers their `lm_head` module.
    logits_dtype: Optional dtype cast of each chunk's logits before CE; m3
      passes float32 to match `cross_entropy_loss`'s fp32 log_softmax.
    z_loss_multiplier: Required coefficient of the z-loss folded into the loss; the only source
      of that coefficient. Nothing is read from `config` for it, so a caller cannot silently get 0.

  Returns:
    A tuple ``(total_loss, total_z_loss)``, both masked sums over chunks.
  """
  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  deterministic = not config.enable_dropout if is_train else True
  model_mode = "train"
  _check_tile_geometry(model.mesh, tuple(hidden_states.shape), config.num_vocab_tiling)

  hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  label_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length"),
  )
  reshaped_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  reshaped_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch_sequence"),
  )
  chunked_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_embed"),
  )
  chunked_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence",),
  )
  chunked_logits_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)

  # head_params is what the loss differentiates; other_params (transformer layers) and
  # rest (rngs) are passed through the custom_vjp but not differentiated. They go through
  # as primals rather than closure captures: capturing them leaks tracers across the
  # custom_vjp + lax.scan boundary, which fails for tied embeddings.
  output_head_filter = (
      _is_output_head_param_path
      if head_path_keys is None
      else functools.partial(_is_output_head_param_path, path_keys=tuple(head_path_keys))
  )
  graphdef, head_params, other_params, rest = nnx.split(model, output_head_filter, nnx.Param, ...)

  if config.vocab_tiling_ag_once:
    # all gather the output head over the embed-sharding axes; doing it before
    # the custom_vjp lets the backward reuse the gathered table instead of
    # re-gathering it for every chunk
    head_physical_spec = get_physical_spec_without_axes(
        nnx.get_partition_spec(head_params),
        model.mesh,
        FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert"),
        get_logical_axis_rules(),
    )
    head_params = maybe_shard_with_name(head_params, head_physical_spec, shard_mode=config.shard_mode)

  head_dtypes = jax.tree_util.tree_map(lambda x: x.dtype, head_params)

  def _logits_for_chunk(chunk_head_params, chunk_other_params, chunk_rest, hidden_chunk):
    local_model = nnx.merge(graphdef, chunk_head_params, chunk_other_params, chunk_rest, copy=True)
    chunk_logits = local_model.logits_from_hidden_states_for_vocab_tiling(hidden_chunk, deterministic, model_mode)
    if logits_dtype is not None:
      chunk_logits = chunk_logits.astype(logits_dtype)
    return _maybe_shard_with_name(chunk_logits, chunked_logits_spec)

  batch_axes = mesh_axes_for_dim(label_spec.spec[0])
  batch_shard_factor = math.prod(model.mesh.shape[ax] for ax in batch_axes)
  seq_axes = mesh_axes_for_dim(label_spec.spec[1])
  seq_shard_factor = math.prod(model.mesh.shape[ax] for ax in seq_axes)

  # Tiling directly via reshape((B, S, E) -> (T, B*S//T, E)) splits the sharded
  # batch axis across the replicated tile axis, forcing XLA to insert all-to-all
  # collectives on 1D FSDP and full-batch all-gathers under 2D (data, fsdp).
  # When each device's local sequence length is divisible by num_vocab_tiling and
  # merging (batch, seq) preserves the exact physical axis order of
  # activation_embed_and_logits_batch_sequence (e.g., no expert-before-context
  # inversion under simultaneous EP > 1 and CP > 1), factor num_vocab_tiling out
  # of seq_len instead so every reshape/transpose is 100% device-local.
  seq_tile_div = config.num_vocab_tiling * seq_shard_factor
  axes_order_compatible = (
      batch_axes + seq_axes == mesh_axes_for_dim(reshaped_data_spec.spec[1])
      and tuple(hidden_spec.spec[:2]) == tuple(label_spec.spec)
      and tuple(reshaped_hidden_spec.spec[:2]) == tuple(reshaped_data_spec.spec)
  )
  batch_divisible_for_cp = seq_shard_factor == 1 or (hidden_states.shape[0] % batch_shard_factor == 0)
  tile_along_seq = (hidden_states.shape[1] % seq_tile_div == 0) and axes_order_compatible and batch_divisible_for_cp
  # Under sequence sharding (e.g., CP > 1) with > 1 local batch row per batch
  # shard, flattening (B, S // T) directly into (B * S // T) interleaves local
  # batch rows across sequence shards and triggers an all-to-all. Factor
  # (batch_shards, seq_shards) outermost so every shard's tokens stay contiguous.
  group_cp_batch_shards = tile_along_seq and (seq_shard_factor > 1) and (hidden_states.shape[0] > batch_shard_factor)
  if not tile_along_seq and batch_shard_factor > 1:
    logger.warning(
        "Vocabulary tiling falling back to cross-shard 2D reshape (seq_len=%d, num_vocab_tiling=%d, "
        "batch_axes=%s, seq_axes=%s, merged_axes=%s).",
        hidden_states.shape[1],
        config.num_vocab_tiling,
        batch_axes,
        seq_axes,
        mesh_axes_for_dim(reshaped_data_spec.spec[1]),
    )

  seq_split_hidden_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "num_tile", "activation_embed"),
  )
  seq_transposed_hidden_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch", "activation_length", "activation_embed"),
  )
  seq_split_data_spec = create_sharding(
      model.mesh,
      ("activation_embed_and_logits_batch", "activation_length", "num_tile"),
  )
  seq_transposed_data_spec = create_sharding(
      model.mesh,
      ("num_tile", "activation_embed_and_logits_batch", "activation_length"),
  )
  cp_split_hidden_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(label_spec.spec[0], None, label_spec.spec[1], None, None, hidden_spec.spec[2]),
  )
  cp_transposed_hidden_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(None, label_spec.spec[0], label_spec.spec[1], None, None, hidden_spec.spec[2]),
  )
  cp_split_data_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(label_spec.spec[0], None, label_spec.spec[1], None, None),
  )
  cp_transposed_data_spec = jax.sharding.NamedSharding(
      model.mesh,
      jax.sharding.PartitionSpec(None, label_spec.spec[0], label_spec.spec[1], None, None),
  )

  def _prepare_chunks(hidden_states, labels, segmentation):
    batch_size, seq_len, emb_dim = hidden_states.shape
    num_tiles = config.num_vocab_tiling
    # Divisibility was checked on the host in `_check_tile_geometry` before any device work.
    vocab_tile_size = (batch_size * seq_len) // num_tiles

    if group_cp_batch_shards:
      local_bs = batch_size // batch_shard_factor
      local_seq_per_tile = seq_len // (seq_shard_factor * num_tiles)

      def _split_cp_local(x, split_spec, trans_spec, out_spec, trailing=()):
        x_split = _reshape(
            x,
            (batch_shard_factor, local_bs, seq_shard_factor, local_seq_per_tile, num_tiles) + trailing,
            split_spec,
        )
        perm = (4, 0, 2, 1, 3) + tuple(range(5, 5 + len(trailing)))
        x_trans = _maybe_shard_with_name(jnp.transpose(x_split, perm), trans_spec)
        return _reshape(x_trans, (num_tiles, vocab_tile_size) + trailing, out_spec)

      reshaped_hidden_states = _split_cp_local(
          hidden_states, cp_split_hidden_spec, cp_transposed_hidden_spec, reshaped_hidden_spec, (emb_dim,)
      )
      reshaped_labels = _split_cp_local(labels, cp_split_data_spec, cp_transposed_data_spec, reshaped_data_spec)
      reshaped_segmentation = _split_cp_local(
          segmentation, cp_split_data_spec, cp_transposed_data_spec, reshaped_data_spec
      )
    elif tile_along_seq:
      seq_per_tile = seq_len // num_tiles
      h_split = _reshape(hidden_states, (batch_size, seq_per_tile, num_tiles, emb_dim), seq_split_hidden_spec)
      h_trans = _maybe_shard_with_name(jnp.transpose(h_split, (2, 0, 1, 3)), seq_transposed_hidden_spec)
      reshaped_hidden_states = _reshape(h_trans, (num_tiles, vocab_tile_size, emb_dim), reshaped_hidden_spec)

      l_split = _reshape(labels, (batch_size, seq_per_tile, num_tiles), seq_split_data_spec)
      l_trans = _maybe_shard_with_name(jnp.transpose(l_split, (2, 0, 1)), seq_transposed_data_spec)
      reshaped_labels = _reshape(l_trans, (num_tiles, vocab_tile_size), reshaped_data_spec)

      s_split = _reshape(segmentation, (batch_size, seq_per_tile, num_tiles), seq_split_data_spec)
      s_trans = _maybe_shard_with_name(jnp.transpose(s_split, (2, 0, 1)), seq_transposed_data_spec)
      reshaped_segmentation = _reshape(s_trans, (num_tiles, vocab_tile_size), reshaped_data_spec)
    else:
      reshaped_hidden_states = _reshape(
          hidden_states,
          (num_tiles, vocab_tile_size, emb_dim),
          reshaped_hidden_spec,
      )
      reshaped_labels = _reshape(labels, (num_tiles, vocab_tile_size), reshaped_data_spec)
      reshaped_segmentation = _reshape(
          segmentation,
          (num_tiles, vocab_tile_size),
          reshaped_data_spec,
      )
    return (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    )

  def _single_chunk_loss_fn(
      input_head_params,
      input_other_params,
      input_rest,
      input_hidden_chunk,
      input_label_chunk,
      input_segmentation_chunk,
  ):
    chunk_logits = _logits_for_chunk(input_head_params, input_other_params, input_rest, input_hidden_chunk)
    # Integer labels avoid a vocab-sized one-hot chunk in the custom_vjp gradient.
    return _fused_masked_ce_with_integer_labels(
        chunk_logits, input_label_chunk, input_segmentation_chunk != 0, z_loss_multiplier
    )

  @jax.custom_vjp
  def chunked_cross_entropy_loss(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    reshaped_hidden_states, reshaped_labels, reshaped_segmentation, _, _, _ = _prepare_chunks(
        hidden_states, labels, segmentation
    )

    def _fwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      masked_xent, masked_z_loss = _single_chunk_loss_fn(
          chunk_head_params,
          chunk_other_params,
          chunk_rest,
          hidden_chunk,
          label_chunk,
          segmentation_chunk,
      )
      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss), None

    # Always accumulate in fp32 — `cross_entropy_with_logits` returns fp32 regardless of
    # logits dtype, and a bf16 carry would mismatch the body output type under lax.scan.
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32))
    (total_loss, total_z_loss), _ = jax.lax.scan(
        _fwd_scan_body, initial_acc, (reshaped_hidden_states, reshaped_labels, reshaped_segmentation)
    )
    return total_loss, total_z_loss

  def _chunked_cross_entropy_loss_fwd(
      chunk_head_params,
      chunk_other_params,
      chunk_rest,
      hidden_states,
      labels,
      segmentation,
  ):
    (
        reshaped_hidden_states,
        reshaped_labels,
        reshaped_segmentation,
        batch_size,
        seq_len,
        emb_dim,
    ) = _prepare_chunks(hidden_states, labels, segmentation)

    def _fwd_and_bwd_scan_body(accumulators, chunk_data):
      loss_accumulator, z_loss_accumulator, grad_head_acc = accumulators
      hidden_chunk, label_chunk, segmentation_chunk = chunk_data
      hidden_chunk = _maybe_shard_with_name(hidden_chunk, chunked_hidden_spec)
      label_chunk = _maybe_shard_with_name(label_chunk, chunked_data_spec)
      segmentation_chunk = _maybe_shard_with_name(segmentation_chunk, chunked_data_spec)

      # pylint: disable=unnecessary-lambda-assignment
      loss_fn_for_vg = lambda p, h: _single_chunk_loss_fn(
          p, chunk_other_params, chunk_rest, h, label_chunk, segmentation_chunk
      )
      (masked_xent, masked_z_loss), (grad_head_update, grad_hidden_chunk) = jax.value_and_grad(
          loss_fn_for_vg, argnums=(0, 1), has_aux=True
      )(chunk_head_params, hidden_chunk)
      grad_hidden_chunk = _maybe_shard_with_name(grad_hidden_chunk, chunked_hidden_spec)
      grad_head_acc = jax.tree_util.tree_map(
          lambda acc, update: acc + update.astype(jnp.float32), grad_head_acc, grad_head_update
      )

      return (loss_accumulator + masked_xent, z_loss_accumulator + masked_z_loss, grad_head_acc), grad_hidden_chunk

    # Accumulate loss, z_loss, and unnormalized head gradients in fp32 across chunks before
    # scaling by loss_cotangent (1 / total_weights) in _chunked_cross_entropy_loss_bwd.
    initial_grad_head = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), chunk_head_params)
    initial_acc = (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32), initial_grad_head)
    (total_loss, total_z_loss, grad_head), grad_reshaped_hidden_states = jax.lax.scan(
        _fwd_and_bwd_scan_body,
        initial_acc,
        (reshaped_hidden_states, reshaped_labels, reshaped_segmentation),
    )
    grad_reshaped_hidden_states = _maybe_shard_with_name(grad_reshaped_hidden_states, reshaped_hidden_spec)
    residuals = (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    )
    return (total_loss, total_z_loss), residuals

  def _chunked_cross_entropy_loss_bwd(residuals, cotangents):
    # z_loss is folded into the xent loss inside cross_entropy_with_logits.
    loss_cotangent, _ = cotangents

    (
        grad_head,
        grad_reshaped_hidden_states,
        chunk_other_params,
        chunk_rest,
        batch_size,
        seq_len,
        emb_dim,
    ) = residuals

    grad_head = jax.tree_util.tree_map(lambda g, dt: (g * loss_cotangent).astype(dt), grad_head, head_dtypes)
    grad_reshaped_hidden_states = (grad_reshaped_hidden_states.astype(jnp.float32) * loss_cotangent).astype(
        grad_reshaped_hidden_states.dtype
    )
    if group_cp_batch_shards:
      num_tiles = config.num_vocab_tiling
      local_bs = batch_size // batch_shard_factor
      local_seq_per_tile = seq_len // (seq_shard_factor * num_tiles)
      g_6d = _reshape(
          grad_reshaped_hidden_states,
          (num_tiles, batch_shard_factor, seq_shard_factor, local_bs, local_seq_per_tile, emb_dim),
          cp_transposed_hidden_spec,
      )
      g_trans = _maybe_shard_with_name(jnp.transpose(g_6d, (1, 3, 2, 4, 0, 5)), cp_split_hidden_spec)
      grad_reshaped_hidden_states = _reshape(g_trans, (batch_size, seq_len, emb_dim), hidden_spec)
    elif tile_along_seq:
      num_tiles = config.num_vocab_tiling
      seq_per_tile = seq_len // num_tiles
      g_4d = _reshape(
          grad_reshaped_hidden_states,
          (num_tiles, batch_size, seq_per_tile, emb_dim),
          seq_transposed_hidden_spec,
      )
      g_trans = _maybe_shard_with_name(jnp.transpose(g_4d, (1, 2, 0, 3)), seq_split_hidden_spec)
      grad_reshaped_hidden_states = _reshape(g_trans, (batch_size, seq_len, emb_dim), hidden_spec)
    else:
      grad_reshaped_hidden_states = _reshape(grad_reshaped_hidden_states, (batch_size, seq_len, emb_dim), hidden_spec)

    # Return explicit zeros for other_params and rest, not None. With None, JAX builds
    # the zero cotangents with the wrong layer-axis order for scanned params, and the
    # AOT trace fails the cotangent shape check.
    grad_other = jax.tree_util.tree_map(jnp.zeros_like, chunk_other_params)
    grad_rest = jax.tree_util.tree_map(jnp.zeros_like, chunk_rest)
    return (
        grad_head,
        grad_other,
        grad_rest,
        grad_reshaped_hidden_states,
        None,
        None,
    )

  chunked_cross_entropy_loss.defvjp(_chunked_cross_entropy_loss_fwd, _chunked_cross_entropy_loss_bwd)

  total_loss, total_z_loss = chunked_cross_entropy_loss(
      head_params, other_params, rest, hidden_states, labels, segmentation
  )
  return total_loss, total_z_loss


def vocab_tiling_nnx_dual_loss(
    model,
    hidden_states,
    data,
    mtp_hidden_states,
    mtp_data,
    main_weight,
    mtp_weight,
    config,
    is_train,
    *,
    head_path_keys=None,
    logits_dtype=None,
    z_loss_multiplier: float,
    mtp_z_loss_multiplier: float = 0.0,
):
  """Unified Main + MTP vocabulary-tiled cross-entropy sharing ONE BF16 lm_head AG and ONE FP32 grad_head RS.

  Returns `(weighted_combined_loss, main_xent_sum, main_z_sum, mtp_xent_sum, mtp_z_sum)` where gradients flow
  through `weighted_combined_loss = main_weight * main_xent_sum + mtp_weight * mtp_xent_sum` (exact mathematical
  match to separate main + mtp calls while cutting lm_head AG ICI 4x, RS ICI 2x, and grad_head HBM by 2.54 GB).
  """
  deterministic = not config.enable_dropout if is_train else True
  model_mode = "train"

  labels = data["targets"]
  segmentation = data["targets_segmentation"]
  mtp_labels = mtp_data["targets"]
  mtp_segmentation = mtp_data["targets_segmentation"]
  _check_tile_geometry(model.mesh, tuple(hidden_states.shape), config.num_vocab_tiling)
  _check_tile_geometry(model.mesh, tuple(mtp_hidden_states.shape), config.num_vocab_tiling)

  hidden_spec = create_sharding(
      model.mesh, ("activation_embed_and_logits_batch", "activation_length", "activation_embed")
  )
  label_spec = create_sharding(model.mesh, ("activation_embed_and_logits_batch", "activation_length"))
  reshaped_hidden_spec = create_sharding(
      model.mesh, ("num_tile", "activation_embed_and_logits_batch_sequence", "activation_embed")
  )
  reshaped_data_spec = create_sharding(model.mesh, ("num_tile", "activation_embed_and_logits_batch_sequence"))
  chunked_hidden_spec = create_sharding(
      model.mesh, ("activation_embed_and_logits_batch_sequence", "activation_embed")
  )
  chunked_data_spec = create_sharding(model.mesh, ("activation_embed_and_logits_batch_sequence",))
  chunked_logits_spec = create_sharding(
      model.mesh, ("activation_embed_and_logits_batch_sequence", "activation_vocab")
  )

  _maybe_shard_with_name = functools.partial(
      maybe_shard_with_name, shard_mode=config.shard_mode, debug_sharding=config.debug_sharding
  )

  def _reshape(inputs, out_shape, out_sharding):
    reshape_out_sharding = out_sharding if config.shard_mode == ShardMode.EXPLICIT else None
    inputs = jax.lax.reshape(inputs, out_shape, out_sharding=reshape_out_sharding)
    return _maybe_shard_with_name(inputs, out_sharding)

  hidden_states = _maybe_shard_with_name(hidden_states, hidden_spec)
  labels = _maybe_shard_with_name(labels, label_spec)
  segmentation = _maybe_shard_with_name(segmentation, label_spec)
  mtp_hidden_states = _maybe_shard_with_name(mtp_hidden_states, hidden_spec)
  mtp_labels = _maybe_shard_with_name(mtp_labels, label_spec)
  mtp_segmentation = _maybe_shard_with_name(mtp_segmentation, label_spec)

  output_head_filter = (
      _is_output_head_param_path
      if head_path_keys is None
      else functools.partial(_is_output_head_param_path, path_keys=tuple(head_path_keys))
  )
  graphdef, head_params, other_params, rest = nnx.split(model, output_head_filter, nnx.Param, ...)
  head_dtypes = jax.tree_util.tree_map(lambda x: x.dtype, head_params)
  cfg_dt = getattr(config, "dtype", None)
  compute_dt = jnp.dtype(cfg_dt) if cfg_dt is not None else hidden_states.dtype
  head_physical_spec = None
  if config.vocab_tiling_ag_once:
    head_physical_spec = get_physical_spec_without_axes(
        nnx.get_partition_spec(head_params),
        model.mesh,
        FSDP_MESH_AXES + ("context", "context_usp_ulysses", "expert"),
        get_logical_axis_rules(),
    )

  def _gather_head_bf16(raw_head_params):
    if head_physical_spec is None:
      return raw_head_params
    casted = jax.tree_util.tree_map(lambda p: p.astype(compute_dt), raw_head_params)
    return maybe_shard_with_name(casted, head_physical_spec, shard_mode=config.shard_mode)

  def _prepare(h, y, s):
    b, sl, e = h.shape
    ts = (b * sl) // config.num_vocab_tiling
    return (
        _reshape(h, (config.num_vocab_tiling, ts, e), reshaped_hidden_spec),
        _reshape(y, (config.num_vocab_tiling, ts), reshaped_data_spec),
        _reshape(s, (config.num_vocab_tiling, ts), reshaped_data_spec),
        b,
        sl,
        e,
    )

  def _chunk_ce(eff_head, c_other, c_rest, h_chunk, y_chunk, s_chunk, z_mult):
    local_model = nnx.merge(graphdef, eff_head, c_other, c_rest, copy=True)
    chunk_logits = local_model.logits_from_hidden_states_for_vocab_tiling(h_chunk, deterministic, model_mode)
    if logits_dtype is not None:
      chunk_logits = chunk_logits.astype(logits_dtype)
    chunk_logits = _maybe_shard_with_name(chunk_logits, chunked_logits_spec)
    return _fused_masked_ce_with_integer_labels(chunk_logits, y_chunk, s_chunk != 0, z_mult)

  @jax.custom_vjp
  def _dual_ce(c_head, c_other, c_rest, h_m, y_m, s_m, w_m, h_p, y_p, s_p, w_p):
    eff_head = _gather_head_bf16(c_head)
    rh_m, ry_m, rs_m, *_ = _prepare(h_m, y_m, s_m)
    rh_p, ry_p, rs_p, *_ = _prepare(h_p, y_p, s_p)

    def _run_fwd(rh, ry, rs, z_mult):
      def _body(acc, cd):
        hc, yc, sc = cd
        hc = _maybe_shard_with_name(hc, chunked_hidden_spec)
        yc = _maybe_shard_with_name(yc, chunked_data_spec)
        sc = _maybe_shard_with_name(sc, chunked_data_spec)
        mx, mz = _chunk_ce(eff_head, c_other, c_rest, hc, yc, sc, z_mult)
        return (acc[0] + mx, acc[1] + mz), None

      (lx, lz), _ = jax.lax.scan(_body, (jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32)), (rh, ry, rs))
      return lx, lz

    m_x, m_z = _run_fwd(rh_m, ry_m, rs_m, z_loss_multiplier)
    p_x, p_z = _run_fwd(rh_p, ry_p, rs_p, mtp_z_loss_multiplier)
    w_comb = w_m.astype(jnp.float32) * m_x + w_p.astype(jnp.float32) * p_x
    return w_comb, m_x, m_z, p_x, p_z

  def _dual_ce_fwd(c_head, c_other, c_rest, h_m, y_m, s_m, w_m, h_p, y_p, s_p, w_p):
    eff_head = _gather_head_bf16(c_head)
    wm_f32 = w_m.astype(jnp.float32)
    wp_f32 = w_p.astype(jnp.float32)

    def _flat_ax(x):
      if x is None:
        return ()
      return (x,) if isinstance(x, str) else tuple(x)

    mesh = model.mesh
    batch_pspec_el = hidden_spec.spec[0] if len(hidden_spec.spec) > 0 else None
    batch_axes = tuple(ax for ax in _flat_ax(batch_pspec_el) if ax in mesh.axis_names and int(mesh.shape[ax]) > 1)
    if not batch_axes and len(reshaped_hidden_spec.spec) > 1:
      batch_axes = tuple(
          ax for ax in _flat_ax(reshaped_hidden_spec.spec[1]) if ax in mesh.axis_names and int(mesh.shape[ax]) > 1
      )
    vocab_pspec_el = chunked_logits_spec.spec[1] if len(chunked_logits_spec.spec) > 1 else None
    tp_active = any(ax in mesh.axis_names and int(mesh.shape[ax]) > 1 for ax in _flat_ax(vocab_pspec_el))
    seq_pspec_el = hidden_spec.spec[1] if len(hidden_spec.spec) > 1 else None
    cp_active = any(ax in mesh.axis_names and int(mesh.shape[ax]) > 1 for ax in _flat_ax(seq_pspec_el))

    b_shards = math.prod(int(mesh.shape[ax]) for ax in batch_axes) if batch_axes else 1
    use_local_shmap = (
        head_physical_spec is not None
        and bool(batch_axes)
        and not tp_active
        and not cp_active
        and config.shard_mode == ShardMode.AUTO
        and h_m.shape[0] % b_shards == 0
        and h_p.shape[0] % b_shards == 0
        and ((h_m.shape[0] // b_shards) * h_m.shape[1]) % config.num_vocab_tiling == 0
        and ((h_p.shape[0] // b_shards) * h_p.shape[1]) % config.num_vocab_tiling == 0
    )

    if use_local_shmap:
      orig_head_pspecs = nnx.get_partition_spec(head_params)
      head_leaves, head_treedef = jax.tree_util.tree_flatten(eff_head)
      orig_spec_leaves = jax.tree_util.tree_leaves(orig_head_pspecs)
      orig_phys_specs = [
          get_physical_spec_without_axes(sp, mesh, (), get_logical_axis_rules()).spec for sp in orig_spec_leaves
      ]
      b_ax_spec = batch_axes[0] if len(batch_axes) == 1 else batch_axes
      in_h_spec = jax.sharding.PartitionSpec(b_ax_spec, None, None)
      in_y_spec = jax.sharding.PartitionSpec(b_ax_spec, None)
      rep_spec = jax.sharding.PartitionSpec()

      def _local_dual_body(h_m_loc, y_m_loc, s_m_loc, h_p_loc, y_p_loc, s_p_loc, *head_loc_leaves):
        def _local_scan(init_gh_l, h_l, y_l, s_l, scale_f32, z_mult):
          b_l, sl_l, e_l = h_l.shape
          ts_l = (b_l * sl_l) // config.num_vocab_tiling
          rh_l = h_l.reshape((config.num_vocab_tiling, ts_l, e_l))
          ry_l = y_l.reshape((config.num_vocab_tiling, ts_l))
          rs_l = s_l.reshape((config.num_vocab_tiling, ts_l))

          def _body_l(acc, cd):
            lx, lz, gh_acc = acc
            hc, yc, sc = cd

            def _loc_ce(p_leaves, h_c):
              p_tree = jax.tree_util.tree_unflatten(head_treedef, p_leaves)
              local_model = nnx.merge(graphdef, p_tree, c_other, c_rest, copy=True)
              cl = local_model.logits_from_hidden_states_for_vocab_tiling(h_c, deterministic, model_mode)
              if logits_dtype is not None:
                cl = cl.astype(logits_dtype)
              return _fused_masked_ce_with_integer_labels(cl, yc, sc != 0, z_mult)

            (mx, mz), (gh_upd, dh_c) = jax.value_and_grad(_loc_ce, argnums=(0, 1), has_aux=True)(head_loc_leaves, hc)
            dh_c = (dh_c.astype(jnp.float32) * scale_f32).astype(dh_c.dtype)
            gh_acc = tuple(a + u.astype(jnp.float32) * scale_f32 for a, u in zip(gh_acc, gh_upd))
            return (lx + mx, lz + mz, gh_acc), dh_c

          (lx, lz, gh_out), grad_rh_l = jax.lax.scan(
              _body_l, (jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32), init_gh_l), (rh_l, ry_l, rs_l)
          )
          return lx, lz, gh_out, grad_rh_l.reshape((b_l, sl_l, e_l))

        init_gh_l = tuple(jnp.zeros_like(p, dtype=jnp.float32) for p in head_loc_leaves)
        m_x_l, m_z_l, gh_mid_l, dh_m_l = _local_scan(init_gh_l, h_m_loc, y_m_loc, s_m_loc, wm_f32, z_loss_multiplier)
        p_x_l, p_z_l, gh_tot_l, dh_p_l = _local_scan(
            gh_mid_l, h_p_loc, y_p_loc, s_p_loc, wp_f32, mtp_z_loss_multiplier
        )
        m_x_g, m_z_g, p_x_g, p_z_g = jax.lax.psum((m_x_l, m_z_l, p_x_l, p_z_l), batch_axes)

        reduced_gh = []
        for g_l, pspec in zip(gh_tot_l, orig_phys_specs):
          scattered = False
          for d, ax_el in enumerate(pspec):
            d_axes = tuple(ax for ax in _flat_ax(ax_el) if ax in batch_axes)
            if d_axes and g_l.shape[d] % math.prod(int(mesh.shape[a]) for a in d_axes) == 0:
              rem_axes = tuple(ax for ax in batch_axes if ax not in d_axes)
              g_red = jax.lax.psum(g_l, rem_axes) if rem_axes else g_l
              g_red = jax.lax.psum_scatter(g_red, d_axes, scatter_dimension=d, tiled=True)
              reduced_gh.append(g_red)
              scattered = True
              break
          if not scattered:
            reduced_gh.append(jax.lax.psum(g_l, batch_axes))
        return m_x_g, m_z_g, p_x_g, p_z_g, dh_m_l, dh_p_l, tuple(reduced_gh)

      out_gh_specs = []
      for g_leaf, pspec in zip(head_leaves, orig_phys_specs):
        matched = False
        for d, ax_el in enumerate(pspec):
          d_axes = tuple(ax for ax in _flat_ax(ax_el) if ax in batch_axes)
          if d_axes and g_leaf.shape[d] % math.prod(int(mesh.shape[a]) for a in d_axes) == 0:
            ax_entry = d_axes[0] if len(d_axes) == 1 else d_axes
            out_gh_specs.append(
                jax.sharding.PartitionSpec(*(ax_entry if i == d else None for i in range(g_leaf.ndim)))
            )
            matched = True
            break
        if not matched:
          out_gh_specs.append(rep_spec)

      shmap_fn = jax.shard_map(
          _local_dual_body,
          mesh=mesh,
          in_specs=(in_h_spec, in_y_spec, in_y_spec, in_h_spec, in_y_spec, in_y_spec) + (rep_spec,) * len(head_leaves),
          out_specs=(rep_spec, rep_spec, rep_spec, rep_spec, in_h_spec, in_h_spec, tuple(out_gh_specs)),
          check_vma=False,
      )
      m_x, m_z, p_x, p_z, dh_m_full, dh_p_full, gh_sharded_leaves = shmap_fn(
          h_m, y_m, s_m, h_p, y_p, s_p, *head_leaves
      )
      gh_tot = jax.tree_util.tree_unflatten(head_treedef, gh_sharded_leaves)
      w_comb = wm_f32 * m_x + wp_f32 * p_x
      b_m, sl_m, e_m = h_m.shape
      b_p, sl_p, e_p = h_p.shape
      residuals = (gh_tot, dh_m_full, dh_p_full, c_other, c_rest, b_m, sl_m, e_m, b_p, sl_p, e_p)
      return (w_comb, m_x, m_z, p_x, p_z), residuals

    rh_m, ry_m, rs_m, b_m, sl_m, e_m = _prepare(h_m, y_m, s_m)
    rh_p, ry_p, rs_p, b_p, sl_p, e_p = _prepare(h_p, y_p, s_p)

    def _scan_pass(init_gh, rh, ry, rs, scale_f32, z_mult):
      def _body(acc, cd):
        lx, lz, gh_acc = acc
        hc, yc, sc = cd
        hc = _maybe_shard_with_name(hc, chunked_hidden_spec)
        yc = _maybe_shard_with_name(yc, chunked_data_spec)
        sc = _maybe_shard_with_name(sc, chunked_data_spec)
        (mx, mz), (gh_upd, dh_c) = jax.value_and_grad(
            lambda p, h: _chunk_ce(p, c_other, c_rest, h, yc, sc, z_mult), argnums=(0, 1), has_aux=True
        )(eff_head, hc)
        dh_c = _maybe_shard_with_name((dh_c.astype(jnp.float32) * scale_f32).astype(dh_c.dtype), chunked_hidden_spec)
        gh_acc = jax.tree_util.tree_map(
            lambda a, u: a + u.astype(jnp.float32) * scale_f32, gh_acc, gh_upd
        )
        return (lx + mx, lz + mz, gh_acc), dh_c

      (lx, lz, gh_out), grad_rh = jax.lax.scan(
          _body, (jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32), init_gh), (rh, ry, rs)
      )
      return lx, lz, gh_out, _maybe_shard_with_name(grad_rh, reshaped_hidden_spec)

    init_gh = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), eff_head)
    m_x, m_z, gh_mid, grad_rh_m = _scan_pass(init_gh, rh_m, ry_m, rs_m, wm_f32, z_loss_multiplier)
    p_x, p_z, gh_tot, grad_rh_p = _scan_pass(gh_mid, rh_p, ry_p, rs_p, wp_f32, mtp_z_loss_multiplier)
    w_comb = wm_f32 * m_x + wp_f32 * p_x
    residuals = (gh_tot, grad_rh_m, grad_rh_p, c_other, c_rest, b_m, sl_m, e_m, b_p, sl_p, e_p)
    return (w_comb, m_x, m_z, p_x, p_z), residuals

  def _dual_ce_bwd(residuals, cotangents):
    comb_cot = cotangents[0]
    gh_tot, grad_rh_m, grad_rh_p, c_other, c_rest, b_m, sl_m, e_m, b_p, sl_p, e_p = residuals
    grad_head = jax.tree_util.tree_map(lambda g, dt: (g * comb_cot).astype(dt), gh_tot, head_dtypes)
    dh_m = _reshape((grad_rh_m.astype(jnp.float32) * comb_cot).astype(grad_rh_m.dtype), (b_m, sl_m, e_m), hidden_spec)
    dh_p = _reshape((grad_rh_p.astype(jnp.float32) * comb_cot).astype(grad_rh_p.dtype), (b_p, sl_p, e_p), hidden_spec)
    grad_other = jax.tree_util.tree_map(jnp.zeros_like, c_other)
    grad_rest = jax.tree_util.tree_map(jnp.zeros_like, c_rest)
    return (grad_head, grad_other, grad_rest, dh_m, None, None, None, dh_p, None, None, None)

  _dual_ce.defvjp(_dual_ce_fwd, _dual_ce_bwd)
  return _dual_ce(
      head_params,
      other_params,
      rest,
      hidden_states,
      labels,
      segmentation,
      jnp.asarray(main_weight, dtype=jnp.float32),
      mtp_hidden_states,
      mtp_labels,
      mtp_segmentation,
      jnp.asarray(mtp_weight, dtype=jnp.float32),
  )
