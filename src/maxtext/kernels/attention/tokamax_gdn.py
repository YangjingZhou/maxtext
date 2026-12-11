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
"""Thin MaxText adapter for the Tokamax Gated Delta Net (`gated_delta_net`) kernel."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import importlib
from typing import Any

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from maxtext.common.common_types import Array

TOKAMAX_GDN_CHUNK_SIZE = 64
TOKAMAX_GDN_UNPACKED_CHUNK_SIZES = (16, 32, 64, 128, 256, 512)
TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES = (16, 32, 64, 128)
TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME = "gdn_chunk_states"
TOKAMAX_GDN_CP_RESIDUAL_CHECKPOINT_NAME = "gdn_cp_s_in"
_VENDORED = "maxtext.kernels.attention.third_party_gdn.tokamax._src"


def _tokamax_gdn_op() -> Callable[..., tuple[Array, Array | None]]:
  """Returns `tokamax.ops.gated_delta_net` of the installed tokamax, or raises a clear `ImportError`."""
  try:
    from tokamax import ops as tokamax_ops  # pylint: disable=import-outside-toplevel,g-import-not-at-top

    return tokamax_ops.gated_delta_net
  except (ImportError, AttributeError) as e:
    raise ImportError("use_tokamax_gdn=True requires a tokamax build providing `tokamax.ops.gated_delta_net`.") from e


def _vendored_gdn_op() -> Callable[..., tuple[Array, Array | None]]:
  """Returns the vendored Tokamax `gated_delta_net` (`third_party_gdn`, tokamax 0.0.19.dev20261210)."""
  from maxtext.kernels.attention.third_party_gdn.tokamax._src.ops.kda import api as gdn_api  # pylint: disable=import-outside-toplevel,g-import-not-at-top

  return gdn_api.gated_delta_net


def enable_cross_compile() -> None:
  """Skips the vendored kernels' "running on a TPU" device check and keeps Mosaic lowering on a CPU host.

  Set globally (not as a context) because the custom-VJP backward is traced outside the forward call.
  """
  from absl import flags as absl_flags  # pylint: disable=import-outside-toplevel,g-import-not-at-top
  from maxtext.kernels.attention.third_party_gdn.tokamax._src import config as gdn_config  # pylint: disable=import-outside-toplevel,g-import-not-at-top

  if not gdn_config.cross_compile.value:
    absl_flags.FLAGS.vgdn_tokamax_cross_compile = True


def _enable_or_reject_cross_compile(vendored: bool) -> None:
  if vendored:
    enable_cross_compile()
  else:
    raise NotImplementedError(
        "use_tokamax_gdn=True does not yet support offline CPU->TPU cross-compilation; "
        "run on TPU or set use_tokamax_gdn=False."
    )


def set_chain_precision(precision: str) -> None:
  """Sets the vendored kernels' serial state-chain matmul precision (`highest`, `high`, `default`), process-wide.

  Read when the kernels are traced (forward and custom-VJP backward), so it is a global flag, not a context.
  """
  from absl import flags as absl_flags  # pylint: disable=import-outside-toplevel,g-import-not-at-top
  from maxtext.kernels.attention.third_party_gdn.tokamax._src import config as gdn_config  # pylint: disable=import-outside-toplevel,g-import-not-at-top

  del gdn_config  # Imported to define the flag.
  if absl_flags.FLAGS["vgdn_tokamax_kda_chain_precision"].value != precision:
    absl_flags.FLAGS.vgdn_tokamax_kda_chain_precision = precision


def _tokamax_tpu_gdn_op(
    *, chunk_size: int, two_pass_bf16: bool, mini_batch: int | None = None, vendored: bool = False
) -> Callable[..., tuple[Array, Array | None]]:
  """Returns a configured `GatedDeltaNet` op (installed tokamax, or the vendored one with `vendored=True`).

  Only the vendored build takes `mini_batch`; the installed one keeps its original configuration.
  """
  try:
    if vendored:
      from maxtext.kernels.attention.third_party_gdn.tokamax._src.ops.kda import pallas_mosaic_tpu as gdn_tpu  # pylint: disable=import-outside-toplevel,g-import-not-at-top

      cfg = gdn_tpu.Config(chunk_size=chunk_size, two_pass_bf16=two_pass_bf16, mini_batch=mini_batch)
      return gdn_tpu.PallasMosaicTpuGatedDeltaNet(config=cfg)
    from tokamax.ops import tpu as tokamax_tpu  # pylint: disable=import-outside-toplevel,g-import-not-at-top

    cfg = tokamax_tpu.GatedDeltaNetConfig(chunk_size=chunk_size, two_pass_bf16=two_pass_bf16)
    return tokamax_tpu.GatedDeltaNet(config=cfg)
  except (ImportError, AttributeError, TypeError) as e:
    raise ImportError(
        "gdn_two_pass_bf16=True requires a tokamax build providing "
        "`tokamax.ops.tpu.GatedDeltaNet` and `tokamax.ops.tpu.GatedDeltaNetConfig(two_pass_bf16=...)`."
    ) from e


def _tokamax_cp_metadata_cls(vendored: bool = False) -> type[Any]:
  """Returns Tokamax KDA `ContextParallelMetadata` (installed tokamax, or the vendored one), or raises `ImportError`."""
  package = _VENDORED if vendored else "tokamax._src"
  for module_path in (f"{package}.ops.kda", f"{package}.ops.kda.cp_utils"):
    try:
      mod = importlib.import_module(module_path)
      return mod.ContextParallelMetadata
    except (ImportError, AttributeError):
      continue
  raise ImportError(
      "Sequence-sharded context parallelism with use_tokamax_gdn=True requires a tokamax build providing "
      "`ContextParallelMetadata` (`tokamax._src.ops.kda.ContextParallelMetadata`)."
  )


def _resolve_implementation(
    query: Array,
    implementation: str | Sequence[str] | None,
    vendored: bool = False,
) -> Any:
  """Resolves the Tokamax GDN implementation strictly without TPU->XLA fallback.

  CPU->TPU AOT (Mosaic lowering on a CPU host) is only enabled for the vendored kernels
  (`vendored=True`, m3 `gdn_kernel='tokamax_gdn'`); the installed-tokamax path keeps raising.
  """
  if implementation is not None:
    return implementation
  host_backend = jax.default_backend()
  if pltpu.is_tpu_device():
    if host_backend != "tpu":
      _enable_or_reject_cross_compile(vendored)
    return "mosaic"
  backend = host_backend
  if not isinstance(query, jax.core.Tracer) and hasattr(query, "devices"):
    try:
      devs = query.devices()
      if devs:
        backend = next(iter(devs)).platform
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  else:
    aval_sharding = getattr(getattr(query, "aval", None), "sharding", None)
    aval_mesh = getattr(aval_sharding, "mesh", None)
    abstract_device = getattr(aval_mesh, "abstract_device", None)
    if abstract_device is not None and getattr(abstract_device, "platform", None) is not None:
      backend = abstract_device.platform
  if backend == "tpu":
    if host_backend != "tpu":
      _enable_or_reject_cross_compile(vendored)
    return "mosaic"
  if backend == "cpu":
    return "xla"
  raise NotImplementedError(
      f"Tokamax GDN Mosaic kernel requires TPU (or CPU for reference tests), got backend={backend!r}."
  )


def _normalize_active_cp_axes(
    mesh: jax.sharding.Mesh | None,
    cp_axis: str | tuple[str, ...] | None,
) -> tuple[str, ...]:
  """Normalizes `cp_axis` and returns the active (`size > 1`) mesh axes."""
  if cp_axis is None:
    raw_axes: tuple[str, ...] = ()
  elif isinstance(cp_axis, str):
    raw_axes = (cp_axis,) if cp_axis else ()
  else:
    raw_axes = tuple(ax for ax in cp_axis if ax)
  if not raw_axes:
    return ()
  if mesh is None:
    raise ValueError("tokamax_chunk_gated_delta_rule requires `mesh` when `cp_axis` is provided.")
  missing_axes = [ax for ax in raw_axes if ax not in mesh.axis_names]
  if missing_axes:
    raise ValueError(
        f"tokamax_chunk_gated_delta_rule got cp_axis={raw_axes} with axes {tuple(missing_axes)} "
        f"missing from mesh.axis_names={mesh.axis_names}."
    )
  active_axes = tuple(ax for ax in raw_axes if int(mesh.shape[ax]) > 1)
  if len(active_axes) > 1:
    raise ValueError(
        "tokamax_chunk_gated_delta_rule supports at most one active sequence-CP mesh axis, "
        f"got {active_axes} with sizes {tuple(int(mesh.shape[ax]) for ax in active_axes)}."
    )
  return active_axes


def tokamax_chunk_gated_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    b: Array,
    *,
    chunk_size: int = TOKAMAX_GDN_CHUNK_SIZE,
    initial_state: Array | None = None,
    output_final_state: bool = False,
    use_qk_norm_in_gdn: bool = True,
    compute_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    two_pass_bf16: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    cp_axis: str | tuple[str, ...] | None = None,
    segment_ids: Array | None = None,
    residual_checkpoint_name: str | None = TOKAMAX_GDN_RESIDUAL_CHECKPOINT_NAME,
    cp_residual_checkpoint_name: str | None = TOKAMAX_GDN_CP_RESIDUAL_CHECKPOINT_NAME,
    implementation: str | Sequence[str] | None = None,
    mini_batch: int | None = None,
    vendored: bool = False,
) -> tuple[Array, Array | None]:
  """Evaluates chunked Gated Delta Net via `tokamax.ops.gated_delta_net` in `[B, T, H, D]` layout.

  `g` is passed pre-activated in float32 (`use_gate_in_kernel=False`) so GSPMD/explicit sharding
  reduces `A_log`/`dt_bias` gradients outside `shard_map` and preserves padding `g = 0.0` masking.
  `b` is passed pre-sigmoid in its input dtype (`use_beta_sigmoid_in_kernel=True`) so the op computes
  `sigmoid(b.astype(float32))` internally and skips `base.GatedDeltaNet`'s effectful post-sigmoid
  `checkify.debug_check` under `jax.checkpoint` rematerialization.

  Args:
    query: Query tensor of shape `[B, T, H_QK, K]`.
    key: Key tensor of shape `[B, T, H_QK, K]`.
    value: Value tensor of shape `[B, T, H_V, V]`.
    g: Pre-activated natural-log decay gate of shape `[B, T, H_V]`.
    b: Pre-sigmoid beta logits of shape `[B, T, H_V]`.
    chunk_size: Chunk length (`(16, 32, 64, 128, 256, 512)` unpacked; `(16, 32, 64, 128)` packed or seq-CP).
    initial_state: Optional initial recurrent state `[B, H_V, K, V]`.
    output_final_state: Whether to return the final recurrent state.
    use_qk_norm_in_gdn: Whether to L2-normalize `query` and `key` inside the kernel.
    compute_dtype: Compute dtype for `(query, key, value)` and returned `final_state`.
    two_pass_bf16: Whether to enable two-pass `bfloat16` triangular inversion on Mosaic TPU.
    mesh: Active JAX `Mesh` when `cp_axis` is provided.
    cp_axis: Sequence context-parallel mesh axis name(s).
    segment_ids: Optional `[B, T]` packed document segment IDs (`<= 0` for padding).
    residual_checkpoint_name: `jax.ad_checkpoint.checkpoint_name` tag for chunk state residuals.
    cp_residual_checkpoint_name: `jax.ad_checkpoint.checkpoint_name` tag for sequence-CP incoming state.
    implementation: Optional explicit Tokamax backend override (`"mosaic"` or `"xla"`).
    mini_batch: Optional value heads per Mosaic grid step (multiple of the GQA group, divides `H_V`).
    vendored: Runs the vendored Tokamax kernels of `kernels/attention/third_party_gdn` instead of the installed
      tokamax (m3 `gdn_kernel='tokamax_gdn'`); they also allow CPU->TPU AOT and `mini_batch`.

  Returns:
    `(output, final_state)` with `output` matching `query.dtype` and `final_state` in `compute_dtype` (or `None`).
  """
  active_cp_axes = _normalize_active_cp_axes(mesh, cp_axis)
  cp_enabled = len(active_cp_axes) == 1
  if cp_enabled:
    if initial_state is not None:
      raise NotImplementedError("tokamax_chunk_gated_delta_rule sequence-CP does not support `initial_state`.")
    if output_final_state:
      raise NotImplementedError("tokamax_chunk_gated_delta_rule sequence-CP does not support `output_final_state=True`.")

  allowed_chunk_sizes = (
      TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES
      if (segment_ids is not None or cp_enabled)
      else TOKAMAX_GDN_UNPACKED_CHUNK_SIZES
  )
  if isinstance(chunk_size, bool) or chunk_size not in allowed_chunk_sizes:
    mode_desc = "packed or sequence-CP " if (segment_ids is not None or cp_enabled) else ""
    raise NotImplementedError(
        f"tokamax_chunk_gated_delta_rule {mode_desc}requires chunk_size in {allowed_chunk_sizes}, got {chunk_size}."
    )
  seq_len = query.shape[1]
  if seq_len % chunk_size != 0:
    raise ValueError(
        f"tokamax_chunk_gated_delta_rule requires sequence length ({seq_len}) to be divisible by "
        f"chunk_size ({chunk_size})."
    )
  if segment_ids is not None and segment_ids.shape != query.shape[:2]:
    raise ValueError(
        f"tokamax_chunk_gated_delta_rule requires segment_ids shape {query.shape[:2]}, got {segment_ids.shape}."
    )

  gated_delta_net = _vendored_gdn_op() if vendored else _tokamax_gdn_op()
  initial_dtype = query.dtype
  query_c = query.astype(compute_dtype)
  key_c = key.astype(compute_dtype)
  value_c = value.astype(compute_dtype)
  g_f32 = g.astype(jnp.float32)
  segment_ids_i32 = segment_ids.astype(jnp.int32) if segment_ids is not None else None
  resolved_impl = _resolve_implementation(query_c, implementation, vendored)

  if cp_enabled and resolved_impl == "mosaic" and (query.shape[-1] % 128 != 0 or value.shape[-1] % 128 != 0):
    raise NotImplementedError(
        "Tokamax GDN Mosaic sequence-CP requires key and value head dimensions to be multiples of 128, "
        f"got head_k_dim={query.shape[-1]}, head_v_dim={value.shape[-1]}."
    )

  cp_metadata = None
  if cp_enabled:
    assert mesh is not None
    cp_meta_cls = _tokamax_cp_metadata_cls(vendored)
    cp_metadata = cp_meta_cls(
        mesh=mesh,
        axis_name=active_cp_axes[0],
        cp_residual_checkpoint_name=cp_residual_checkpoint_name,
    )

  call_kwargs = {
      "query": query_c,
      "key": key_c,
      "value": value_c,
      "gate": g_f32,
      "beta": b,
      "initial_state": initial_state,
      "output_final_state": output_final_state,
      "use_qk_l2norm": use_qk_norm_in_gdn,
      "use_gate_in_kernel": False,
      "use_beta_sigmoid_in_kernel": True,
      "chunk_size": chunk_size,
      "segment_ids": segment_ids_i32,
      "context_parallel_metadata": cp_metadata,
      "residual_checkpoint_name": residual_checkpoint_name,
  }

  if (two_pass_bf16 or mini_batch is not None) and resolved_impl == "mosaic":
    mosaic_op = _tokamax_tpu_gdn_op(
        chunk_size=chunk_size, two_pass_bf16=two_pass_bf16, mini_batch=mini_batch, vendored=vendored
    )
    out, final_state = mosaic_op(**call_kwargs)
  else:
    out, final_state = gated_delta_net(**call_kwargs, implementation=resolved_impl)

  if out.dtype != initial_dtype:
    out = out.astype(initial_dtype)
  if final_state is not None and final_state.dtype != compute_dtype:
    final_state = final_state.astype(compute_dtype)
  # `base.GatedDeltaNet._fwd` ("xla") ignores `residual_checkpoint_name`; tag `(out, final_state)` here to match
  # `PallasMosaicTpuGatedDeltaNet._tag_gdn_residuals` ("mosaic"), which also tags outputs alongside `GdnResiduals`.
  if residual_checkpoint_name is not None and resolved_impl == "xla":
    out = checkpoint_name(out, residual_checkpoint_name)
    if final_state is not None:
      final_state = checkpoint_name(final_state, residual_checkpoint_name)
  return out, final_state
