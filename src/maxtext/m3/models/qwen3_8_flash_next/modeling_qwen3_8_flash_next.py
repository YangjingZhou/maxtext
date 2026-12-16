# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.8-Flash-Next model in m3 format.

Self-contained single-file implementation following the m3 design
(go/maxtext-m3-design): the model owns every component of its architecture,
composed from Flax NNX primitives, with no shared decoder or attention class.

Sections (in dependency order):
  * Normalization layers and 4-stream gated residual (hyper-connection)
  * Gated DeltaNet recurrence (chunked and recurrent delta rules)
  * Gated DeltaNet (GDN) linear attention layer
  * Qwen Sparse Attention (QSA), indexer, and partial interleaved mRoPE
  * Sparse MoE block (routed experts, top-k router, gated shared expert)
  * SplitMix64 n-gram hashing and per-layer embedding (PLE)
  * Decoder layer, scannable 4-layer cycle, and scan helpers
  * Multi-token prediction (MTP) draft block
  * Cross-entropy, router load-balancing, and total training loss
  * Decoder backbone, top-level model, and factory
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Any

from flax import nnx
import jax
from jax import checkpoint_policies as cp
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import layout as jax_layout
import jax.numpy as jnp
import numpy as np
from maxtext.common.common_types import UntrainableParam
from maxtext.kernels.tokamax_splash_attention import splash_attention_kernel as tokamax_splash_kernel
from maxtext.kernels.tokamax_splash_attention import splash_attention_mask as tokamax_splash_mask
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core.sharding import (
    DefaultSharding,
    Sharding,
    TensorType,
    end_eager_placement,
    enter_mesh_scope,
    param_metadata,
    sharding_from_config,
)
from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as _qsa_bsa
from maxtext.m3.models.qwen3_8_flash_next import gdn_boundary
from maxtext.m3.models.qwen3_8_flash_next import hc_pallas
from maxtext.m3.models.qwen3_8_flash_next.block_sparse_attention import (
    compute_qsa_doc_start as _compute_qsa_doc_start,
    get_batch_mesh_axes,
    get_length_mesh_axes,
    resolve_auto_mesh_context,
)

get_heads_mesh_axes = _qsa_bsa.get_heads_mesh_axes
pack_qsa_block_mask_32bit = _qsa_bsa.pack_qsa_block_mask_32bit
from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import Qwen3_8FlashNextConfig


# =================================================================================================
# Sharding helpers
# =================================================================================================


def _mesh_axis_names(entry: Any) -> tuple[str, ...]:
  """Mesh axis names carried by one `PartitionSpec` entry."""
  if entry is None:
    return ()
  return (entry,) if isinstance(entry, str) else tuple(entry)


def _linear(
    in_features: int,
    out_features: int,
    sharding: Sharding | None,
    tensor_name: str,
    axes: tuple[str | None, str | None],
    **kwargs: Any,
) -> nnx.Linear:
  """Builds a bias-free `nnx.Linear` whose `(in_features, out_features)` kernel carries logical `axes`."""
  meta = param_metadata(sharding or DefaultSharding(), tensor_name, axes)
  return nnx.Linear(in_features, out_features, use_bias=False, kernel_metadata=meta, **kwargs)


def _depthwise_conv1d(
    features: int,
    kernel_size: int,
    sharding: Sharding | None,
    tensor_name: str,
    **kwargs: Any,
) -> nnx.Conv:
  """Builds a bias-free depthwise 1D `nnx.Conv` whose `(kernel_size, 1, features)` kernel shards over its channels."""
  meta = param_metadata(sharding or DefaultSharding(), tensor_name, (None, None, "conv_channels"))
  return nnx.Conv(
      in_features=features,
      out_features=features,
      kernel_size=(kernel_size,),
      feature_group_count=features,
      use_bias=False,
      kernel_metadata=meta,
      **kwargs,
  )


def get_norm_length_mesh_axes(sharding: Sharding | None = None) -> tuple[str, ...]:
  """Returns the active mesh axes `sharding` maps the `norm_length` axis onto when a multi-device mesh is set."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1:
    return ()
  spec = (sharding or DefaultSharding())("norm_length", ("norm_length",), TensorType.ACTIVATION)
  return tuple(ax for ax in _mesh_axis_names(spec[0]) if mesh.shape.get(ax, 1) > 1)


def shard_batch(x: jax.Array, sharding: Sharding | None = None, tensor_name: str = "hidden_states") -> jax.Array:
  """Constrains `(batch, norm_length, ...)` activations to the `batch` and `norm_length` axes of `sharding`."""
  if x.ndim == 0:
    return x
  mesh = jax.sharding.get_abstract_mesh()
  batch_axes = get_batch_mesh_axes(sharding)
  norm_axes = get_norm_length_mesh_axes(sharding) if x.ndim >= 2 else ()
  len_logical = "norm_length" if norm_axes else "length"
  length_axes = norm_axes if norm_axes else (get_length_mesh_axes(sharding) if x.ndim >= 2 else ())
  if batch_axes and x.shape[0] % math.prod(mesh.shape[ax] for ax in batch_axes) != 0:
    batch_axes = ()
  if length_axes and x.shape[1] % math.prod(mesh.shape[ax] for ax in length_axes) != 0:
    length_axes = ()
  if not batch_axes and not length_axes:
    return x
  axes = ["batch" if batch_axes else None, *([None] * (x.ndim - 1))]
  if length_axes:
    axes[1] = len_logical
  return (sharding or DefaultSharding()).constrain(x, tensor_name, tuple(axes))


# =================================================================================================
# Normalization layers and 4-stream gated residual (hyper-connection)
# =================================================================================================


class Qwen3_8RMSNorm(nnx.Module):
  """RMSNorm with zero-centered scale (1.0 + scale) and optional group size."""

  def __init__(
      self,
      dim: int,
      group_size: int | None = None,
      eps: float = 1e-6,
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs | None = None,
  ):
    del rngs
    self.dim, self.group_size, self.eps = dim, group_size, eps
    if group_size is not None and dim % group_size != 0:
      raise ValueError(f"dim ({dim}) not divisible by group_size ({group_size}).")
    self.scale = nnx.Param(
        jnp.zeros((dim,), dtype=jnp.float32), **param_metadata(sharding or DefaultSharding(), "scale", ("norm",))
    )

  def _norm(self, x: jax.Array) -> jax.Array:
    if self.group_size is not None:
      shape = x.shape
      x = x.reshape(*shape[:-1], -1, self.group_size)
      var = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
      return (x * jax.lax.rsqrt(var + self.eps)).reshape(shape)
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)

  def __call__(self, x: jax.Array) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    scale_f32 = 1.0 + self.scale[...].astype(jnp.float32)
    return (self._norm(x_f32) * scale_f32).astype(x.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _rms_norm_gated_op(x: jax.Array, gate: jax.Array, scale: jax.Array, eps: float, activation: str) -> jax.Array:
  """Memory-efficient Gated RMSNorm saving only compact rstd (1/128th size) for backward."""
  out, _ = _rms_norm_gated_fwd(x, gate, scale, eps, activation)
  return out


def _rms_norm_gated_fwd(x, gate, scale, eps, activation):
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  rstd = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  x_norm = (x_f32 * rstd).astype(orig_dtype)
  hidden = scale * x_norm
  g_f32 = gate.astype(jnp.float32)
  gate_act = jax.nn.sigmoid(g_f32) if activation == "sigmoid" else jax.nn.silu(g_f32)
  out = (hidden * gate_act).astype(orig_dtype)
  return out, (x, gate, scale, rstd)


def _rms_norm_gated_bwd(eps, activation, res, dout):
  del eps
  x, gate, scale, rstd = res
  orig_dtype = x.dtype
  dout_f32 = dout.astype(jnp.float32)
  x_f32 = x.astype(jnp.float32)
  xh = x_f32 * rstd
  x_norm_cast = xh.astype(orig_dtype).astype(jnp.float32)
  scale_f32 = scale.astype(jnp.float32)
  g_f32 = gate.astype(jnp.float32)
  if activation == "sigmoid":
    sg = jax.nn.sigmoid(g_f32)
    gate_act = sg
    dgate_act = sg * (1.0 - sg)
  else:
    sg = jax.nn.sigmoid(g_f32)
    gate_act = g_f32 * sg
    dgate_act = sg * (1.0 + g_f32 * (1.0 - sg))
  d_hidden = dout_f32 * gate_act
  d_gate = (dout_f32 * scale_f32 * x_norm_cast * dgate_act).astype(gate.dtype)
  reduce_axes = tuple(range(x.ndim - 1))
  d_scale = jnp.sum(d_hidden * x_norm_cast, axis=reduce_axes).astype(scale.dtype)
  dxh = (d_hidden * scale_f32).astype(orig_dtype).astype(jnp.float32)
  dx = (rstd * (dxh - xh * jnp.mean(dxh * xh, axis=-1, keepdims=True))).astype(orig_dtype)
  return dx, d_gate, d_scale


_rms_norm_gated_op.defvjp(_rms_norm_gated_fwd, _rms_norm_gated_bwd)


class Qwen3_8RMSNormGated(nnx.Module):
  """Gated RMSNorm with standard scale (init ones) and configurable gate activation."""

  def __init__(
      self,
      dim: int,
      eps: float = 1e-6,
      activation: str = "silu",
      *,
      kernel: str = "jax",
      sharding: Sharding | None = None,
      rngs: nnx.Rngs | None = None,
  ):
    del rngs
    self.dim, self.eps = dim, eps
    self.activation = activation
    self.kernel = str(kernel)
    self.sharding = sharding or DefaultSharding()
    if activation == "silu":
      self._act_fn = jax.nn.silu
    elif activation == "sigmoid":
      self._act_fn = jax.nn.sigmoid
    else:
      raise ValueError(f"Unsupported activation: {activation}. Expected 'silu' or 'sigmoid'.")
    self.scale = nnx.Param(
        jnp.ones((dim,), dtype=jnp.float32), **param_metadata(self.sharding, "scale", ("norm",))
    )

  def __call__(self, x: jax.Array, gate: jax.Array) -> jax.Array:
    if self.kernel == "pallas":
      from maxtext.m3.models.qwen3_8_flash_next import gdn_rmsnorm_gated_pallas  # pylint: disable=import-outside-toplevel

      return gdn_rmsnorm_gated_pallas.rms_norm_gated_pallas(
          x, gate, self.scale[...], eps=self.eps, activation=self.activation, sharding=self.sharding
      )
    return _rms_norm_gated_op(x, gate, self.scale[...], self.eps, self.activation)


def l2norm(x: jax.Array, dim: int = -1, eps: float = 1e-6) -> jax.Array:
  """L2 normalization along a dimension aligning with FLA library."""
  x_f32 = x.astype(jnp.float32)
  return (x_f32 * jax.lax.rsqrt(jnp.sum(jnp.square(x_f32), axis=dim, keepdims=True) + eps)).astype(x.dtype)


def pin_hidden_minor_layout(x: jax.Array) -> jax.Array:
  """Keeps `x` in hidden-minor (row-major) layout.

  With the `tpu7x-32` compile target the TPU backend picks a sequence-minor layout for the 4-stream view of the
  hyper-connection residual stream (`[batch, seq, 4, 2560]` as `{1,3,2,0}`, i.e. `{1,2,0}` for the flattened
  `[batch, seq, hc_count * emb_dim]`); the `tpu7x-64` target picks `{3,2,1,0}` / `{2,1,0}` instead. The Jellyfish
  fusion emitter then fails on the `hc_norm` / `combine` / scan-stacking fusions built on those tensors with
  "Cannot find a valid window" (libtpu 0.0.51 and 0.0.53.1). Pinning the residual stream and its `hc_norm` output to
  hidden-minor at every point below makes the same target compile (verified by compiling on CPU with XAOT).
  `layout_constraint_p` is linear, so the transpose applies the same constraint to the cotangent. The constraint adds
  no arithmetic; it only fixes the layout.
  """
  # Positional: the `Layout` parameter is `major_to_minor`, i.e. row-major = hidden-minor.
  layout = jax_layout.Layout(tuple(range(x.ndim)))
  return jax_layout.with_layout_constraint(x, layout)


def pin_ple_table_gather_layout(table: jax.Array) -> jax.Array:
  """Pins the frozen PLE table to the layout the gather consumes, without any arithmetic.

  The 12-12 compile-time peak census found a 4.768 GiB full-table relayout copy
  (`bf16[10000048,160]{1,0:T(8,128)(2,1)}`) alive across the whole backward scan in both the anchor and the bf16
  table variant: the argument arrives in the default layout and every gather needs a tiled copy of the whole table.
  `with_layout_constraint` is linear (the transpose applies the same constraint to the cotangent), so constraining the
  table at its use propagates the tiled layout back to the train-step argument: the landed layout equals the gather
  layout and the copy disappears. Tiling is TPU-specific and is ignored by the CPU backend.
  """
  if table.ndim != 2:
    raise ValueError(f"Frozen PLE table must be 2-D to pin the gather layout, got shape {table.shape}.")
  layout = jax_layout.Layout((1, 0), tiling=((8, 128), (2, 1)))
  return jax_layout.with_layout_constraint(table, layout)
def init_hyper_connection_streams(
    token_embeddings: jax.Array,
    hc_count: int = 4,
    sharding: Sharding | None = None,
) -> jax.Array:
  """Initializes residual stream by replicating token embeddings across streams."""
  streams = jnp.concatenate([token_embeddings] * hc_count, axis=-1)
  return shard_batch(pin_hidden_minor_layout(streams), sharding, "hyper_connection_streams")


# ---- Fused hyper-connection path (hc_fused) ---------------------------------------------------------------------
# The reference path reshapes the [..., hc_count * emb_dim] residual to [..., hc_count, emb_dim] and lets autodiff
# differentiate a float32 RMSNorm. On TPU that materializes float32 copies of the whole 4-stream residual (the
# normalized x saved for the backward pass, the squared input, the norm-backward intermediates) and inserts layout
# copies between the 2-D and 4-D views. The fused path below computes the same math on emb_dim-wide, lane-aligned
# slices of the 2-D tensor (no 4-D reshape), keeps every full-size tensor in the input/compute dtype, saves only
# per-token statistics plus the low-rank activations and the stream gate, and recomputes `normed` in the backward
# pass inside the fusions that consume it.


def _hc_slices(a: jax.Array, k: int, e: int) -> list[jax.Array]:
  return [a[..., i * e : (i + 1) * e] for i in range(k)]


def _hc_replicated(v: jax.Array) -> jax.Array:
  """Replicates a small parameter vector before it is sliced per stream.

  The norm scale is FSDP-sharded along its only axis; slicing the sharded vector into emb_dim-wide pieces makes
  GSPMD emit many tiny collective-permutes. One all-gather of the (40 KiB) vector is cheaper.
  """
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1 or any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return v
  return jax.lax.with_sharding_constraint(v, jax.sharding.PartitionSpec())


def _hc_mm(a: jax.Array, w: jax.Array, precision: Any) -> jax.Array:
  """a @ w over the last axis of `a`, as nnx.Linear computes it."""
  return jax.lax.dot_general(a, w, (((a.ndim - 1,), (0,)), ((), ())), precision=precision)


def _hc_mm_t(a: jax.Array, w: jax.Array, precision: Any) -> jax.Array:
  """a @ w.T over the last axis of `a`."""
  return jax.lax.dot_general(a, w, (((a.ndim - 1,), (1,)), ((), ())), precision=precision)


def _hc_wgrad(a: jax.Array, g: jax.Array, precision: Any) -> jax.Array:
  """Kernel cotangent of `a @ w`: contracts all leading (token) axes of `a` and `g`."""
  lead = tuple(range(a.ndim - 1))
  return jax.lax.dot_general(a, g, ((lead, lead), ((), ())), precision=precision)


def _hc_pre_forward(cfg, x, scale, w_down, w_up, w_inject):
  """Shared forward: returns outputs and the residuals for the backward pass."""
  k, e, eps, dt, prec, with_inject = cfg
  f32 = jnp.float32
  x_s = [xs.astype(f32) for xs in _hc_slices(x, k, e)]
  rstd = [jax.lax.rsqrt(jnp.mean(jnp.square(xs), axis=-1, keepdims=True) + eps) for xs in x_s]
  gain = _hc_slices(1.0 + _hc_replicated(scale).astype(f32), k, e)
  normed_s = [(xs * r * g).astype(x.dtype) for xs, r, g in zip(x_s, rstd, gain)]
  # `normed_c` is the fused `hc_norm` output: same hidden-minor layout constraint as the reference path.
  normed_c = pin_hidden_minor_layout(jnp.concatenate(normed_s, -1).astype(dt))
  pre_down = _hc_mm(normed_c, w_down.astype(dt), prec)
  down = jax.nn.silu(pre_down / k)
  up = jax.nn.sigmoid(_hc_mm(down, w_up.astype(dt), prec))
  prods = [us * ns for us, ns in zip(_hc_slices(up, k, e), normed_s)]
  acc = prods[0].astype(f32)
  for p_ in prods[1:]:
    acc = acc + p_.astype(f32)
  mixed = (acc / k).astype(prods[0].dtype).astype(x.dtype)
  logit_inj, inject = None, None
  if with_inject:
    logit_inj = _hc_mm(normed_c, w_inject.astype(dt), prec)
    inject = (2.0 * jax.nn.sigmoid(logit_inj / k)).astype(x.dtype)
  res = (x, jnp.concatenate(rstd, -1), scale, w_down, w_up, w_inject, pre_down, down, up, logit_inj)
  return (mixed, inject), res


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _hc_pre(cfg, x, scale, w_down, w_up, w_inject):
  return _hc_pre_forward(cfg, x, scale, w_down, w_up, w_inject)[0]


def _hc_pre_bwd(cfg, res, cts):
  k, e, _, dt, prec, with_inject = cfg
  x, rstd, scale, w_down, w_up, w_inject, pre_down, down, up, logit_inj = res
  d_mixed, d_inject = cts
  f32 = jnp.float32
  # Everything full-size is recomputed per emb_dim-wide stream slice from the residual-dtype input and the
  # per-token statistics, so XLA can fuse it into the consumers instead of materializing float32 copies.
  rstd_s = [rstd[..., i : i + 1] for i in range(k)]
  gain = _hc_slices(1.0 + _hc_replicated(scale).astype(f32), k, e)
  xhat = [xs.astype(f32) * r for xs, r in zip(_hc_slices(x, k, e), rstd_s)]
  normed_s = [(xh * g).astype(x.dtype) for xh, g in zip(xhat, gain)]
  normed_c = pin_hidden_minor_layout(jnp.concatenate(normed_s, -1).astype(dt))
  up_s = [us.astype(f32) for us in _hc_slices(up, k, e)]
  # Stream mix: mixed = mean_k(up_k * normed_k).
  dm = d_mixed.astype(f32) / k
  dz_up = jnp.concatenate([(dm * ns.astype(f32) * us * (1.0 - us)).astype(dt) for ns, us in zip(normed_s, up_s)], -1)
  d_down = _hc_mm_t(dz_up, w_up.astype(dt), prec)
  dw_up = _hc_wgrad(down, dz_up, prec)
  z = pre_down.astype(f32) / k
  sz = jax.nn.sigmoid(z)
  dz_down = (d_down.astype(f32) * sz * (1.0 + z * (1.0 - sz)) / k).astype(dt)
  dw_down = _hc_wgrad(normed_c, dz_down, prec)
  d_lin = _hc_mm_t(dz_down, w_down.astype(dt), prec).astype(f32)
  dw_inject = None
  if with_inject:
    si = jax.nn.sigmoid(logit_inj.astype(f32) / k)
    dz_inj = (d_inject.astype(f32) * 2.0 * si * (1.0 - si) / k).astype(dt)
    dw_inject = _hc_wgrad(normed_c, dz_inj, prec).astype(w_inject.dtype)
    d_lin = d_lin + _hc_mm_t(dz_inj, w_inject.astype(dt), prec).astype(f32)
  lead = tuple(range(x.ndim - 1))
  dx_s, d_scale_s = [], []
  for i, (xh, g, us, r) in enumerate(zip(xhat, gain, up_s, rstd_s)):
    # One rounding of d(normed) to the residual dtype (the reference accumulates it in that dtype too).
    dn = (dm * us + d_lin[..., i * e : (i + 1) * e]).astype(x.dtype).astype(f32)
    d_scale_s.append(jnp.sum(dn * xh, axis=lead))
    dxh = dn * g
    dx_s.append((r * (dxh - xh * jnp.mean(dxh * xh, axis=-1, keepdims=True))).astype(x.dtype))
  d_scale = _hc_replicated(jnp.concatenate(d_scale_s, -1)).astype(scale.dtype)
  return jnp.concatenate(dx_s, -1), d_scale, dw_down.astype(w_down.dtype), dw_up.astype(w_up.dtype), dw_inject


_hc_pre.defvjp(lambda cfg, *args: _hc_pre_forward(cfg, *args), _hc_pre_bwd)


class Qwen3_8GatedResidual(nnx.Module):
  """4-stream Gated Residual (Hyper-Connection) module."""

  def __init__(
      self,
      emb_dim: int,
      hc_count: int = 4,
      hc_lowrank: int = 320,
      *,
      use_combine: bool = True,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      fused: bool = False,
      kernel: str = "jax",
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if kernel not in ("jax", "pallas"):
      raise ValueError(f"Unsupported hyper-connection kernel: {kernel!r}.")
    self.emb_dim, self.hc_count = emb_dim, hc_count
    self.hc_lowrank, self.use_combine = hc_lowrank, use_combine
    # The Pallas kernel replaces the pre-block mix; `combine` uses the fused (2-D slice) formulation with it.
    self.kernel, self.sharding = kernel, sharding
    self.fused, self.eps = fused or kernel == "pallas", eps
    self.dtype, self.weight_dtype = dtype, weight_dtype

    # The concatenated `hc_count * emb_dim` stream dimension is the model dimension of these weights.
    hc_dim = hc_count * emb_dim
    self.hc_norm = Qwen3_8RMSNorm(hc_dim, group_size=emb_dim, eps=eps, sharding=sharding, rngs=rngs)
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.input_mix_weight_down = _linear(hc_dim, hc_lowrank, sharding, "input_mix_weight_down", ("embed", None), **kw)
    self.input_mix_weight_up = _linear(hc_lowrank, hc_dim, sharding, "input_mix_weight_up", (None, "embed"), **kw)
    self.block_inject_weight = (
        _linear(hc_dim, hc_count, sharding, "block_inject_weight", ("embed", None), **kw) if use_combine else None
    )

  def _mix(self, normed: jax.Array, out_dtype: Any) -> jax.Array:
    w_down = jax.nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
    w_up = jax.nn.sigmoid(self.input_mix_weight_up(w_down))
    shape = w_up.shape[:-1]
    w_up_streams = w_up.reshape(*shape, self.hc_count, self.emb_dim)
    normed_streams = normed.reshape(*shape, self.hc_count, self.emb_dim)
    return jnp.mean(w_up_streams * normed_streams, axis=-2).astype(out_dtype)

  def mix_input(self, hyper_input: jax.Array) -> jax.Array:
    """Mixes multiple residual streams into a single representation."""
    if hyper_input.shape[-1] != self.hc_count * self.emb_dim:
      raise ValueError(f"Expected {self.hc_count * self.emb_dim} features, got {hyper_input.shape[-1]}.")
    if self.fused:
      # The hidden-minor pin of the normed 4-stream residual lives on `normed_c` inside `_hc_pre` (the fused
      # `hc_norm` output), which is not materialized outside the custom VJP.
      return self._fused_pre(hyper_input, with_inject=False)[0]
    return self._mix(pin_hidden_minor_layout(self.hc_norm(hyper_input)), hyper_input.dtype)

  def _fused_pre(self, hyper_input: jax.Array, *, with_inject: bool) -> tuple[jax.Array, jax.Array | None]:
    lin = self.input_mix_weight_down
    if self.kernel == "pallas":
      return hc_pallas.hc_pre_pallas(
          hyper_input,
          self.hc_norm.scale[...],
          lin.kernel[...],
          self.input_mix_weight_up.kernel[...],
          self.block_inject_weight.kernel[...] if with_inject else None,
          hc_count=self.hc_count,
          eps=float(self.eps),
          dtype=jnp.dtype(lin.dtype),
          sharding=self.sharding,
      )
    cfg = (self.hc_count, self.emb_dim, float(self.eps), jnp.dtype(lin.dtype), lin.precision, with_inject)
    w_inject = self.block_inject_weight.kernel[...] if with_inject else None
    return _hc_pre(
        cfg,
        hyper_input,
        self.hc_norm.scale[...],
        lin.kernel[...],
        self.input_mix_weight_up.kernel[...],
        w_inject,
    )

  def before_block(self, hyper_input: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pre-block transformation computing mixed input and injection weights."""
    if hyper_input.shape[-1] != self.hc_count * self.emb_dim:
      raise ValueError(f"Expected {self.hc_count * self.emb_dim} features, got {hyper_input.shape[-1]}.")
    if self.block_inject_weight is None:
      raise ValueError("block_inject_weight is None (use_combine=False).")
    if self.fused:
      return self._fused_pre(hyper_input, with_inject=True)
    normed = pin_hidden_minor_layout(self.hc_norm(hyper_input))
    inject = (2.0 * jax.nn.sigmoid(self.block_inject_weight(normed) / self.hc_count)).astype(hyper_input.dtype)
    return self._mix(normed, hyper_input.dtype), inject

  def combine(
      self,
      hyper_input: jax.Array,
      block_output: jax.Array,
      injection_weights: jax.Array,
  ) -> jax.Array:
    """Injects block output into hyper-connection residual streams."""
    if self.fused:
      # Same products and adds on emb_dim-wide slices of the 2-D residual (no [..., hc_count, emb_dim] relayout).
      k, e = self.hc_count, self.emb_dim
      parts = [hs + block_output * injection_weights[..., i : i + 1] for i, hs in enumerate(_hc_slices(hyper_input, k, e))]
      # Residual update point: keep the hidden-minor layout constraint of the reference `combine`.
      return pin_hidden_minor_layout(jnp.concatenate(parts, -1).astype(hyper_input.dtype))
    inj = jnp.expand_dims(block_output, axis=-2) * jnp.expand_dims(injection_weights, axis=-1)
    return pin_hidden_minor_layout((hyper_input + inj.reshape(*hyper_input.shape)).astype(hyper_input.dtype))

  def combine_and_before_block(
      self,
      hyper_input: jax.Array,
      block_output: jax.Array,
      prev_injection_weights: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fuses `prev_hc.combine(hyper_input, block_output, prev_injection_weights)` with `self.before_block`."""
    if self.block_inject_weight is None:
      raise ValueError("block_inject_weight is None (use_combine=False).")
    if self.kernel == "pallas":
      lin = self.input_mix_weight_down
      return hc_pallas.hc_combine_and_pre_pallas(
          hyper_input,
          block_output,
          prev_injection_weights,
          self.hc_norm.scale[...],
          lin.kernel[...],
          self.input_mix_weight_up.kernel[...],
          self.block_inject_weight.kernel[...],
          hc_count=self.hc_count,
          eps=float(self.eps),
          dtype=jnp.dtype(lin.dtype),
          sharding=self.sharding,
      )
    x_mid = self.combine(hyper_input, block_output, prev_injection_weights)
    mixed, next_inject = self.before_block(x_mid)
    return x_mid, mixed, next_inject

  def combine_and_mix_input(
      self,
      hyper_input: jax.Array,
      block_output: jax.Array,
      prev_injection_weights: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    """Fuses `prev_hc.combine(hyper_input, block_output, prev_injection_weights)` with `self.mix_input`."""
    if self.kernel == "pallas":
      lin = self.input_mix_weight_down
      x_mid, mixed, _ = hc_pallas.hc_combine_and_pre_pallas(
          hyper_input,
          block_output,
          prev_injection_weights,
          self.hc_norm.scale[...],
          lin.kernel[...],
          self.input_mix_weight_up.kernel[...],
          None,
          hc_count=self.hc_count,
          eps=float(self.eps),
          dtype=jnp.dtype(lin.dtype),
          sharding=self.sharding,
      )
      return x_mid, mixed
    x_mid = self.combine(hyper_input, block_output, prev_injection_weights)
    return x_mid, self.mix_input(x_mid)

  def apply_block(
      self,
      hyper_input: jax.Array,
      block_fn: Callable[[jax.Array], jax.Array],
  ) -> jax.Array:
    """Executes before_block, applies block_fn, and combines.

    Args:
      hyper_input: Multi-stream residual representations with shape `(..., hc_count * emb_dim)`.
      block_fn: Callable mapping the mixed pre-block representation `(..., emb_dim)` to the
        single-stream block output `(..., emb_dim)`.

    Returns:
      The combined output `combine(hyper_input, block_fn(mixed), injection_weights)` with shape
      `(..., hc_count * emb_dim)`.
    """
    mixed, inject_gate = self.before_block(hyper_input)
    return self.combine(hyper_input, block_fn(mixed), inject_gate)


# =================================================================================================
# Gated DeltaNet recurrence (chunked and recurrent delta rules)
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


def _init_state(shape: tuple[int, ...], state: jax.Array | None) -> jax.Array:
  """Returns zero-initialized or float32-cast initial state."""
  return jnp.zeros(shape, jnp.float32) if state is None else state.astype(jnp.float32)


_block_doubling_unit_lower_inverse = m3_kernels.block_doubling_unit_lower_inverse


def _causal_conv1d(conv: nnx.Conv, x: jax.Array, segment_ids: jax.Array | None = None) -> jax.Array:
  """Applies depthwise causal 1D convolution, resetting tap history across packed `segment_ids` boundaries."""
  if segment_ids is None:
    return conv(x)
  seg = segment_ids.astype(jnp.int32)
  valid_tok = seg != 0
  x_clean = jnp.where(valid_tok[:, :, None], x, 0)
  w = jnp.squeeze(conv.kernel[...], axis=1).astype(x.dtype).astype(jnp.float32)
  halo = w.shape[0] - 1
  if halo == 0:
    return jnp.where(valid_tok[:, :, None], conv(x_clean), 0)
  x_pad = jnp.pad(x_clean.astype(jnp.float32), ((0, 0), (halo, 0), (0, 0)))
  seg_win = jnp.pad(seg, ((0, 0), (halo, 0)), constant_values=0)
  return m3_kernels.causal_conv1d_from_window(x_pad, w, seg_win, seg, x.dtype)


_GDN_PRECISIONS = {
    "highest": jax.lax.Precision.HIGHEST,
    "high": jax.lax.Precision.HIGH,
    "default": jax.lax.Precision.DEFAULT,
}


def _gdn_mm(a: jax.Array, b: jax.Array, prec: Any) -> jax.Array:
  return jnp.matmul(a, b, precision=prec, preferred_element_type=jnp.float32)


def _gdn_t(x: jax.Array) -> jax.Array:
  return jnp.swapaxes(x, -1, -2)


@functools.partial(jax.custom_vjp, nondiff_argnums=(7,))
def _gdn_two_phase_core(qg, qkm, kc, u, kd, dl, s0, prec):
  """State recurrence of the chunked gated delta rule with only the state update inside the scan.

  Inputs are chunk-major (leading axis = chunk n), float32, already in value-head space:
    qg [N,b,h,C,dk]  query * exp(g_cumsum) (* boundary mask)     kc [N,b,h,C,dk]  A^-1 (k beta exp(g))
    qkm [N,b,h,C,C]  (q k^T) * decay mask                         u  [N,b,h,C,dv]  A^-1 (v beta)
    kd [N,b,h,C,dk]  k * exp(g_last - g) (* boundary mask)        dl [N,b,h]       exp(g_last) (* keep mask)
    s0 [b,h,dk,dv]   initial state
  Recurrence: V_n = U_n - Kc_n S_n;  S_{n+1} = dl_n S_n + Kd_n^T V_n;  O_n = Qg_n S_n + QKm_n V_n.
  Only the two state matmuls run sequentially; the outputs and the whole backward except the two-matmul
  reverse state recurrence are batched over chunks.
  """
  o, _ = _gdn_two_phase_fwd(qg, qkm, kc, u, kd, dl, s0, prec)
  return o


def _gdn_two_phase_states(kc, u, kd, dl, s0, prec):
  def step(carry, xs):
    kc_n, u_n, kd_n, dl_n = xs
    v_n = u_n - _gdn_mm(kc_n, carry, prec)
    new = carry * dl_n[..., None, None] + _gdn_mm(_gdn_t(kd_n), v_n, prec)
    return new, (carry, v_n)

  s_last, (states, v) = jax.lax.scan(step, s0, (kc, u, kd, dl))
  return s_last, states, v


def _gdn_two_phase_fwd(qg, qkm, kc, u, kd, dl, s0, prec):
  _, states, v = _gdn_two_phase_states(kc, u, kd, dl, s0, prec)
  o = _gdn_mm(qg, states, prec) + _gdn_mm(qkm, v, prec)
  return o, (qg, qkm, kc, kd, dl, states, v)


def _gdn_two_phase_bwd(prec, res, d_o):
  qg, qkm, kc, kd, dl, states, v = res
  d_o = d_o.astype(jnp.float32)
  d_qg = _gdn_mm(d_o, _gdn_t(states), prec)
  d_qkm = _gdn_mm(d_o, _gdn_t(v), prec)
  d_v_out = _gdn_mm(_gdn_t(qkm), d_o, prec)
  d_s_out = _gdn_mm(_gdn_t(qg), d_o, prec) - _gdn_mm(_gdn_t(kc), d_v_out, prec)

  def step(carry, xs):  # carry = dL/dS_{n+1}
    d_s_out_n, kc_n, kd_n, dl_n = xs
    g_n = d_s_out_n + carry * dl_n[..., None, None] - _gdn_mm(_gdn_t(kc_n), _gdn_mm(kd_n, carry, prec), prec)
    return g_n, carry

  d_s0, h = jax.lax.scan(step, jnp.zeros_like(states[0]), (d_s_out, kc, kd, dl), reverse=True)
  d_v = d_v_out + _gdn_mm(kd, h, prec)
  d_kc = -_gdn_mm(d_v, _gdn_t(states), prec)
  d_kd = _gdn_mm(v, _gdn_t(h), prec)
  d_dl = jnp.sum(states * h, axis=(-1, -2))
  return d_qg, d_qkm, d_kc, d_v, d_kd, d_dl, d_s0


def _gdn_two_phase_fwd_rule(qg, qkm, kc, u, kd, dl, s0, prec):
  return _gdn_two_phase_fwd(qg, qkm, kc, u, kd, dl, s0, prec)


_gdn_two_phase_core.defvjp(_gdn_two_phase_fwd_rule, _gdn_two_phase_bwd)


def jax_chunk_gated_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    chunk_size: int = 64,
    initial_state: jax.Array | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    chunk_inverse: str = "block_doubling",
    segment_ids: jax.Array | None = None,
    init_seg: jax.Array | None = None,
    matmul_precision: str = "highest",
    two_phase: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
  """Chunked Gated DeltaNet forward pass in float32 with sequence boundaries.

  `two_phase=True` keeps only the state update in the chunk scan (`_gdn_two_phase_core`, custom VJP): the
  intra-chunk q k^T, the outputs and the backward except a two-matmul reverse state recurrence are batched
  over all chunks. Same math as the default scan, different association of the float32 products.

  `matmul_precision` sets the precision of the float32 chunk matmuls (`highest`: full float32, the default;
  `high`: three bfloat16 passes; `default`: one bfloat16 pass). The unit-lower inverse always runs at `highest`.
  """
  if chunk_inverse not in ("solve", "block_doubling"):
    raise ValueError(f"Expected chunk_inverse in ('solve', 'block_doubling'), got {chunk_inverse!r}.")
  init_dtype = value.dtype
  if use_qk_l2norm_in_kernel:
    query, key = l2norm(query, dim=-1, eps=1e-6), l2norm(key, dim=-1, eps=1e-6)

  query, key, value, beta, g = (jnp.swapaxes(x.astype(jnp.float32), 1, 2) for x in (query, key, value, beta, g))
  b, h_k, s, d_k = key.shape
  if query.shape[1] != h_k:
    raise ValueError(f"Expected query heads ({query.shape[1]}) to match key heads ({h_k}).")
  h = value.shape[1]
  if h % h_k != 0:
    raise ValueError(f"Expected value heads ({h}) divisible by key heads ({h_k}).")
  rep = h // h_k
  d_v = value.shape[-1]
  pad_size = (chunk_size - s % chunk_size) % chunk_size
  if pad_size > 0:
    query, key, value = (jnp.pad(x, ((0, 0), (0, 0), (0, pad_size), (0, 0))) for x in (query, key, value))
    beta, g = (jnp.pad(x, ((0, 0), (0, 0), (0, pad_size))) for x in (beta, g))
    if segment_ids is not None:
      segment_ids = jnp.pad(segment_ids, ((0, 0), (0, pad_size)))

  total_s = s + pad_size
  num_chunks = total_s // chunk_size
  beta_c = jnp.expand_dims(beta.reshape(b, h, num_chunks, chunk_size), -1)
  query = (query * (1.0 / jnp.sqrt(d_k))).reshape(b, h_k, num_chunks, chunk_size, d_k)
  key = key.reshape(b, h_k, num_chunks, chunk_size, d_k)
  v_beta = value.reshape(b, h, num_chunks, chunk_size, d_v) * beta_c
  g = g.reshape(b, h, num_chunks, chunk_size)

  prec = _GDN_PRECISIONS[matmul_precision]
  boundary = (
      gdn_boundary.prepare_chunk_masks(
          segment_ids, g, chunk_size=chunk_size, initial_state=initial_state, init_seg=init_seg
      )
      if segment_ids is not None
      else None
  )
  if boundary is None:
    g_cumsum = jnp.cumsum(g, axis=-1)
    decay_mask = jnp.tril(jnp.exp(jnp.tril(jnp.expand_dims(g_cumsum, -1) - jnp.expand_dims(g_cumsum, -2))))
    m_in = m_out = m_keep = valid_c = None
  else:
    g_cumsum, decay_mask, m_in, m_out, m_keep, valid_c = (
        boundary.g_cumsum,
        boundary.decay_mask,
        boundary.m_in,
        boundary.m_out,
        boundary.m_keep,
        boundary.valid_c,
    )
    query = jnp.where(valid_c[..., None], query, 0.0)
    key = jnp.where(valid_c[..., None], key, 0.0)
    beta_c = jnp.where(valid_c[..., None], beta_c, 0.0)
    v_beta = v_beta * jnp.where(valid_c[..., None], 1.0, 0.0)
  kk = jnp.matmul(key, jnp.swapaxes(key, -1, -2), precision=prec)
  strict_decay = jnp.tril(decay_mask, k=-1)
  if rep == 1:
    k_beta = key * beta_c
    s_mat = kk * beta_c * strict_decay
  else:
    beta_grp = beta_c.reshape(b, h_k, rep, num_chunks, chunk_size, 1)
    k_beta = (key[:, :, None, :, :, :] * beta_grp).reshape(b, h, num_chunks, chunk_size, d_k)
    s_mat = (kk[:, :, None, :, :, :] * beta_grp).reshape(b, h, num_chunks, chunk_size, chunk_size) * strict_decay
  if boundary is not None:
    k_beta = k_beta * jnp.where(valid_c[..., None], 1.0, 0.0)
  g_fwd_factor = jnp.exp(g_cumsum) if m_in is None else jnp.exp(g_cumsum) * m_in
  rhs = jnp.concatenate([v_beta, k_beta * jnp.expand_dims(g_fwd_factor, -1)], axis=-1)
  if chunk_inverse == "block_doubling":
    solved = jnp.matmul(_block_doubling_unit_lower_inverse(s_mat, chunk_size), rhs, precision=prec)
  else:
    i_plus_s = jnp.eye(chunk_size, dtype=jnp.float32) + s_mat
    solved = jax.scipy.linalg.solve_triangular(i_plus_s, rhs, lower=True, unit_diagonal=True)
  v_inv, k_cumdecay = jnp.split(solved, [d_v], axis=-1)

  init_state = _init_state((b, h, d_k, d_v), initial_state)

  if two_phase:

    def _rep(x):  # key-head -> value-head space: [b, h_k, N, C, d] -> [b, h, N, C, d]
      if rep == 1:
        return x
      return jnp.broadcast_to(x[:, :, None], (b, h_k, rep) + x.shape[2:]).reshape((b, h) + x.shape[2:])

    q_v, k_v = _rep(query), _rep(key)
    qk = _rep(jnp.matmul(query, jnp.swapaxes(key, -1, -2), precision=prec))
    g_exp_fwd = jnp.exp(g_cumsum) if m_in is None else jnp.exp(g_cumsum) * m_in
    qg = q_v * g_exp_fwd[..., None]
    qkm = qk * decay_mask
    dl = jnp.exp(g_cumsum[..., -1])
    if m_keep is not None:
      dl = dl * m_keep[..., 0]  # pylint: disable=unsubscriptable-object
    if m_out is not None:
      bwd_diff = jnp.where(m_out > 0.5, g_cumsum[..., -1:] - g_cumsum, -1e30)
      kd = k_v * (jnp.exp(bwd_diff) * m_out)[..., None]
    else:
      kd = k_v * jnp.exp(g_cumsum[..., -1:] - g_cumsum)[..., None]

    def cm(x):  # chunk-major: [b, h, N, ...] -> [N, b, h, ...]
      return jnp.moveaxis(x, 2, 0)

    core_chunks = _gdn_two_phase_core(cm(qg), cm(qkm), cm(k_cumdecay), cm(v_inv), cm(kd), cm(dl), init_state, prec)
    if valid_c is not None:
      core_chunks = jnp.where(cm(valid_c)[..., None], core_chunks, 0.0)
    final_state = None
    if output_final_state:
      final_state, _, _ = _gdn_two_phase_states(cm(k_cumdecay), cm(v_inv), cm(kd), cm(dl), init_state, prec)
    core_out = jnp.moveaxis(core_chunks, 0, 2).reshape(b, h, total_s, d_v)
    core_out = jnp.swapaxes(core_out[:, :, :s, :], 1, 2).astype(init_dtype)
    return core_out, final_state

  def _chunk_step(carry, xs):
    if boundary is None:
      q_in, k_in, v_i, k_cd_i, dm_i, g_i = xs
      m_in_i = m_out_i = m_keep_i = valid_i = None
    else:
      q_in, k_in, v_i, k_cd_i, dm_i, g_i, m_in_i, m_out_i, m_keep_i, valid_i = xs
    qk = jnp.matmul(q_in, jnp.swapaxes(k_in, -1, -2), precision=prec)
    if rep > 1:
      qk = jnp.broadcast_to(qk[:, :, None, :, :], (b, h_k, rep, chunk_size, chunk_size)).reshape(
          b, h, chunk_size, chunk_size
      )
      q_i = jnp.broadcast_to(q_in[:, :, None, :, :], (b, h_k, rep, chunk_size, d_k)).reshape(b, h, chunk_size, d_k)
      k_i = jnp.broadcast_to(k_in[:, :, None, :, :], (b, h_k, rep, chunk_size, d_k)).reshape(b, h, chunk_size, d_k)
    else:
      q_i, k_i = q_in, k_in
    v_new = v_i - jnp.matmul(k_cd_i, carry, precision=prec)
    g_exp_fwd = jnp.exp(g_i) if m_in_i is None else jnp.exp(g_i) * m_in_i
    attn_inter = jnp.matmul(q_i * jnp.expand_dims(g_exp_fwd, -1), carry, precision=prec)
    core_out = attn_inter + jnp.matmul(qk * dm_i, v_new, precision=prec)
    decay_last = jnp.expand_dims(jnp.exp(g_i[..., -1:]), -1)
    if m_keep_i is not None:
      decay_last = decay_last * jnp.expand_dims(m_keep_i, -1)
    if m_out_i is not None:
      bwd_diff = jnp.where(m_out_i > 0.5, g_i[..., -1:] - g_i, -1e30)
      g_diff_exp_state = jnp.expand_dims(jnp.exp(bwd_diff) * m_out_i, -1)
    else:
      g_diff_exp_state = jnp.expand_dims(jnp.exp(g_i[..., -1:] - g_i), -1)
    k_decay = k_i * g_diff_exp_state
    new_carry = carry * decay_last + jnp.matmul(jnp.swapaxes(k_decay, -1, -2), v_new, precision=prec)
    if valid_i is not None:
      core_out = jnp.where(valid_i[..., None], core_out, 0.0)
    return new_carry, core_out

  xs = tuple(jnp.moveaxis(x, 2, 0) for x in (query, key, v_inv, k_cumdecay, decay_mask, g_cumsum))
  if boundary is not None:
    xs = xs + tuple(jnp.moveaxis(x, 2, 0) for x in (m_in, m_out, m_keep, valid_c))
  final_state, core_chunks = jax.lax.scan(_chunk_step, init_state, xs)
  core_out = jnp.moveaxis(core_chunks, 0, 2).reshape(b, h, total_s, d_v)
  core_out = jnp.swapaxes(core_out[:, :, :s, :], 1, 2).astype(init_dtype)
  return core_out, (final_state if output_final_state else None)


def _gdn_shard_map(core, query, key, value, g, beta, segment_ids, sharding):
  """Runs `core(q, k, v, g, beta, seg)` per device under `shard_map` on multi-device AUTO meshes.

  The recurrence is independent across batch rows and value heads, so batch (and heads, when they are sharded
  and both head counts divide the shard count) stay sharded; the sequence axis is gathered.
  """
  b, _, h_k, _ = key.shape
  h = value.shape[2]
  ctx = resolve_auto_mesh_context(sharding, probe=query)
  if not ctx.active:
    return core(query, key, value, g, beta, segment_ids)
  b_spec = ctx.batch_spec(b)
  head_axes = get_heads_mesh_axes(ctx.sharding)
  n_head_shards = math.prod(ctx.mesh.shape[ax] for ax in head_axes) if head_axes else 1
  h_spec = head_axes if (head_axes and h_k % n_head_shards == 0 and h % n_head_shards == 0) else None
  P = jax.sharding.PartitionSpec
  x_spec, gb_spec = P(b_spec, None, h_spec, None), P(b_spec, None, h_spec)
  if segment_ids is None:
    return jax.shard_map(
        lambda q, k, v, g_, b_: core(q, k, v, g_, b_, None),
        mesh=ctx.shmap_mesh,
        in_specs=(x_spec, x_spec, x_spec, gb_spec, gb_spec),
        out_specs=x_spec,
        check_vma=False,
    )(query, key, value, g, beta)
  return jax.shard_map(
      core,
      mesh=ctx.shmap_mesh,
      in_specs=(x_spec, x_spec, x_spec, gb_spec, gb_spec, P(b_spec, None)),
      out_specs=x_spec,
      check_vma=False,
  )(query, key, value, g, beta, segment_ids)


def tokamax_gdn_chunk_gated_delta_rule_m3(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta_logits: jax.Array,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = True,
    segment_ids: jax.Array | None = None,
    matmul_precision: str = "highest",
    two_pass_bf16: bool = False,
    sharding: Sharding | None = None,
    implementation: str | None = None,
    chain_precision: str = "highest",
    mini_batch: int | None = None,
) -> jax.Array:
  """Chunked GDN through the vendored Tokamax `gated_delta_net` Mosaic kernels (forward and custom backward).

  The op takes GQA natively (value head i reads key head i // (h // h_k)), packed `segment_ids` with the same
  semantics as `gdn_boundary` (an id change starts a document, `<= 0` is padding that freezes the state, so a
  document continues across an inner padding run), `beta` as pre-sigmoid logits and `g` as the float32 log-decay.
  `matmul_precision='highest'` feeds float32 q/k/v (as the JAX path); otherwise bfloat16. `chain_precision` is the
  Mosaic precision of the serial state-chain matmuls (process-wide, `vgdn_tokamax_kda_chain_precision`);
  `mini_batch` the value heads per kernel step (None: the kernel heuristic).
  """
  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  tokamax_gdn.set_chain_precision(chain_precision)

  out_dtype = value.dtype
  cdt = jnp.float32 if matmul_precision == "highest" else jnp.bfloat16
  if implementation is None:
    mesh = jax.sharding.get_abstract_mesh()
    on_tpu = m3_kernels.is_tpu_mesh(mesh) if not mesh.empty else jax.default_backend() == "tpu"
    implementation = "mosaic" if on_tpu else "xla"
  if implementation == "mosaic" and jax.default_backend() != "tpu":
    # AOT cross-compilation (or PALLAS_INTERPRET=1 tests) from a CPU host.
    tokamax_gdn.enable_cross_compile()
  if segment_ids is not None:
    segment_ids = jnp.broadcast_to(segment_ids, key.shape[:2]).astype(jnp.int32)

  def _core(q, k, v, g_, b_, seg):
    out, _ = tokamax_gdn.tokamax_chunk_gated_delta_rule(
        q,
        k,
        v,
        g_,
        b_,
        chunk_size=chunk_size,
        use_qk_norm_in_gdn=use_qk_l2norm_in_kernel,
        compute_dtype=cdt,
        two_pass_bf16=two_pass_bf16,
        segment_ids=seg,
        implementation=implementation,
        mini_batch=mini_batch,
        vendored=True,  # the m3 `tokamax_gdn` kernel runs the vendored Tokamax of `third_party_gdn`
    )
    return out.astype(out_dtype)

  return _gdn_shard_map(_core, query, key, value, g, beta_logits, segment_ids, sharding)


@jax.named_call
def tokamax_gdn_fused_conv_gate_m3(
    qkv: jax.Array,
    conv_weight: jax.Array,
    a_raw: jax.Array,
    beta_logits: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = True,
    segment_ids: jax.Array | None = None,
    matmul_precision: str = "highest",
    two_pass_bf16: bool = False,
    sharding: Sharding | None = None,
    implementation: str | None = None,
    chain_precision: str = "highest",
    mini_batch: int | None = None,
    single_kernel_fwd: bool | None = None,
) -> jax.Array:
  """Fused `conv1d + silu + gate + beta + GDN` via vendored Tokamax Mosaic single-kernel forward + VJP."""
  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  tokamax_gdn.set_chain_precision(chain_precision)

  out_dtype = qkv.dtype
  cdt = jnp.float32 if matmul_precision == "highest" else jnp.bfloat16
  if implementation is None:
    mesh = jax.sharding.get_abstract_mesh()
    on_tpu = m3_kernels.is_tpu_mesh(mesh) if not mesh.empty else jax.default_backend() == "tpu"
    implementation = "mosaic" if on_tpu else "xla"
  if implementation == "mosaic" and jax.default_backend() != "tpu":
    tokamax_gdn.enable_cross_compile()
  if segment_ids is not None:
    segment_ids = jnp.broadcast_to(segment_ids, qkv.shape[:2]).astype(jnp.int32)

  def _run_local(qkv_l, cw_l, a_l, b_l, alog_l, dtb_l, seg_l, nk_l, nv_l):
    out, _ = tokamax_gdn.tokamax_fused_chunk_gated_delta_rule(
        qkv_l,
        cw_l,
        a_l,
        b_l,
        alog_l,
        dtb_l,
        num_k_heads=nk_l,
        num_v_heads=nv_l,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        chunk_size=chunk_size,
        use_qk_norm_in_gdn=use_qk_l2norm_in_kernel,
        compute_dtype=cdt,
        two_pass_bf16=two_pass_bf16,
        segment_ids=seg_l,
        implementation=implementation,
        mini_batch=mini_batch,
        single_kernel_fwd=single_kernel_fwd,
    )
    return out.astype(out_dtype)

  b = qkv.shape[0]
  ctx = resolve_auto_mesh_context(sharding, probe=qkv)
  if not ctx.active:
    return _run_local(qkv, conv_weight, a_raw, beta_logits, a_log, dt_bias, segment_ids, num_k_heads, num_v_heads)

  b_spec = ctx.batch_spec(b)
  head_axes = get_heads_mesh_axes(ctx.sharding)
  n_head_shards = math.prod(ctx.mesh.shape[ax] for ax in head_axes) if head_axes else 1
  h_spec = (
      head_axes
      if (head_axes and num_k_heads % n_head_shards == 0 and num_v_heads % n_head_shards == 0)
      else None
  )
  P = jax.sharding.PartitionSpec
  if h_spec is None:
    qkv_spec = P(b_spec, None, None)
    gb_spec = P(b_spec, None, None)
    out_spec = P(b_spec, None, None, None)
    if segment_ids is None:
      return jax.shard_map(
          lambda qkv_l, cw_l, a_l, b_l, alog_l, dtb_l: _run_local(
              qkv_l, cw_l, a_l, b_l, alog_l, dtb_l, None, num_k_heads, num_v_heads
          ),
          mesh=ctx.shmap_mesh,
          in_specs=(qkv_spec, P(None, None), gb_spec, gb_spec, P(None), P(None)),
          out_specs=out_spec,
          check_vma=False,
      )(qkv, conv_weight, a_raw, beta_logits, a_log, dt_bias)
    return jax.shard_map(
        lambda qkv_l, cw_l, a_l, b_l, alog_l, dtb_l, seg_l: _run_local(
            qkv_l, cw_l, a_l, b_l, alog_l, dtb_l, seg_l, num_k_heads, num_v_heads
        ),
        mesh=ctx.shmap_mesh,
        in_specs=(qkv_spec, P(None, None), gb_spec, gb_spec, P(None), P(None), P(b_spec, None)),
        out_specs=out_spec,
        check_vma=False,
    )(qkv, conv_weight, a_raw, beta_logits, a_log, dt_bias, segment_ids)

  # Head-sharded TP path: split Q/K/V and conv weights by head before shard_map so each shard
  # receives contiguous local [Q_local | K_local | V_local] with zero communication.
  s = qkv.shape[1]
  w_len = conv_weight.shape[0]
  kd = num_k_heads * head_k_dim
  q_4d = qkv[..., :kd].reshape(b, s, num_k_heads, head_k_dim)
  k_4d = qkv[..., kd : kd * 2].reshape(b, s, num_k_heads, head_k_dim)
  v_4d = qkv[..., kd * 2 :].reshape(b, s, num_v_heads, head_v_dim)
  wq_3d = conv_weight[:, :kd].reshape(w_len, num_k_heads, head_k_dim)
  wk_3d = conv_weight[:, kd : kd * 2].reshape(w_len, num_k_heads, head_k_dim)
  wv_3d = conv_weight[:, kd * 2 :].reshape(w_len, num_v_heads, head_v_dim)
  local_nk = num_k_heads // n_head_shards
  local_nv = num_v_heads // n_head_shards
  x_spec = P(b_spec, None, h_spec, None)
  w_spec = P(None, h_spec, None)
  gb_spec = P(b_spec, None, h_spec)

  def _tp_core(ql, kl, vl, wql, wkl, wvl, a_l, b_l, alog_l, dtb_l, seg_l):
    bl, sl = ql.shape[:2]
    qkv_l = jnp.concatenate(
        [ql.reshape(bl, sl, -1), kl.reshape(bl, sl, -1), vl.reshape(bl, sl, -1)], axis=-1
    )
    cw_l = jnp.concatenate(
        [wql.reshape(w_len, -1), wkl.reshape(w_len, -1), wvl.reshape(w_len, -1)], axis=-1
    )
    return _run_local(qkv_l, cw_l, a_l, b_l, alog_l, dtb_l, seg_l, local_nk, local_nv)

  if segment_ids is None:
    return jax.shard_map(
        lambda ql, kl, vl, wql, wkl, wvl, a_l, b_l, alog_l, dtb_l: _tp_core(
            ql, kl, vl, wql, wkl, wvl, a_l, b_l, alog_l, dtb_l, None
        ),
        mesh=ctx.shmap_mesh,
        in_specs=(x_spec, x_spec, x_spec, w_spec, w_spec, w_spec, gb_spec, gb_spec, P(h_spec), P(h_spec)),
        out_specs=x_spec,
        check_vma=False,
    )(q_4d, k_4d, v_4d, wq_3d, wk_3d, wv_3d, a_raw, beta_logits, a_log, dt_bias)
  return jax.shard_map(
      _tp_core,
      mesh=ctx.shmap_mesh,
      in_specs=(
          x_spec, x_spec, x_spec, w_spec, w_spec, w_spec, gb_spec, gb_spec, P(h_spec), P(h_spec), P(b_spec, None)
      ),
      out_specs=x_spec,
      check_vma=False,
  )(q_4d, k_4d, v_4d, wq_3d, wk_3d, wv_3d, a_raw, beta_logits, a_log, dt_bias, segment_ids)


def jax_recurrent_gated_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: jax.Array | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    segment_ids: jax.Array | None = None,
    init_seg: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Recurrent Gated DeltaNet forward pass in float32 with sequence boundaries."""
  if segment_ids is not None and segment_ids.shape != (query.shape[0], query.shape[1]):
    raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)={query.shape[:2]}.")
  prec = jax.lax.Precision.HIGHEST
  init_dtype = value.dtype
  if segment_ids is not None:
    valid_tok = segment_ids != 0
    query, key, value = (jnp.where(valid_tok[:, :, None, None], x, 0.0) for x in (query, key, value))
    beta, g = (jnp.where(valid_tok[:, :, None], x, 0.0) for x in (beta, g))
    seg_reset = jnp.moveaxis(m3_kernels.compute_segment_resets(segment_ids), 1, 0)
  else:
    seg_reset = None
  if use_qk_l2norm_in_kernel:
    query, key = l2norm(query, dim=-1, eps=1e-6), l2norm(key, dim=-1, eps=1e-6)

  b, _, h, d_k = key.shape
  d_v = value.shape[-1]
  query = jnp.swapaxes(query.astype(jnp.float32), 1, 2) * (1.0 / jnp.sqrt(d_k))
  key, value, beta, g = (jnp.swapaxes(x.astype(jnp.float32), 1, 2) for x in (key, value, beta, g))

  init_state = _init_state((b, h, d_k, d_v), initial_state)
  keep_t = valid_t = None
  if segment_ids is not None:
    keep, valid = gdn_boundary.prepare_recurrent_masks(segment_ids, g, initial_state=initial_state, init_seg=init_seg)
    keep_t, valid_t = jnp.moveaxis(keep, 2, 0), jnp.moveaxis(valid, 2, 0)

  def _step(state, inputs):
    # `xs` below appends `(keep_t, valid_t)` only when `keep_t` is set, so the per-step tuple has
    # the boundary masks exactly when they are applied.
    keep_i = valid_i = None
    if keep_t is not None:
      q_t, k_t, v_t, beta_t, g_t, keep_i, valid_i = inputs
    else:
      q_t, k_t, v_t, beta_t, g_t = inputs
    state = state * jnp.expand_dims(jnp.exp(g_t), (-1, -2))
    if keep_t is not None:
      state = state * keep_i[..., None, None]
    kv_mem = jnp.squeeze(jnp.matmul(jnp.expand_dims(k_t, -2), state, precision=prec), -2)
    delta = (v_t - kv_mem) * jnp.expand_dims(beta_t, -1)
    state = state + jnp.matmul(jnp.expand_dims(k_t, -1), jnp.expand_dims(delta, -2), precision=prec)
    out_t = jnp.squeeze(jnp.matmul(jnp.expand_dims(q_t, -2), state, precision=prec), -2)
    if valid_t is not None:
      out_t = out_t * valid_i[..., None]
    return state, out_t

  xs = tuple(jnp.moveaxis(x, 2, 0) for x in (query, key, value, beta, g))
  if keep_t is not None:
    xs = xs + (keep_t, valid_t)
  final_state, outs = jax.lax.scan(_step, init_state, xs)
  core_out = jnp.swapaxes(jnp.moveaxis(outs, 0, 2), 1, 2).astype(init_dtype)
  return core_out, (final_state if output_final_state else None)


# =================================================================================================
# Gated DeltaNet (GDN) linear attention layer
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


class Qwen3_8GatedDeltaNet(nnx.Module):
  """Gated DeltaNet (GDN) linear attention layer for Qwen3.8-Flash-Next."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_k_heads: int = 16,
      num_v_heads: int = 48,
      head_k_dim: int = 128,
      head_v_dim: int = 128,
      conv_kernel_size: int = 4,
      chunk_size: int = 64,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      output_gate_activation: str,
      chunk_inverse: str = "block_doubling",
      matmul_precision: str = "highest",
      kernel: str = "jax",
      tokamax_two_pass_bf16: bool = False,
      tokamax_chunk_size: int = 0,
      tokamax_chain_precision: str = "highest",
      tokamax_mini_batch: int = 0,
      tokamax_fused_conv_gate: bool = False,
      conv_impl: str = "gather",
      conv_boundary_elementwise: bool = False,
      two_phase: bool = False,
      fuse_shared_projections: bool = False,
      rmsnorm_gated_kernel: str = "jax",
      rngs: nnx.Rngs,
  ):
    sharding_obj = sharding or DefaultSharding()
    self.conv_boundary_elementwise = conv_boundary_elementwise
    self.two_phase = two_phase
    self.fuse_shared_projections = bool(fuse_shared_projections)
    if kernel not in ("jax", "tokamax_gdn"):
      raise ValueError(f"Expected kernel in ('jax', 'tokamax_gdn'), got {kernel!r}.")
    self.tokamax_two_pass_bf16 = tokamax_two_pass_bf16
    self.tokamax_chunk_size = tokamax_chunk_size or chunk_size
    self.tokamax_chain_precision, self.tokamax_mini_batch = tokamax_chain_precision, tokamax_mini_batch
    self.tokamax_fused_conv_gate = tokamax_fused_conv_gate
    if conv_impl not in ("gather", "shift"):
      raise ValueError(f"Expected conv_impl in ('gather', 'shift'), got {conv_impl!r}.")
    self.conv_impl = conv_impl
    self.kernel, self.sharding = kernel, sharding_obj
    if matmul_precision not in _GDN_PRECISIONS:
      raise ValueError(f"Expected matmul_precision in {tuple(_GDN_PRECISIONS)}, got {matmul_precision!r}.")
    self.matmul_precision = matmul_precision
    if chunk_inverse not in ("solve", "block_doubling"):
      raise ValueError(f"Expected chunk_inverse in ('solve', 'block_doubling'), got {chunk_inverse!r}.")
    self.emb_dim, self.chunk_size, self.chunk_inverse = emb_dim, chunk_size, chunk_inverse
    self.conv_kernel_size = conv_kernel_size
    self.num_k_heads, self.num_v_heads = num_k_heads, num_v_heads
    if num_v_heads % num_k_heads != 0:
      raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads}).")
    self.head_k_dim, self.head_v_dim = head_k_dim, head_v_dim
    self.output_gate_activation = output_gate_activation
    self.dtype = dtype
    self.sharding = sharding_obj

    self.key_dim = num_k_heads * head_k_dim
    self.value_dim = num_v_heads * head_v_dim
    conv_dim = self.key_dim * 2 + self.value_dim

    # `in_proj_qkv` emits the query, key, and value head groups one after another, so a contiguous split of its
    # features is not a split over heads: only the model dimension is sharded (no tensor parallelism).
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.in_proj_qkv = _linear(emb_dim, conv_dim, sharding, "in_proj_qkv", ("embed", None), **kw)
    self.in_proj_z = _linear(emb_dim, self.value_dim, sharding, "in_proj_z", ("embed", None), **kw)
    self.in_proj_b = _linear(emb_dim, num_v_heads, sharding, "in_proj_b", ("embed", None), **kw)
    self.in_proj_a = _linear(emb_dim, num_v_heads, sharding, "in_proj_a", ("embed", None), **kw)

    self.conv1d = _depthwise_conv1d(
        conv_dim,
        conv_kernel_size,
        sharding,
        "conv1d",
        padding="CAUSAL",
        precision=jax.lax.Precision.HIGHEST if jnp.dtype(dtype) != jnp.bfloat16 else None,
        **kw,
    )
    u = jax.random.uniform(rngs.params(), (num_v_heads,), minval=0.01, maxval=16.0)
    head_meta = param_metadata(sharding or DefaultSharding(), "A_log", (None,))
    self.A_log = nnx.Param(jnp.log(u.astype(jnp.float32)), **head_meta)  # pylint: disable=invalid-name
    self.dt_bias = nnx.Param(
        jnp.ones((num_v_heads,), dtype=jnp.float32), **param_metadata(sharding or DefaultSharding(), "dt_bias", (None,))
    )
    self.norm = Qwen3_8RMSNormGated(
        head_v_dim,
        eps=eps,
        activation=output_gate_activation,
        kernel=rmsnorm_gated_kernel,
        sharding=sharding,
        rngs=rngs,
    )
    self.out_proj = _linear(self.value_dim, emb_dim, sharding, "out_proj", (None, "embed"), **kw)

  def _context_parallel_axes(
      self,
      seq_len: int,
      initial_state: jax.Array | None,
      output_final_state: bool,
  ) -> tuple[str, ...]:
    """Mesh axes to keep the sequence sharded on through the recurrence, or `()` for the unsharded rule.

    The context-parallel rule covers training: no carried-in state, no state returned, and a per-shard sequence that
    is a whole number of chunks. Everything else (decode, ragged lengths) runs the unsharded rule, where the
    partitioner gathers the sequence.
    """
    if self.sharding is None or initial_state is not None or output_final_state:
      return ()
    length_axes = get_length_mesh_axes(self.sharding)
    if not length_axes:
      return ()
    mesh = jax.sharding.get_abstract_mesh()
    if seq_len % (math.prod(mesh.shape[ax] for ax in length_axes) * self.chunk_size) != 0:
      return ()
    return length_axes

  def __call__(
      self,
      hidden_states: jax.Array,
      attention_mask: jax.Array | None = None,
      initial_state: jax.Array | None = None,
      output_final_state: bool = False,
      segment_ids: jax.Array | None = None,
      init_seg: jax.Array | None = None,
      *,
      mask_from_segments: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array | None]:
    b, s, _ = hidden_states.shape
    if segment_ids is not None and segment_ids.shape != (b, s):
      raise ValueError(f"segment_ids shape {segment_ids.shape} must match (batch, seq_len)=({b}, {s}).")
    eff_seg = segment_ids
    if eff_seg is not None and attention_mask is not None:
      eff_seg = jnp.where(attention_mask != 0, eff_seg, 0)
    if attention_mask is not None:
      hidden_states = (hidden_states * jnp.expand_dims(attention_mask, -1)).astype(hidden_states.dtype)
    if eff_seg is not None:
      hidden_states = jnp.where((eff_seg != 0)[:, :, None], hidden_states, 0)

    if self.fuse_shared_projections:
      dt = self.dtype
      x_c = hidden_states.astype(dt)
      w_qkv_ba = jnp.concatenate(
          [
              self.in_proj_qkv.kernel[...].astype(dt),
              self.in_proj_b.kernel[...].astype(dt),
              self.in_proj_a.kernel[...].astype(dt),
          ],
          axis=1,
      )
      # Tag the fused projection output itself (not just the qkv slice!) so `qkv_proj=device`
      # skips recomputing the entire GEMM + AG in backward for beta/a too.
      qkv_ba = checkpoint_name(jnp.dot(x_c, w_qkv_ba), "qkv_proj")
      c_dim = self.in_proj_qkv.out_features
      hv = self.num_v_heads
      qkv = qkv_ba[..., :c_dim]
      beta_logits_fused = qkv_ba[..., c_dim : c_dim + hv]
      a_raw_fused = qkv_ba[..., c_dim + hv :]
    else:
      qkv = checkpoint_name(self.in_proj_qkv(hidden_states), "qkv_proj")
      beta_logits_fused = None
      a_raw_fused = None
    if (
        self.kernel == "tokamax_gdn"
        and self.tokamax_fused_conv_gate
        and initial_state is None
        and not output_final_state
        and init_seg is None
        # Inputs already have the decoder's padding mask applied. Packed Tokamax
        # handles padding and document boundaries from the same segment IDs.
        # Independent masks still need the explicit key/value/decay masking below.
        and (attention_mask is None or (mask_from_segments and segment_ids is not None))
    ):
      beta_logits = beta_logits_fused if beta_logits_fused is not None else self.in_proj_b(hidden_states)
      a_raw = a_raw_fused if a_raw_fused is not None else self.in_proj_a(hidden_states)
      conv_w = self.conv1d.kernel[...][:, 0, :]
      core_attn_out = tokamax_gdn_fused_conv_gate_m3(
          qkv,
          conv_w,
          a_raw,
          beta_logits,
          self.A_log[...],
          self.dt_bias[...],
          num_k_heads=self.num_k_heads,
          num_v_heads=self.num_v_heads,
          head_k_dim=self.head_k_dim,
          head_v_dim=self.head_v_dim,
          chunk_size=self.tokamax_chunk_size,
          chain_precision=self.tokamax_chain_precision,
          mini_batch=self.tokamax_mini_batch or None,
          use_qk_l2norm_in_kernel=True,
          segment_ids=segment_ids,
          matmul_precision=self.matmul_precision,
          two_pass_bf16=self.tokamax_two_pass_bf16,
          sharding=self.sharding,
      )
      last_state = None
      # Defer in_proj_z past GDN recurrence so z (352 MiB @ B=7) is not held live across GDN.
      z = self.in_proj_z(hidden_states).reshape(b, s, self.num_v_heads, self.head_v_dim)
      core_attn_out = self.norm(core_attn_out, z).reshape(b, s, self.value_dim)
      out = checkpoint_name(self.out_proj(core_attn_out), "out_proj")
      return (out, last_state) if output_final_state else out

    length_axes = self._context_parallel_axes(s, initial_state, output_final_state)
    batch_axes = ()
    conv_prec = jax.lax.Precision.HIGHEST if jnp.dtype(self.dtype) != jnp.bfloat16 else None
    if length_axes:
      batch_axes = get_batch_mesh_axes(self.sharding)
      mesh = jax.sharding.get_abstract_mesh()
      if b % math.prod(mesh.shape[ax] for ax in batch_axes) != 0:
        batch_axes = ()
      s_local = s // math.prod(mesh.shape[ax] for ax in length_axes)
      if s_local >= self.conv1d.kernel[...].shape[0] - 1:
        conv_out = m3_kernels.context_parallel_causal_conv1d(
            qkv,
            self.conv1d.kernel[...],
            batch_axes=batch_axes,
            length_axes=length_axes,
            sharding=self.sharding,
            dtype=self.dtype,
            segment_ids=eff_seg,
            precision=conv_prec,
        )
      else:
        conv_out = _causal_conv1d(self.conv1d, qkv, segment_ids=eff_seg)
      mixed_qkv = jax.nn.silu(conv_out)
    elif eff_seg is not None:
      if self.conv_impl == "shift":
        conv_out = gdn_boundary.segmented_causal_depthwise_conv1d_shift(
            qkv, self.conv1d.kernel[...], eff_seg, self.conv_kernel_size, dtype=self.dtype
        )
      else:
        conv_out = gdn_boundary.segmented_causal_depthwise_conv1d(
            qkv,
            self.conv1d.kernel[...],
            eff_seg,
            self.conv_kernel_size,
            dtype=self.dtype,
            boundary_elementwise=self.conv_boundary_elementwise,
        )
      mixed_qkv = jax.nn.silu(conv_out.astype(jnp.float32)).astype(self.dtype)
    else:
      mixed_qkv = jax.nn.silu(self.conv1d(qkv))
    z = self.in_proj_z(hidden_states).reshape(b, s, self.num_v_heads, self.head_v_dim)

    beta_logits = beta_logits_fused if beta_logits_fused is not None else self.in_proj_b(hidden_states)
    beta = jax.nn.sigmoid(beta_logits)
    a_raw_val = a_raw_fused if a_raw_fused is not None else self.in_proj_a(hidden_states)
    g = -jnp.exp(self.A_log[...].astype(jnp.float32)) * jax.nn.softplus(
        a_raw_val.astype(jnp.float32) + self.dt_bias[...].astype(jnp.float32)
    )

    kd = self.key_dim
    query = mixed_qkv[..., :kd].reshape(b, s, self.num_k_heads, self.head_k_dim)
    key = mixed_qkv[..., kd : kd * 2].reshape(b, s, self.num_k_heads, self.head_k_dim)
    value = mixed_qkv[..., kd * 2 :].reshape(b, s, self.num_v_heads, self.head_v_dim)

    if attention_mask is not None or eff_seg is not None:
      mask = (attention_mask != 0) if eff_seg is None else (eff_seg != 0)
      key = jnp.where(mask[:, :, None, None], key, 0.0)
      value = jnp.where(mask[:, :, None, None], value, 0.0)
      g = jnp.where(mask[:, :, None], g, 0.0)

    if s == 1 and initial_state is not None:
      if self.num_v_heads // self.num_k_heads > 1:
        rep = self.num_v_heads // self.num_k_heads
        query, key = jnp.repeat(query, rep, axis=2), jnp.repeat(key, rep, axis=2)
      core_attn_out, last_state = jax_recurrent_gated_delta_rule(
          query,
          key,
          value,
          g=g,
          beta=beta,
          initial_state=initial_state,
          output_final_state=output_final_state,
          use_qk_l2norm_in_kernel=True,
          segment_ids=eff_seg,
          init_seg=init_seg,
      )
    elif length_axes:
      core_attn_out, last_state = (
          m3_kernels.context_parallel_chunk_gated_delta_rule(
              query,
              key,
              value,
              g=g,
              beta=beta,
              batch_axes=batch_axes,
              length_axes=length_axes,
              chunk_size=self.chunk_size,
              use_qk_l2norm_in_kernel=True,
              chunk_inverse=self.chunk_inverse,
              segment_ids=eff_seg,
          ),
          None,
      )
    elif self.kernel == "tokamax_gdn" and initial_state is None and not output_final_state and init_seg is None:
      core_attn_out = tokamax_gdn_chunk_gated_delta_rule_m3(
          query,
          key,
          value,
          g=g,
          beta_logits=beta_logits,
          chunk_size=self.tokamax_chunk_size,
          chain_precision=self.tokamax_chain_precision,
          mini_batch=self.tokamax_mini_batch or None,
          use_qk_l2norm_in_kernel=True,
          segment_ids=segment_ids,
          matmul_precision=self.matmul_precision,
          two_pass_bf16=self.tokamax_two_pass_bf16,
          sharding=self.sharding,
      )
      last_state = None
    else:
      core_attn_out, last_state = jax_chunk_gated_delta_rule(
          query,
          key,
          value,
          g=g,
          beta=beta,
          chunk_size=self.chunk_size,
          initial_state=initial_state,
          output_final_state=output_final_state,
          use_qk_l2norm_in_kernel=True,
          chunk_inverse=self.chunk_inverse,
          segment_ids=eff_seg,
          init_seg=init_seg,
          matmul_precision=self.matmul_precision,
          two_phase=self.two_phase,
      )
    core_normed = self.norm(core_attn_out, z).reshape(b, s, self.value_dim)
    out = checkpoint_name(self.out_proj(core_normed), "out_proj")
    return (out, last_state) if output_final_state else out


# =================================================================================================
# Qwen Sparse Attention (QSA), indexer, and partial interleaved mRoPE
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments


def rotate_half(x: jax.Array) -> jax.Array:
  """Rotates half the hidden dimensions of the input."""
  return jnp.concatenate((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), axis=-1)


def apply_rotary_pos_emb(
    q: jax.Array,
    k: jax.Array | None = None,
    cos: jax.Array | None = None,
    sin: jax.Array | None = None,
    unsqueeze_dim: int = 1,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Applies Rotary Position Embedding to query and optionally key tensors."""
  if cos is None or sin is None:
    raise ValueError("cos and sin must be provided to apply_rotary_pos_emb.")
  cos, sin = jnp.expand_dims(cos, axis=unsqueeze_dim), jnp.expand_dims(sin, axis=unsqueeze_dim)
  d = cos.shape[-1]

  def _rot(x: jax.Array) -> jax.Array:
    return jnp.concatenate([(x[..., :d] * cos) + (rotate_half(x[..., :d]) * sin), x[..., d:]], axis=-1)

  return _rot(q) if k is None else (_rot(q), _rot(k))


class Qwen3_8RotaryEmbedding(nnx.Module):
  """Partial interleaved mRoPE for Qwen3.8-Flash-Next."""

  def __init__(
      self,
      head_dim: int,
      partial_rotary_factor: float = 0.25,
      rope_theta: float = 10000000.0,
      mrope_section: Sequence[int] = (11, 11, 10),
  ):
    self.mrope_section = tuple(mrope_section)
    dim = int(head_dim * partial_rotary_factor)
    if len(self.mrope_section) != 3 or sum(self.mrope_section) != dim // 2:
      raise ValueError(
          f"Expected 3 mrope_section values summing to {dim // 2} (rotary dim {dim} / 2), got {self.mrope_section}."
      )
    self.rotary_dim = dim
    self.rope_theta = float(rope_theta)
    inv_freq_np = 1.0 / (
        np.float64(self.rope_theta) ** (np.arange(0, self.rotary_dim, 2, dtype=np.float64) / np.float64(self.rotary_dim))
    )
    self._inv_freq = tuple(np.asarray(inv_freq_np, dtype=np.float32).tolist())

  @property
  def inv_freq(self) -> jax.Array:
    """Returns inverse frequencies precomputed in host `float64` and cast once to `float32`."""
    return jnp.asarray(self._inv_freq, dtype=jnp.float32)

  def apply_interleaved_mrope(self, freqs: jax.Array, mrope_section: Sequence[int]) -> jax.Array:
    """Interleaves multimodal frequency components."""
    freqs_t = freqs[0]
    for dim, offset in enumerate((1, 2), start=1):
      idx = slice(offset, mrope_section[dim] * 3, 3)
      freqs_t = freqs_t.at[..., idx].set(freqs[dim, ..., idx])
    return freqs_t

  def __call__(self, x: jax.Array, position_ids: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Generates cos and sin embeddings for input positions."""
    if position_ids.ndim == 2:
      position_ids = jnp.broadcast_to(position_ids[None, ...], (3, *position_ids.shape))
    freqs = position_ids[:, :, :, None].astype(jnp.float32) * self.inv_freq[None, None, None, :]
    freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
    emb = jnp.concatenate((freqs, freqs), axis=-1)
    return jnp.cos(emb).astype(x.dtype), jnp.sin(emb).astype(x.dtype)


def tiled_qsa_top_k(
    q_rot: jax.Array,
    block_keys: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    group_starts: jax.Array,
    segment_ids: jax.Array,
    *,
    compress_ratio: int,
    index_head_dim: int,
    k_top: int,
    block_chunk_size: int,
) -> tuple[jax.Array, jax.Array]:
  """Computes exact top-k QSA block scores and global block indices by scanning key-block chunks.

  Gradients through `tiled_qsa_top_k` are intentionally zero (`stop_gradient`) because QSA uses
  `top_vals` strictly for non-differentiable `int32` block selection.
  """
  b, s, h, q_d = q_rot.shape
  num_blocks = block_keys.shape[1]
  if block_chunk_size <= 0:
    raise ValueError(f"Expected block_chunk_size > 0, got {block_chunk_size}.")
  if k_top <= 0 or k_top > num_blocks:
    raise ValueError(f"Expected 1 <= k_top <= num_blocks ({num_blocks}), got k_top={k_top}.")
  if q_d != index_head_dim or block_keys.shape[-1] != index_head_dim:
    raise ValueError(
        f"Expected q_rot.shape[-1] ({q_d}) and block_keys.shape[-1] ({block_keys.shape[-1]}) "
        f"to equal index_head_dim ({index_head_dim})."
    )

  mesh = jax.sharding.get_abstract_mesh()
  is_explicit = not mesh.empty and any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types)
  if is_explicit:
    pspec = jax.sharding.PartitionSpec

    def _dim_spec(arr: jax.Array, dim: int) -> Any:
      shd = getattr(jax.typeof(arr), "sharding", None)
      sp = getattr(shd, "spec", None)
      return sp[dim] if sp is not None and len(sp) > dim else None

    def _ensure_explicit(arr: jax.Array, target: jax.sharding.PartitionSpec) -> jax.Array:
      shd = getattr(jax.typeof(arr), "sharding", None)
      sp = getattr(shd, "spec", None)
      cur = tuple(sp[i] if sp is not None and i < len(sp) else None for i in range(arr.ndim))
      if cur == tuple(target):
        return arr
      return jax.sharding.reshard(arr, target)

    b_ax = _dim_spec(q_rot, 0)
    if b_ax is None:
      b_ax = _dim_spec(block_keys, 0)
    s_ax = _dim_spec(q_rot, 1)
    q_rot = _ensure_explicit(q_rot, pspec(b_ax, s_ax, None, None))
    block_keys = _ensure_explicit(block_keys, pspec(b_ax, None, None))
    block_valid = _ensure_explicit(jax.lax.stop_gradient(block_valid), pspec(b_ax, None))
    block_seg_ids = _ensure_explicit(jax.lax.stop_gradient(block_seg_ids), pspec(b_ax, None))
    group_starts = _ensure_explicit(jax.lax.stop_gradient(group_starts), pspec(b_ax, None))
    segment_ids = _ensure_explicit(jax.lax.stop_gradient(segment_ids), pspec(b_ax, s_ax))

  mc = block_chunk_size
  num_chunks = (num_blocks + mc - 1) // mc
  m_pad = num_chunks * mc
  pad_m = m_pad - num_blocks

  bk_pad, bv_pad, bseg_pad, gstart_pad = block_keys, block_valid, block_seg_ids, group_starts
  if pad_m > 0:
    bk_pad = jnp.pad(bk_pad, ((0, 0), (0, pad_m), (0, 0)))
    bv_pad = jnp.pad(bv_pad, ((0, 0), (0, pad_m)), constant_values=False)
    bseg_pad = jnp.pad(bseg_pad, ((0, 0), (0, pad_m)), constant_values=0)
    gstart_pad = jnp.pad(gstart_pad, ((0, 0), (0, pad_m)), constant_values=0)

  bk_chunks = bk_pad.reshape(b, num_chunks, mc, index_head_dim).transpose(1, 0, 2, 3)
  bv_chunks = bv_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  bseg_chunks = bseg_pad.reshape(b, num_chunks, mc).transpose(1, 0, 2)
  gend_chunks = (gstart_pad + (compress_ratio - 1)).reshape(b, num_chunks, mc).transpose(1, 0, 2)

  q_dtype = q_rot.dtype
  bk_dtype = bk_chunks.dtype
  q_sharding = getattr(jax.typeof(q_rot), "sharding", None)
  bk_sharding = getattr(jax.typeof(bk_chunks), "sharding", None)

  def _impl(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    # Shard-local zero barriers keep scan-invariant masks tied to dynamic (q_in, bk_in) so
    # outer jax.checkpoint partial_eval cannot hoist [num_chunks, B, S, mc] tensors out of scan.
    unk_zero_bs = jax.lax.optimization_barrier(jnp.sum(q_in[:, :, :1, :1].astype(jnp.int32) * 0, axis=(2, 3)))
    unk_zero_b = jax.lax.optimization_barrier(jnp.sum(bk_in[:1, :, :1, :1].astype(jnp.int32) * 0, axis=(0, 2, 3)))

    sqrt_d = jnp.sqrt(float(index_head_dim))
    q_pos = (jnp.arange(s, dtype=jnp.int32)[None, :] + unk_zero_bs)[:, :, None]
    seg_q = (seg_in + unk_zero_bs)[:, :, None]
    q_nonpad = seg_q != 0
    bv_dyn = bv_in & (unk_zero_b[None, :, None] == 0)
    bseg_dyn = bseg_in + unk_zero_b[None, :, None]
    gend_dyn = gend_in + unk_zero_b[None, :, None]
    in_bounds_chunks = (jnp.arange(m_pad, dtype=jnp.int32) < num_blocks).reshape(num_chunks, mc)
    in_b_dyn = in_bounds_chunks[:, None, :] & (unk_zero_b[None, :, None] == 0)
    chunk_starts = (jnp.arange(num_chunks, dtype=jnp.int32) * mc)[:, None] + unk_zero_b[None, :]

    zero_bs1 = unk_zero_bs[:, :, None]
    init_vals = jnp.broadcast_to(zero_bs1.astype(jnp.float32) + jnp.float32(-jnp.inf), (b, s, k_top))
    init_idx = jnp.broadcast_to(zero_bs1, (b, s, k_top))

    def _scan_body(
        carry: tuple[jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
      run_vals, run_idx = carry
      bk_c, bv_c, bseg_c, gend_c, in_b_c, chunk_start = xs

      raw_scores = jnp.einsum("bthd,bmd->bthm", q_in.astype(jnp.float32), bk_c.astype(jnp.float32))
      scores = jnp.sum(jax.nn.relu(raw_scores), axis=2) / sqrt_d
      chunk_valid = bv_c[:, None, :] & (bseg_c[:, None, :] == seg_q) & (gend_c[:, None, :] <= q_pos) & q_nonpad
      masked_fill = jnp.where(in_b_c[:, None, :], jnp.float32(-1e9), jnp.float32(-jnp.inf))
      chunk_scores = jnp.where(chunk_valid, scores, masked_fill)

      # Placing run_vals before chunk_scores keeps input positions ordered by global block index,
      # so stable lax.top_k breaks score ties identically to dense top_k over all M blocks.
      cand_vals = jnp.concatenate([run_vals, chunk_scores], axis=-1)
      next_vals, pick = jax.lax.top_k(cand_vals, k_top)
      from_run = pick < k_top
      picked_run_idx = jnp.take_along_axis(run_idx, jnp.where(from_run, pick, 0), axis=-1)
      next_idx = jnp.where(from_run, picked_run_idx, chunk_start[:, None, None] + (pick - k_top))
      return (next_vals, next_idx), None

    (top_vals, top_indices), _ = jax.lax.scan(
        _scan_body,
        (init_vals, init_idx),
        (bk_in, bv_dyn, bseg_dyn, gend_dyn, in_b_dyn, chunk_starts),
    )
    return top_vals, top_indices

  @jax.custom_vjp
  def _kernel(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in)

  def _fwd(
      q_in: jax.Array,
      bk_in: jax.Array,
      bv_in: jax.Array,
      bseg_in: jax.Array,
      gend_in: jax.Array,
      seg_in: jax.Array,
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[()]]:
    # Outputs feed only non-differentiable int32 block selection; save zero scan residuals.
    return _impl(q_in, bk_in, bv_in, bseg_in, gend_in, seg_in), ()

  def _bwd(
      _res: tuple[()],
      _g: tuple[jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, None, None, None, None]:
    dq = (
        jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype, out_sharding=q_sharding)
        if is_explicit and q_sharding is not None
        else jnp.zeros((b, s, h, index_head_dim), dtype=q_dtype)
    )
    dbk = (
        jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype, out_sharding=bk_sharding)
        if is_explicit and bk_sharding is not None
        else jnp.zeros((num_chunks, b, mc, index_head_dim), dtype=bk_dtype)
    )
    return dq, dbk, None, None, None, None

  _kernel.defvjp(_fwd, _bwd)
  top_vals, top_indices = _kernel(q_rot, bk_chunks, bv_chunks, bseg_chunks, gend_chunks, segment_ids)
  return jax.lax.stop_gradient(top_vals), top_indices


class Qwen3_8QSAIndexer(nnx.Module):
  """MQA micro-block indexer selecting top-k complete blocks for QSA."""

  def __init__(
      self,
      emb_dim: int = 2560,
      index_n_heads: int = 4,
      index_kv_heads: int = 1,
      index_head_dim: int = 128,
      token_budget: int = 2048,
      compress_ratio: int = 4,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      mask_mode: str = "gather",
      block_chunk_size: int | None = None,
      local_idx_mode: str = "gather",
      rngs: nnx.Rngs,
  ):
    if index_kv_heads != 1:
      raise ValueError(f"Expected index_kv_heads == 1 (MQA indexer keys), got {index_kv_heads}.")
    if compress_ratio <= 0 or token_budget < compress_ratio:
      raise ValueError(
          "Expected compress_ratio > 0 and token_budget >= compress_ratio,"
          f" got compress_ratio={compress_ratio}, token_budget={token_budget}."
      )
    if mask_mode not in ("gather", "reshape"):
      raise ValueError(f"Expected mask_mode in ('gather', 'reshape'), got {mask_mode!r}.")
    if local_idx_mode not in ("gather", "prefix"):
      raise ValueError(f"Expected local_idx_mode in ('gather', 'prefix'), got {local_idx_mode!r}.")
    if block_chunk_size is not None and block_chunk_size <= 0:
      raise ValueError(f"Expected block_chunk_size > 0 or None, got {block_chunk_size}.")
    self.sharding = sharding or DefaultSharding()
    self.index_head_dim, self.index_n_heads = index_head_dim, index_n_heads
    self.token_budget = token_budget
    self.compress_ratio, self.block_topk = compress_ratio, token_budget // compress_ratio
    self.mask_mode = mask_mode
    self.block_chunk_size = block_chunk_size
    self.local_idx_mode = local_idx_mode

    # Query heads and the single key head share the output dimension, so only the model dimension is sharded.
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    index_dim = (index_n_heads + index_kv_heads) * index_head_dim
    self.index_qk_proj = _linear(emb_dim, index_dim, sharding, "index_qk_proj", ("embed", None), **kw)
    self.q_layernorm = Qwen3_8RMSNorm(index_head_dim, eps=eps, sharding=sharding, rngs=rngs)
    self.k_layernorm = Qwen3_8RMSNorm(index_head_dim, eps=eps, sharding=sharding, rngs=rngs)

  def __call__(
      self,
      hidden_states: jax.Array,
      position_embeddings: tuple[jax.Array, jax.Array],
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_token_mask: bool = True,
      block_chunk_size: int | None = None,
      *,
      doc_start: jax.Array | None = None,
      return_pallas_bitmap: bool = False,
      pallas_block_q: int | None = None,
      precomputed_qk: jax.Array | None = None,
  ) -> tuple[jax.Array | None, Any]:
    """Computes sparse token mask (B, 1, S, S) and document-local block indices (B, S, topk).

    Args:
      hidden_states: Input tensor of shape (batch, seq_len, emb_dim).
      position_embeddings: Tuple of (cos, sin) arrays for RoPE.
      attention_mask: Optional (B, S) mask; 0/False = padding, non-zero/True = active (NOT a PyTorch additive mask).
      segment_ids: Optional (B, S) 1-indexed document IDs (0 = padding); when both are given, padding from
        attention_mask is folded into segment_ids.
      return_token_mask: Whether to construct and return the (B, 1, S, S) boolean token mask.
      block_chunk_size: Optional key-block chunk size for tiled top-k when `return_token_mask` is False.
      doc_start: Optional precomputed (B, S) document-start token indices when `return_token_mask` is False.

    Returns:
      Tuple of (token_mask_or_none, selected_block_indices).
    """
    if attention_mask is not None and attention_mask.ndim != 2:
      raise ValueError(f"Expected 2D (B, S) attention_mask or None, got shape {attention_mask.shape}.")
    if block_chunk_size is not None and block_chunk_size <= 0:
      raise ValueError(f"Expected block_chunk_size > 0 or None, got {block_chunk_size}.")

    b, s, _ = hidden_states.shape
    c = self.compress_ratio
    full_cos, full_sin = position_embeddings
    mod: Qwen3_8QSAIndexer = self
    if not return_token_mask:
      # Block selection outputs non-differentiable int32 indices; detach inputs and params so
      # jax.linearize inside outer jax.checkpoint never traces JVP tangents through the indexer.
      hidden_states = jax.lax.stop_gradient(hidden_states)
      full_cos = jax.lax.stop_gradient(full_cos)
      full_sin = jax.lax.stop_gradient(full_sin)
      gd_ix, params_ix, rest_ix = nnx.split(self, nnx.Param, ...)
      mod = nnx.merge(gd_ix, jax.tree.map(jax.lax.stop_gradient, params_ix), rest_ix)

    curr_cos, curr_sin = full_cos[:, -s:, :], full_sin[:, -s:, :]
    if precomputed_qk is not None:
      qk = jax.lax.stop_gradient(precomputed_qk) if not return_token_mask else precomputed_qk
    else:
      qk = mod.index_qk_proj(hidden_states)
    q_dim = self.index_n_heads * self.index_head_dim
    q = mod.q_layernorm(qk[..., :q_dim].reshape(b, s, self.index_n_heads, self.index_head_dim))
    q_rot = apply_rotary_pos_emb(q, cos=curr_cos, sin=curr_sin, unsqueeze_dim=2)
    assert isinstance(q_rot, jax.Array)
    raw_keys = qk[..., q_dim:].reshape(b, s, self.index_head_dim)
    if not return_token_mask:
      _, _, updated_rest_ix = nnx.split(mod, nnx.Param, ...)
      if jax.tree.leaves(updated_rest_ix):
        nnx.update(self, updated_rest_ix)

    unpacked = segment_ids is None and attention_mask is None
    num_blocks = max(1, s // c)
    if return_token_mask:
      if segment_ids is None:
        segment_ids = jnp.ones((b, s), dtype=jnp.int32)
      if attention_mask is not None:
        segment_ids = jnp.where(attention_mask != 0, segment_ids, 0)
      same_doc = (segment_ids[:, :, None] == segment_ids[:, None, :]) & (segment_ids[:, :, None] != 0)
      doc_start = jnp.argmax(same_doc, axis=-1)
      local_pos, end_t = jnp.arange(s)[None, :] - doc_start, jnp.clip(jnp.arange(s) + c - 1, 0, s - 1)
      is_block_start = (
          (segment_ids != 0)
          & ((local_pos % c) == 0)
          & ((jnp.arange(s) + c - 1 < s)[None, :])
          & (segment_ids[:, end_t] == segment_ids)
      )
      group_starts = jax.vmap(lambda m: jnp.nonzero(m, size=num_blocks, fill_value=0)[0])(is_block_start)
      block_valid = jnp.arange(num_blocks)[None, :] < jnp.sum(is_block_start.astype(jnp.int32), axis=-1, keepdims=True)
      block_seg_ids = jnp.take_along_axis(segment_ids, group_starts, axis=1)
      block_token_idx = jnp.clip(group_starts[:, :, None] + jnp.arange(c)[None, None, :], 0, s - 1)
      block_keys_raw = jax.vmap(lambda k, idx: k[idx])(raw_keys, block_token_idx)
      pooled_keys = mod.k_layernorm(jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(raw_keys.dtype))
      cos_blk = jax.vmap(lambda cb, idx: cb[idx])(full_cos, group_starts)
      sin_blk = jax.vmap(lambda sb, idx: sb[idx])(full_sin, group_starts)
      res = apply_rotary_pos_emb(pooled_keys[:, :, None, :], cos=cos_blk, sin=sin_blk, unsqueeze_dim=2)
      assert isinstance(res, jax.Array)
      block_keys = res.squeeze(2)
    else:
      same_doc = None
      ctx = resolve_auto_mesh_context(getattr(self, "sharding", None), probe=raw_keys, require_length_axes=True)
      mesh = ctx.mesh
      sharding_obj = ctx.sharding
      use_seq_ag = ctx.active
      b_spec = ctx.batch_spec(b)

      def _replicated_on_seq(arr: jax.Array) -> jax.Array:
        return ctx.constrain(arr, jax.sharding.PartitionSpec(b_spec, *([None] * (arr.ndim - 1))))

      if unpacked and s >= c:
        segment_ids = jnp.ones((b, s), dtype=jnp.int32)
        doc_start = jnp.zeros((b, s), dtype=jnp.int32)
        usable_s = num_blocks * c
        group_starts = jnp.broadcast_to((jnp.arange(num_blocks, dtype=jnp.int32) * c)[None, :], (b, num_blocks))
        block_valid = jnp.ones((b, num_blocks), dtype=bool)
        block_seg_ids = jnp.ones((b, num_blocks), dtype=jnp.int32)
        # Pool keys and slice block RoPE shard-locally along sequence shards before all-gathering compact block_keys.
        l_axes = get_length_mesh_axes(sharding_obj) if use_seq_ag else ()
        l_shards = math.prod(mesh.shape[ax] for ax in l_axes) if l_axes else 1
        keys_src = raw_keys if (not use_seq_ag or usable_s % l_shards == 0) else _replicated_on_seq(raw_keys)
        cos_src = full_cos if (not use_seq_ag or usable_s % l_shards == 0) else _replicated_on_seq(full_cos)
        sin_src = full_sin if (not use_seq_ag or usable_s % l_shards == 0) else _replicated_on_seq(full_sin)
        block_keys_raw = keys_src[:, :usable_s, :].reshape(b, num_blocks, c, self.index_head_dim)
        pooled_keys = mod.k_layernorm(jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(raw_keys.dtype))
        cos_blk = cos_src[:, :usable_s:c, :]
        sin_blk = sin_src[:, :usable_s:c, :]
        res = apply_rotary_pos_emb(pooled_keys[:, :, None, :], cos=cos_blk, sin=sin_blk, unsqueeze_dim=2)
        assert isinstance(res, jax.Array)
        block_keys = _replicated_on_seq(res.squeeze(2))
      else:
        if segment_ids is None:
          segment_ids = jnp.ones((b, s), dtype=jnp.int32)
        if attention_mask is not None:
          segment_ids = jnp.where(attention_mask != 0, segment_ids, 0)
        seg_full = _replicated_on_seq(segment_ids)
        if doc_start is None:
          doc_start_full = jnp.zeros((b, s), dtype=jnp.int32) if unpacked else _compute_qsa_doc_start(seg_full)
        else:
          doc_start_full = _replicated_on_seq(doc_start)
        local_pos, end_t = jnp.arange(s)[None, :] - doc_start_full, jnp.clip(jnp.arange(s) + c - 1, 0, s - 1)
        is_block_start = (
            (seg_full != 0)
            & ((local_pos % c) == 0)
            & ((jnp.arange(s) + c - 1 < s)[None, :])
            & (seg_full[:, end_t] == seg_full)
        )
        group_starts = jax.vmap(lambda m: jnp.nonzero(m, size=num_blocks, fill_value=0)[0])(is_block_start)
        block_valid = jnp.arange(num_blocks)[None, :] < jnp.sum(is_block_start.astype(jnp.int32), axis=-1, keepdims=True)
        block_seg_ids = jnp.take_along_axis(seg_full, group_starts, axis=1)
        keys_full = _replicated_on_seq(raw_keys)
        cos_full = _replicated_on_seq(full_cos)
        sin_full = _replicated_on_seq(full_sin)
        block_token_idx = jnp.clip(group_starts[:, :, None] + jnp.arange(c)[None, None, :], 0, s - 1)
        block_keys_raw = jnp.take_along_axis(keys_full[:, :, None, :], block_token_idx[:, :, :, None], axis=1)
        pooled_keys = mod.k_layernorm(jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(raw_keys.dtype))
        cos_blk = jnp.take_along_axis(cos_full, group_starts[:, :, None], axis=1)
        sin_blk = jnp.take_along_axis(sin_full, group_starts[:, :, None], axis=1)
        res = apply_rotary_pos_emb(pooled_keys[:, :, None, :], cos=cos_blk, sin=sin_blk, unsqueeze_dim=2)
        assert isinstance(res, jax.Array)
        block_keys = _replicated_on_seq(res.squeeze(2))
        doc_start = doc_start_full

    k_top = min(self.block_topk, num_blocks)
    eff_chunk = None
    if return_pallas_bitmap and not return_token_mask:
      from maxtext.m3.models.qwen3_8_flash_next import qsa_pallas  # pylint: disable=g-import-not-at-top

      interpret = qsa_pallas._use_interpret()
      def_bq, def_bkv = qsa_pallas._default_block_sizes(s, 256, interpret=interpret)
      if pallas_block_q is not None and pallas_block_q > 0:
        def_bq = int(pallas_block_q)
      if (
          s % def_bq == 0
          and s % def_bkv == 0
          and self.index_head_dim % 128 == 0
          and k_top < num_blocks
      ):
        q_bm_t, tile_ne = qsa_pallas.qsa_indexer_bitmap_pallas(
            q_rot,
            block_keys,
            group_starts,
            block_valid,
            block_seg_ids,
            segment_ids,
            doc_start,
            None if (unpacked and s >= c) else is_block_start,
            k_top=k_top,
            compress_ratio=c,
            b_q=def_bq,
            b_kv=def_bkv,
            unpacked=(unpacked and s >= c),
            sharding=self.sharding,
        )
        return None, (q_bm_t, tile_ne)

    if not return_token_mask:
      eff_chunk = block_chunk_size if block_chunk_size is not None else self.block_chunk_size
      if eff_chunk is None:
        eff_chunk = min(512, self.block_topk)

    if eff_chunk is not None and num_blocks > eff_chunk:
      top_vals, top_indices = tiled_qsa_top_k(
          q_rot,
          block_keys,
          block_valid,
          block_seg_ids,
          group_starts,
          segment_ids,
          compress_ratio=c,
          index_head_dim=self.index_head_dim,
          k_top=k_top,
          block_chunk_size=eff_chunk,
      )
    else:
      raw_scores = jnp.einsum("bthd,bmd->bthm", q_rot.astype(jnp.float32), block_keys.astype(jnp.float32))
      scores = jnp.sum(jax.nn.relu(raw_scores), axis=2) / jnp.sqrt(float(self.index_head_dim))

      valid_q_block = (
          block_valid[:, None, :]
          & (block_seg_ids[:, None, :] == segment_ids[:, :, None])
          & ((group_starts + c - 1)[:, None, :] <= jnp.arange(s)[None, :, None])
          & (segment_ids[:, :, None] != 0)
      )

      top_vals, top_indices = jax.lax.top_k(jnp.where(valid_q_block, scores, -1e9), k_top)
    # Shard-local doc_start slice when queries are sequence-sharded along axis 1.
    if self.local_idx_mode == "prefix":
      # Only valid when every document's blocks are consecutive in `group_starts` and start at doc_start + c*j.
      # A padding run inside a document drops a block start, so the prefix count under-counts all later
      # blocks: the config-level `qsa_indexer_prefix_no_inner_padding` assertion is mandatory (G5 debt).
      if unpacked and s >= c:
        doc_local_idx = top_indices
      else:
        starts_before = jnp.cumsum(is_block_start.astype(jnp.int32), axis=1) - is_block_start.astype(jnp.int32)
        first_blk = jnp.take_along_axis(starts_before, doc_start.astype(jnp.int32), axis=1)
        doc_local_idx = top_indices - first_blk[:, :, None]
    else:
      doc_local_idx = (jnp.take_along_axis(group_starts[:, None, :], top_indices, axis=2) - doc_start[:, :, None]) // c
    selected_block_indices = jnp.where(top_vals > -1e8, doc_local_idx, -1).astype(jnp.int32)
    if self.block_topk > k_top:
      selected_block_indices = jnp.pad(
          selected_block_indices, ((0, 0), (0, 0), (0, self.block_topk - k_top)), constant_values=-1
      )

    if not return_token_mask:
      return None, selected_block_indices
    assert same_doc is not None
    if self.mask_mode == "reshape" and s <= self.token_budget:
      ar_k, ar_q = jnp.arange(s)[None, None, :], jnp.arange(s)[None, :, None]
      token_mask = (same_doc & (ar_k <= ar_q))[:, None, :, :]
      return token_mask, selected_block_indices
    m_local = jnp.arange(num_blocks)[None, None, :]
    in_topk = jnp.any(
        (selected_block_indices[:, :, :, None] == m_local) & (selected_block_indices[:, :, :, None] >= 0), axis=2
    )
    ar_k, ar_q = jnp.arange(s)[None, None, :], jnp.arange(s)[None, :, None]
    if self.mask_mode == "reshape" and unpacked:
      expanded = jnp.broadcast_to(in_topk[:, :, :, None], (b, s, num_blocks, c)).reshape(b, s, num_blocks * c)
      if num_blocks * c < s:
        pad_cols = jnp.broadcast_to(in_topk[:, :, -1:], (b, s, s - num_blocks * c))
        is_selected = jnp.concatenate([expanded, pad_cols], axis=-1)
      else:
        is_selected = expanded[..., :s]
      in_tail = ar_k >= (((ar_q + 1) // c) * c)
      token_mask = ((ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
      return token_mask, selected_block_indices
    if self.mask_mode == "reshape":
      lblk = jnp.clip(local_pos // c, 0, num_blocks - 1)
      one_hot_lblk = jax.nn.one_hot(lblk, num_blocks, dtype=jnp.bfloat16)
      is_selected = jnp.einsum("bqm,bkm->bqk", in_topk.astype(jnp.bfloat16), one_hot_lblk) > 0.5
      in_tail = local_pos[:, None, :] >= (((local_pos + 1) // c) * c)[:, :, None]
      token_mask = (same_doc & (ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
      return token_mask, selected_block_indices

    is_selected = jnp.take_along_axis(in_topk, jnp.clip((ar_k - doc_start[:, :, None]) // c, 0, num_blocks - 1), axis=-1)
    in_tail = ar_k >= (doc_start + ((jnp.arange(s)[None, :] - doc_start + 1) // c) * c)[:, :, None]
    token_mask = (same_doc & (ar_k <= ar_q) & (is_selected | in_tail))[:, None, :, :]
    return token_mask, selected_block_indices


class Qwen3_8SparseAttention(nnx.Module):
  """Qwen Sparse Attention (QSA) with RMSNorm, gated output, and micro-block indexer."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_query_heads: int = 24,
      num_kv_heads: int = 2,
      head_dim: int = 256,
      partial_rotary_factor: float = 0.25,
      rope_theta: float = 10000000.0,
      mrope_section: Sequence[int] = (11, 11, 10),
      index_n_heads: int = 4,
      index_kv_heads: int = 1,
      index_head_dim: int = 128,
      token_budget: int = 2048,
      compress_ratio: int = 4,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      indexer_mask_mode: str = "gather",
      attention_kernel: str = "dense",
      indexer_local_idx_mode: str = "gather",
      block_sparse_kernel: str = "jax",
      pallas_block_q: int = 0,
      fuse_shared_projections: bool = False,
      rngs: nnx.Rngs,
  ):
    self.sharding = sharding or DefaultSharding()
    if num_query_heads % num_kv_heads != 0:
      raise ValueError(f"num_query_heads ({num_query_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if attention_kernel not in ("dense", "flash"):
      raise ValueError(f"Expected attention_kernel in ('dense', 'flash'), got {attention_kernel!r}.")
    if block_sparse_kernel not in ("jax", "pallas"):
      raise ValueError(f"Expected block_sparse_kernel in ('jax', 'pallas'), got {block_sparse_kernel!r}.")
    self.head_dim, self.num_query_heads, self.num_kv_heads = head_dim, num_query_heads, num_kv_heads
    self.attention_kernel = attention_kernel
    self.block_sparse_kernel = block_sparse_kernel
    self.pallas_block_q = int(pallas_block_q)
    self.fuse_shared_projections = bool(fuse_shared_projections)
    self.dtype = dtype

    # Projection features are head-major (`q_proj` packs each head's query and gate together), so a contiguous split
    # of the flattened feature dimension is a split over heads.
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.q_proj = _linear(emb_dim, num_query_heads * head_dim * 2, sharding, "q_proj", ("embed", "heads"), **kw)
    self.k_proj = _linear(emb_dim, num_kv_heads * head_dim, sharding, "k_proj", ("embed", "kv_heads"), **kw)
    self.v_proj = _linear(emb_dim, num_kv_heads * head_dim, sharding, "v_proj", ("embed", "kv_heads"), **kw)
    self.o_proj = _linear(num_query_heads * head_dim, emb_dim, sharding, "o_proj", ("heads", "embed"), **kw)

    self.q_norm = Qwen3_8RMSNorm(head_dim, eps=eps, sharding=sharding, rngs=rngs)
    self.k_norm = Qwen3_8RMSNorm(head_dim, eps=eps, sharding=sharding, rngs=rngs)

    self.rotary_emb = Qwen3_8RotaryEmbedding(head_dim, partial_rotary_factor, rope_theta, mrope_section)
    self.indexer = Qwen3_8QSAIndexer(
        emb_dim,
        index_n_heads,
        index_kv_heads,
        index_head_dim,
        token_budget,
        compress_ratio,
        eps,
        dtype,
        weight_dtype,
        sharding=self.sharding,
        mask_mode=indexer_mask_mode,
        local_idx_mode=indexer_local_idx_mode,
        rngs=rngs,
    )

  def _flash_attention(
      self,
      query_states: jax.Array,
      key_states: jax.Array,
      value_states: jax.Array,
      *,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> jax.Array:
    """Runs causal Tokamax Splash Attention when seq_len <= token_budget."""
    b, s, _, _ = query_states.shape
    block_size = 128
    pad_len = (block_size - s % block_size) % block_size
    padded_s = s + pad_len

    q = jnp.swapaxes(query_states, 1, 2)
    q = (q * (1.0 / jnp.sqrt(float(self.head_dim)))).astype(q.dtype)
    k = jnp.swapaxes(key_states, 1, 2)
    v = jnp.swapaxes(value_states, 1, 2)
    if pad_len > 0:
      pad_cfg = ((0, 0), (0, 0), (0, pad_len), (0, 0))
      q, k, v = jnp.pad(q, pad_cfg), jnp.pad(k, pad_cfg), jnp.pad(v, pad_cfg)

    seg_q: jax.Array | None = None
    seg_kv: jax.Array | None = None
    if segment_ids is not None or attention_mask is not None or pad_len > 0:
      seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
      if attention_mask is not None:
        seg = jnp.where(attention_mask != 0, seg, 0)
      seg_q = jnp.where(seg == 0, -2, seg)
      seg_kv = jnp.where(seg == 0, -1, seg)
      if pad_len > 0:
        seg_q = jnp.pad(seg_q, ((0, 0), (0, pad_len)), constant_values=-2)
        seg_kv = jnp.pad(seg_kv, ((0, 0), (0, pad_len)), constant_values=-1)

    mesh = jax.sharding.get_abstract_mesh()
    sa_config = tokamax_splash_kernel.SplashConfig(
        block_q=block_size,
        block_kv=block_size,
        block_kv_compute=block_size,
        block_q_dkv=block_size,
        block_kv_dkv=block_size,
        block_kv_dkv_compute=block_size,
        block_q_dq=block_size,
        block_kv_dq=block_size,
        fuse_reciprocal=True,
        use_base2_exp=True,
        interpret=(not m3_kernels.is_tpu_mesh(mesh)),
    )
    ctx = resolve_auto_mesh_context(self.sharding, probe=q)
    use_shmap = ctx.active
    shmap_mesh = ctx.shmap_mesh

    # Queries stay on the sequence shard that holds them; keys and values are gathered along the sequence, which a
    # causal query needs anyway. The kernel's block tables are split the same way as the queries.
    length_axes = get_length_mesh_axes(self.sharding) if use_shmap else ()
    q_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
    # `CausalMask(..., shard_count=q_shards)` requires `padded_s % (q_shards * q_shards) == 0`.
    if padded_s % (q_shards * block_size) != 0 or padded_s % (q_shards * q_shards) != 0:
      length_axes, q_shards = (), 1
    causal_mask = tokamax_splash_mask.CausalMask(shape=(padded_s, padded_s), shard_count=q_shards)

    def _run_batch(
        q_b: jax.Array,
        k_b: jax.Array,
        v_b: jax.Array,
        sq_b: jax.Array | None,
        skv_b: jax.Array | None,
        kernel: Any = None,
    ) -> jax.Array:
      if kernel is None:
        kernel = tokamax_splash_kernel.make_splash_mha_single_device(causal_mask, config=sa_config)
      if sq_b is None:
        return jax.vmap(kernel)(q_b, k_b, v_b)
      return jax.vmap(
          lambda q_i, k_i, v_i, sq_i, skv_i: kernel(
              q_i, k_i, v_i, segment_ids=tokamax_splash_kernel.SegmentIds(q=sq_i, kv=skv_i)
          )
      )(q_b, k_b, v_b, sq_b, skv_b)

    if use_shmap:
      batch_axes = get_batch_mesh_axes(self.sharding)
      batch_shards = math.prod(mesh.shape[ax] for ax in batch_axes) if batch_axes else 1
      batch_entry = batch_axes if batch_axes and b % batch_shards == 0 else None
      head_axes = get_heads_mesh_axes(self.sharding)
      head_shards = math.prod(mesh.shape[ax] for ax in head_axes) if head_axes else 1
      head_entry = None
      if head_axes and q.shape[1] % head_shards == 0:
        if k.shape[1] % head_shards == 0:
          head_entry = head_axes
        elif head_shards % k.shape[1] == 0:
          rep = head_shards // k.shape[1]
          k, v = jnp.repeat(k, rep, axis=1), jnp.repeat(v, rep, axis=1)
          head_entry = head_axes
      if length_axes:
        q_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, length_axes, None)
        kv_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, None, None)
        seg_q_spec = jax.sharding.PartitionSpec(batch_entry, length_axes) if seg_q is not None else None
        seg_kv_spec = jax.sharding.PartitionSpec(batch_entry, None) if seg_q is not None else None
        kernel = tokamax_splash_kernel.make_splash_mha(mask=causal_mask, config=sa_config, q_seq_shards=q_shards)
        kernel_spec = kernel.manual_sharding_spec(
            jax.sharding.NamedSharding(shmap_mesh, jax.sharding.PartitionSpec(length_axes))
        )
        out = jax.shard_map(
            _run_batch,
            mesh=shmap_mesh,
            in_specs=(q_spec, kv_spec, kv_spec, seg_q_spec, seg_kv_spec, kernel_spec),
            out_specs=q_spec,
            check_vma=False,
        )(q, k, v, seg_q, seg_kv, kernel)
      else:
        qkv_spec = jax.sharding.PartitionSpec(batch_entry, head_entry, None, None)
        seg_spec = jax.sharding.PartitionSpec(batch_entry, None) if seg_q is not None else None
        out = jax.shard_map(
            _run_batch,
            mesh=shmap_mesh,
            in_specs=(qkv_spec, qkv_spec, qkv_spec, seg_spec, seg_spec),
            out_specs=qkv_spec,
            check_vma=False,
        )(q, k, v, seg_q, seg_kv)
    else:
      out = _run_batch(q, k, v, seg_q, seg_kv)

    out = jnp.swapaxes(out[:, :, :s, :], 1, 2)
    return out.reshape(b, s, self.num_query_heads * self.head_dim)

  def flash_block_sparse_attention(
      self,
      query_states: jax.Array,
      key_states: jax.Array,
      value_states: jax.Array,
      selected_block_indices: jax.Array,
      *,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      doc_start: jax.Array | None = None,
      output_gate: jax.Array | None = None,
      precomputed_bitmap: tuple[jax.Array, jax.Array] | None = None,
      block_q: int | None = None,
      block_kv: int | None = None,
      sharding: Sharding | None = None,
      kv_sharded_on_length: bool = False,
  ) -> jax.Array:
    """Runs tiled online-softmax FlashAttention with a packed 32-bit block bitmap and LSE custom_vjp."""
    return _qsa_bsa.flash_block_sparse_attention(
        query_states,
        key_states,
        value_states,
        selected_block_indices,
        compress_ratio=self.indexer.compress_ratio,
        attention_mask=attention_mask,
        segment_ids=segment_ids,
        doc_start=doc_start,
        output_gate=output_gate,
        precomputed_bitmap=precomputed_bitmap,
        block_q=block_q,
        block_kv=block_kv,
        sharding=sharding or getattr(self, "sharding", None),
        kv_sharded_on_length=kv_sharded_on_length,
        kernel=self.block_sparse_kernel,
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      position_ids: jax.Array | None = None,
      attention_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      return_selected_blocks: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Forward pass computing sparse attention with document boundary support.

    Args:
      hidden_states: Input tensor of shape (batch, seq_len, emb_dim).
      position_ids: Optional (B, S) or (3, B, S) (T/H/W rows for interleaved mRoPE).
      attention_mask: Optional (B, S) mask; 0/False = padding, non-zero/True = active (NOT a PyTorch additive mask).
      segment_ids: Optional (B, S) 1-indexed document IDs (0 = padding); when both are given, padding from
        attention_mask is folded into segment_ids.
      return_selected_blocks: Whether to return selected block indices.

    Returns:
      Attention output tensor, or tuple of (output, selected_block_indices) if return_selected_blocks is True.
    """
    b, s, _ = hidden_states.shape
    if position_ids is None:
      position_ids = jnp.broadcast_to(jnp.arange(s)[None, :], (b, s))

    cos, sin = self.rotary_emb(hidden_states, position_ids)
    shared_doc_start: jax.Array | None = None
    if self.attention_kernel == "flash" and (segment_ids is not None or attention_mask is not None):
      if s > self.indexer.token_budget or return_selected_blocks:
        seg_for_doc = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
        if attention_mask is not None:
          seg_for_doc = jnp.where(attention_mask != 0, seg_for_doc, 0)
        ctx_ds = resolve_auto_mesh_context(self.sharding, require_length_axes=True)
        seg_for_doc = ctx_ds.constrain(seg_for_doc, jax.sharding.PartitionSpec(ctx_ds.batch_spec(b), None))
        shared_doc_start = _compute_qsa_doc_start(seg_for_doc)

    use_pallas_indexer = (
        self.attention_kernel == "flash"
        and self.block_sparse_kernel == "pallas"
        and s > self.indexer.token_budget
        and not return_selected_blocks
    )
    pallas_bq = getattr(self, "pallas_block_q", 0) or None
    precomputed_bitmap = None
    skip_indexer = self.attention_kernel == "flash" and s <= self.indexer.token_budget and not return_selected_blocks
    precomputed_idx_qk: jax.Array | None = None

    if self.fuse_shared_projections:
      dt = self.dtype
      fuse_idx_proj = (not skip_indexer) and (self.attention_kernel == "flash")
      w_parts = [
          self.q_proj.kernel[...].astype(dt),
          self.k_proj.kernel[...].astype(dt),
          self.v_proj.kernel[...].astype(dt),
      ]
      if fuse_idx_proj:
        w_parts.append(jax.lax.stop_gradient(self.indexer.index_qk_proj.kernel[...].astype(dt)))
      w_qkv = jnp.concatenate(w_parts, axis=1)
      qkv_all = jnp.dot(hidden_states.astype(dt), w_qkv)
      q_dim = self.q_proj.out_features
      kv_dim = self.k_proj.out_features
      if fuse_idx_proj:
        precomputed_idx_qk = jax.lax.stop_gradient(qkv_all[..., q_dim + 2 * kv_dim :])

    if skip_indexer:
      selected_token_mask, selected_block_indices = None, jnp.zeros((b, s, self.indexer.block_topk), dtype=jnp.int32)
    else:
      selected_token_mask, idx_out = self.indexer(
          hidden_states,
          (cos, sin),
          attention_mask=attention_mask,
          segment_ids=segment_ids,
          return_token_mask=(self.attention_kernel == "dense"),
          doc_start=shared_doc_start,
          return_pallas_bitmap=use_pallas_indexer,
          pallas_block_q=pallas_bq,
          precomputed_qk=precomputed_idx_qk,
      )
      if isinstance(idx_out, tuple):
        precomputed_bitmap = idx_out
        selected_block_indices = None
      else:
        selected_block_indices = idx_out

    if self.fuse_shared_projections:
      q_and_gate = checkpoint_name(qkv_all[..., :q_dim], "query_proj").reshape(
          b, s, self.num_query_heads, 2 * self.head_dim
      )
      query_states = self.q_norm(q_and_gate[..., : self.head_dim])
      gate = q_and_gate[..., self.head_dim :].reshape(b, s, self.num_query_heads * self.head_dim)
      key_states = self.k_norm(
          checkpoint_name(qkv_all[..., q_dim : q_dim + kv_dim], "key_proj").reshape(
              b, s, self.num_kv_heads, self.head_dim
          )
      )
      value_states = checkpoint_name(qkv_all[..., q_dim + kv_dim : q_dim + 2 * kv_dim], "value_proj").reshape(
          b, s, self.num_kv_heads, self.head_dim
      )
    else:
      q_and_gate = checkpoint_name(self.q_proj(hidden_states), "query_proj").reshape(
          b, s, self.num_query_heads, 2 * self.head_dim
      )
      query_states = self.q_norm(q_and_gate[..., : self.head_dim])
      gate = q_and_gate[..., self.head_dim :].reshape(b, s, self.num_query_heads * self.head_dim)
      key_states = self.k_norm(
          checkpoint_name(self.k_proj(hidden_states), "key_proj").reshape(b, s, self.num_kv_heads, self.head_dim)
      )
      value_states = checkpoint_name(self.v_proj(hidden_states), "value_proj").reshape(
          b, s, self.num_kv_heads, self.head_dim
      )

    res = apply_rotary_pos_emb(query_states, key_states, cos=cos, sin=sin, unsqueeze_dim=2)
    assert isinstance(res, tuple)
    query_states, key_states = res

    gate_fused = False
    if self.attention_kernel == "flash":
      if s <= self.indexer.token_budget:
        attn_output = self._flash_attention(
            query_states, key_states, value_states, attention_mask=attention_mask, segment_ids=segment_ids
        )
      else:
        gate_fused = self.block_sparse_kernel == "pallas"
        attn_output = self.flash_block_sparse_attention(
            query_states,
            key_states,
            value_states,
            selected_block_indices,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            doc_start=shared_doc_start,
            output_gate=gate if gate_fused else None,
            precomputed_bitmap=precomputed_bitmap,
            block_q=pallas_bq if gate_fused else None,
            sharding=self.sharding,
            kv_sharded_on_length=True,
        )
    else:
      assert selected_token_mask is not None
      if (rep := self.num_query_heads // self.num_kv_heads) > 1:
        key_states, value_states = jnp.repeat(key_states, rep, axis=2), jnp.repeat(value_states, rep, axis=2)

      attn_weights = jnp.einsum("bqhd,bkhd->bhqk", query_states, key_states) * (1.0 / jnp.sqrt(float(self.head_dim)))
      min_val = jnp.finfo(jnp.float32).min
      attn_weights = jnp.where(selected_token_mask, attn_weights, min_val)

      probs = jax.nn.softmax(attn_weights.astype(jnp.float32), axis=-1).astype(value_states.dtype)
      attn_output = jnp.einsum("bhqk,bkhd->bqhd", probs, value_states).reshape(b, s, self.num_query_heads * self.head_dim)
    attn_output = checkpoint_name(attn_output, "context")
    if not gate_fused:
      attn_output = (attn_output * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(attn_output.dtype)

    out = checkpoint_name(self.o_proj(attn_output), "out_proj")
    return (out, selected_block_indices) if return_selected_blocks else out


# =================================================================================================
# Sparse MoE block (routed experts, top-k router, gated shared expert)
# =================================================================================================


# pylint: disable=no-name-in-module


class Qwen3_8MLP(nnx.Module):
  """SwiGLU MLP used as shared expert in Qwen3.8-Flash-Next MoE."""

  def __init__(
      self,
      emb_dim: int = 2560,
      intermediate_dim: int = 640,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      *,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.gate_proj = _linear(emb_dim, intermediate_dim, sharding, "gate_proj", ("embed", "mlp"), **kw)
    self.up_proj = _linear(emb_dim, intermediate_dim, sharding, "up_proj", ("embed", "mlp"), **kw)
    self.down_proj = _linear(intermediate_dim, emb_dim, sharding, "down_proj", ("mlp", "embed"), **kw)

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass computing down_proj(silu(gate_proj(x)) * up_proj(x))."""
    gate = jax.nn.silu(checkpoint_name(self.gate_proj(x), "mlpwi_0"))
    up = checkpoint_name(self.up_proj(x), "mlpwi_1")
    return checkpoint_name(self.down_proj(gate * up), "mlpwo")


class Qwen3_8Experts(nnx.Module):
  """Collection of routed expert weights stored as 4D/3D tensors.

  Weight Layout Contract (for CL 9 checkpoint conversion):
    - gate_up_proj: (num_experts, emb_dim, 2, moe_mlp_dim) -> (E, H, 2, I), 0=gate, 1=up.
      HuggingFace stores gate_up_proj as (E, 2I, H); transpose last two axes and reshape to (E, H, 2, I).
      With gate_up_3d=True the parameter is (E, H, 2I) instead, the same element order as the 4D reshape.
    - down_proj: (num_experts, moe_mlp_dim, emb_dim) -> (E, I, H).
      HuggingFace stores down_proj as (E, H, I); transpose last two axes.
  """

  def __init__(
      self,
      num_experts: int = 512,
      emb_dim: int = 2560,
      moe_mlp_dim: int = 640,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      executor: m3_moe.MoEExecutor | None = None,
      gate_up_3d: bool = False,
      fsdp_on_experts: bool = False,
      gather_weights_in_shard_map: bool = False,
      rngs: nnx.Rngs,
  ):
    self.num_experts = num_experts
    self.emb_dim = emb_dim
    self.moe_mlp_dim = moe_mlp_dim
    self.gate_up_3d = gate_up_3d
    self.dtype = dtype
    sharding_obj = sharding or DefaultSharding()
    self.sharding = sharding_obj

    amb_mesh = jax.sharding.get_abstract_mesh()
    use_meta = not amb_mesh.empty
    eff_fsdp_on_experts = fsdp_on_experts
    if eff_fsdp_on_experts and use_meta:
      wi_spec_check = sharding_obj("wi_0", ("experts", "expert_embed", "expert_mlp"), m3_moe.TensorType.WEIGHT)
      ep_axes = m3_kernels.resolve_mesh_axes(amb_mesh, wi_spec_check[0])
      ep_shards = m3_kernels.mesh_axis_size(amb_mesh, ep_axes)
      emb_axes = m3_kernels.resolve_mesh_axes(amb_mesh, sharding_obj("gate_up_proj", ("embed", None, None))[0])
      emb_shards = m3_kernels.mesh_axis_size(amb_mesh, emb_axes)
      if ep_shards > 1 or (emb_shards > 1 and num_experts % emb_shards != 0):
        eff_fsdp_on_experts = False

    if executor is not None:
      self.executor = executor
    elif sharding is not None or use_meta:
      tok_spec = sharding_obj("moe_tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION)
      wi_spec = sharding_obj("wi_0", ("experts", "expert_embed", "expert_mlp"), m3_moe.TensorType.WEIGHT)
      weight_fsdp = None
      if gather_weights_in_shard_map:
        if eff_fsdp_on_experts:
          weight_fsdp = sharding_obj("gate_up_proj", ("embed", None, None), m3_moe.TensorType.WEIGHT)[0]
        else:
          weight_fsdp = wi_spec[1]
      self.executor = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch=tok_spec[0],
          length=tok_spec[1],
          experts=wi_spec[0],
          mlp=wi_spec[2],
          weight_fsdp=weight_fsdp,
          weight_fsdp_on_experts=eff_fsdp_on_experts,
      )
    else:
      self.executor = m3_moe.RAGGED_DOT

    # gate_up_3d stores gate_up_proj as (E, H, 2I) ([gate | up] along the last axis), the layout the grouped
    # matmul consumes; the 4D (E, H, 2, I) default is relaid out on every use. 3D cannot be tensor-parallel.
    gu_shape = (num_experts, emb_dim, 2 * moe_mlp_dim) if gate_up_3d else (num_experts, emb_dim, 2, moe_mlp_dim)
    dn_shape = (num_experts, moe_mlp_dim, emb_dim)
    gu_axes = ("experts", "expert_embed", None) if gate_up_3d else ("experts", "expert_embed", None, "expert_mlp")
    dn_axes = ("experts", "expert_mlp", "expert_embed")
    if eff_fsdp_on_experts:
      # Shard the expert axis ('embed' -> fsdp x fsdp_transpose x context x expert) instead of the hidden axis.
      # A hidden-axis shard (2560 / 128 = 20 rows) is not tile aligned, so XLA lays that shard out with the hidden
      # axis major and every all-gather result needs a full relayout copy before the grouped matmul.
      gu_axes = ("embed", None, None) if gate_up_3d else ("embed", None, None, "expert_mlp")
      dn_axes = ("embed", "expert_mlp", None)
    gu_meta = param_metadata(sharding_obj, "gate_up_proj", gu_axes) if use_meta else {}
    dn_meta = param_metadata(sharding_obj, "down_proj", dn_axes) if use_meta else {}
    gu_init = (
        nnx.initializers.lecun_normal(in_axis=1, out_axis=2, batch_axis=(0,))
        if gate_up_3d
        else nnx.initializers.lecun_normal(in_axis=1, out_axis=3, batch_axis=(0, 2))
    )
    self.gate_up_proj = nnx.Param(gu_init(rngs.params(), gu_shape, weight_dtype), **gu_meta)
    self.down_proj = nnx.Param(
        nnx.initializers.lecun_normal(in_axis=1, out_axis=2, batch_axis=(0,))(rngs.params(), dn_shape, weight_dtype),
        **dn_meta,
    )

  def __call__(
      self,
      hidden_states: jax.Array,
      top_k_index: jax.Array,
      top_k_weights: jax.Array,
  ) -> jax.Array:
    """Dispatches tokens through shared `MoEExecutor` (`ragged_all_to_all` EP + grouped matmul)."""
    orig_dtype = hidden_states.dtype
    orig_shape = hidden_states.shape
    if hidden_states.ndim == 2:
      x_3d = hidden_states[:, None, :].astype(self.dtype)
      w_3d = top_k_weights[:, None, :].astype(self.dtype)
      idx_3d = top_k_index[:, None, :]
    elif hidden_states.ndim == 3:
      x_3d = hidden_states.astype(self.dtype)
      w_3d = top_k_weights.astype(self.dtype)
      idx_3d = top_k_index
    else:
      raise ValueError(f"Expected 2D or 3D hidden_states; got {hidden_states.shape}.")

    w_gate_up = jnp.asarray(self.gate_up_proj[...], dtype=self.dtype)
    w_down = jnp.asarray(self.down_proj[...], dtype=self.dtype)

    def _run_with_mesh(active_mesh: Any) -> jax.Array:
      exec_cfg = self.executor
      x_in, w_in, idx_in = x_3d, w_3d, idx_3d
      reshaped_to_tokens = False
      if exec_cfg.kind in m3_moe.SHARDED_EXECUTOR_KINDS:
        batch_ax = m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.batch)
        batch_shards = m3_kernels.mesh_axis_size(active_mesh, batch_ax)
        ep_size = m3_kernels.mesh_axis_size(active_mesh, m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.experts))
        length_ax = m3_kernels.resolve_mesh_axes(active_mesh, exec_cfg.length)
        if x_in.shape[1] % m3_kernels.mesh_axis_size(active_mesh, length_ax) != 0:
          exec_cfg = dataclasses.replace(exec_cfg, length=None)
        if x_in.shape[0] % batch_shards != 0:
          total_tokens = x_in.shape[0] * x_in.shape[1]
          if total_tokens % batch_shards == 0:
            x_in = x_in.reshape(total_tokens, 1, x_in.shape[2])
            w_in = w_in.reshape(total_tokens, 1, w_in.shape[2])
            idx_in = idx_in.reshape(total_tokens, 1, idx_in.shape[2])
            exec_cfg = dataclasses.replace(exec_cfg, length=None)
            reshaped_to_tokens = True
          elif ep_size == 1:
            exec_cfg = dataclasses.replace(exec_cfg, batch=None)
      y = exec_cfg.fused(x_in, w_in, idx_in, w_gate_up, w_down)
      if reshaped_to_tokens:
        y = y.reshape(x_3d.shape)
      return y

    amb_mesh = jax.sharding.get_abstract_mesh()
    if amb_mesh.empty:
      fallback_exec = (
          dataclasses.replace(self.executor, kind="ragged_dot")
          if self.executor.kind in m3_moe.SHARDED_EXECUTOR_KINDS
          else self.executor
      )
      out_3d = fallback_exec.fused(x_3d, w_3d, idx_3d, w_gate_up, w_down)
    else:
      out_3d = _run_with_mesh(amb_mesh)

    return out_3d.reshape(orig_shape).astype(orig_dtype)

  def reference_forward(
      self,
      hidden_states: jax.Array,
      top_k_index: jax.Array,
      top_k_weights: jax.Array,
  ) -> jax.Array:
    """Per-token weight gather reference forward used in parity tests."""
    orig_shape = hidden_states.shape
    if hidden_states.ndim == 3:
      hidden_states = hidden_states.reshape(-1, orig_shape[-1])
      top_k_index = top_k_index.reshape(-1, top_k_index.shape[-1])
      top_k_weights = top_k_weights.reshape(-1, top_k_weights.shape[-1])

    w_gate_up = jnp.asarray(self.gate_up_proj[...], dtype=self.dtype)[top_k_index]
    gate = jnp.einsum("td,tkdm->tkm", hidden_states.astype(self.dtype), w_gate_up[:, :, :, 0, :])
    up = jnp.einsum("td,tkdm->tkm", hidden_states.astype(self.dtype), w_gate_up[:, :, :, 1, :])
    act = jax.nn.silu(gate) * up
    w_down = jnp.asarray(self.down_proj[...], dtype=self.dtype)[top_k_index]
    expert_out = jnp.einsum("tkm,tkmd->tkd", act, w_down)
    out = jnp.einsum("tkd,tk->td", expert_out, top_k_weights.astype(expert_out.dtype))
    out = out.astype(hidden_states.dtype)

    if len(orig_shape) == 3:
      out = out.reshape(orig_shape)
    return out


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _topk_with_matmul_vjp(probs: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
  """`jax.lax.top_k` whose VJP uses dense one-hot reduction instead of `scatter-add`."""
  vals, idx = jax.lax.top_k(probs, k)
  return vals, idx


def _topk_with_matmul_vjp_fwd(probs: jax.Array, k: int) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, int]]:
  vals, idx = jax.lax.top_k(probs, k)
  return (vals, idx), (idx, probs.shape[-1])


def _topk_with_matmul_vjp_bwd(
    k: int, res: tuple[jax.Array, int], ct: tuple[jax.Array, Any]
) -> tuple[jax.Array]:
  del k
  idx, num_experts = res
  d_vals, _ = ct
  one_hot = jax.nn.one_hot(idx, num_experts, dtype=d_vals.dtype)
  d_probs = jnp.sum(one_hot * d_vals[..., None], axis=-2)
  return (d_probs,)


_topk_with_matmul_vjp.defvjp(_topk_with_matmul_vjp_fwd, _topk_with_matmul_vjp_bwd)


class Qwen3_8TopKRouter(nnx.Module):
  """Top-k router computing routing weights, expert indices, and full probabilities."""

  def __init__(
      self,
      emb_dim: int = 2560,
      num_experts: int = 512,
      num_experts_per_tok: int = 10,
      norm_topk_prob: bool = True,
      routed_scaling_factor: float = 1.0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      *,
      topk_matmul_vjp: bool = False,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.norm_topk_prob = norm_topk_prob
    self.routed_scaling_factor = routed_scaling_factor
    self.dtype = dtype
    self.topk_matmul_vjp = bool(topk_matmul_vjp)
    self.sharding = sharding or DefaultSharding()
    # The expert dimension stays replicated: `embed` and `experts` both land on the `expert` mesh axis.
    self.linear = _linear(
        emb_dim, num_experts, sharding, "router", ("embed", None), dtype=dtype, param_dtype=weight_dtype, rngs=rngs
    )

  def from_logits(self, router_logits: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes top-k routing weights, indices, and probs from precomputed `router_logits`."""
    router_probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)

    def _run_topk(rp: jax.Array) -> tuple[jax.Array, jax.Array]:
      if self.topk_matmul_vjp:
        return _topk_with_matmul_vjp(rp, self.num_experts_per_tok)
      vals, idx = jax.lax.top_k(rp, self.num_experts_per_tok)
      return vals, idx

    ctx_rk = resolve_auto_mesh_context(self.sharding, probe=router_probs)
    b_sp = ctx_rk.batch_spec(router_probs.shape[0]) if (ctx_rk.active and router_probs.ndim >= 2) else None
    if b_sp is not None:
      rk_sp = jax.sharding.PartitionSpec(b_sp, *([None] * (router_probs.ndim - 1)))
      router_top_value, router_indices = jax.shard_map(
          _run_topk, mesh=ctx_rk.shmap_mesh, in_specs=rk_sp, out_specs=(rk_sp, rk_sp), check_vma=False
      )(router_probs)
    else:
      router_top_value, router_indices = _run_topk(router_probs)
    if self.norm_topk_prob:
      router_top_value = router_top_value / jnp.sum(router_top_value, axis=-1, keepdims=True)
    routing_weights = (router_top_value * self.routed_scaling_factor).astype(router_logits.dtype)
    return routing_weights, router_indices, router_probs

  def __call__(self, hidden_states: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes routing weights, selected experts, and full float32 router probabilities."""
    return self.from_logits(self.linear(hidden_states))


class Qwen3_8SparseMoeBlock(nnx.Module):
  """Sparse MoE block with routed experts and gated shared expert."""

  def __init__(
      self,
      emb_dim: int = 2560,
      moe_mlp_dim: int = 640,
      num_experts: int = 512,
      num_experts_per_tok: int = 10,
      norm_topk_prob: bool = True,
      routed_scaling_factor: float = 1.0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      *,
      shared_expert_intermediate_size: int,
      executor: m3_moe.MoEExecutor | None = None,
      gate_up_3d: bool = False,
      fsdp_on_experts: bool = False,
      topk_matmul_vjp: bool = False,
      fuse_shared_projections: bool = False,
      rngs: nnx.Rngs,
  ):
    if shared_expert_intermediate_size <= 0:
      raise ValueError(f"shared_expert_intermediate_size must be > 0, got {shared_expert_intermediate_size}.")
    self.emb_dim = emb_dim
    self.moe_mlp_dim = moe_mlp_dim
    self.shared_expert_intermediate_size = shared_expert_intermediate_size
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.norm_topk_prob = norm_topk_prob
    self.routed_scaling_factor = routed_scaling_factor
    self.dtype = dtype
    self.fuse_shared_projections = bool(fuse_shared_projections)

    self.gate = Qwen3_8TopKRouter(
        emb_dim=emb_dim,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        dtype=dtype,
        weight_dtype=weight_dtype,
        topk_matmul_vjp=topk_matmul_vjp,
        sharding=sharding,
        rngs=rngs,
    )
    self.experts = Qwen3_8Experts(
        num_experts=num_experts,
        emb_dim=emb_dim,
        moe_mlp_dim=moe_mlp_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
        sharding=sharding,
        executor=executor,
        gate_up_3d=gate_up_3d,
        fsdp_on_experts=fsdp_on_experts,
        rngs=rngs,
    )
    self.shared_expert = Qwen3_8MLP(
        emb_dim=emb_dim,
        intermediate_dim=shared_expert_intermediate_size,
        dtype=dtype,
        weight_dtype=weight_dtype,
        sharding=sharding,
        rngs=rngs,
    )
    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.shared_expert_gate = _linear(emb_dim, 1, sharding, "shared_expert_gate", ("embed", None), **kw)

  def __call__(
      self,
      hidden_states: jax.Array,
      return_router_topk: bool = False,
  ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Forward pass through routed experts and gated shared expert."""
    orig_shape = hidden_states.shape
    states_3d = hidden_states[:, None, :] if hidden_states.ndim == 2 else hidden_states

    # Overlap shared_expert compute with routed expert weight All-Gather on SparseCore.
    if self.fuse_shared_projections:
      # Matrix enlargement: fuse shared_expert(gate+up) [H, 2*I_sh] + shared_expert_gate [H, 1] + router [H, E]
      # into ONE MXU-saturated GEMM reading states_3d once instead of 4x (eliminates N=1 tiny matmul).
      dt = self.dtype
      w_cat = jnp.concatenate(
          [
              self.shared_expert.gate_proj.kernel[...].astype(dt),
              self.shared_expert.up_proj.kernel[...].astype(dt),
              self.shared_expert_gate.kernel[...].astype(dt),
              self.gate.linear.kernel[...].astype(dt),
          ],
          axis=1,
      )
      proj_all = checkpoint_name(jnp.dot(states_3d.astype(dt), w_cat), "mlpwi_0")
      i_sh = self.shared_expert_intermediate_size
      sh_gate = jax.nn.silu(proj_all[..., :i_sh])
      sh_up = proj_all[..., i_sh : 2 * i_sh]
      shared_out = checkpoint_name(self.shared_expert.down_proj(sh_gate * sh_up), "mlpwo")
      sg_logit = proj_all[..., 2 * i_sh : 2 * i_sh + 1]
      shared_gate = jax.nn.sigmoid(sg_logit.astype(jnp.float32)).astype(shared_out.dtype)
      r_logits = proj_all[..., 2 * i_sh + 1 :]
      routing_weights, router_indices, router_probs = self.gate.from_logits(r_logits)
      routed_out = self.experts(states_3d, router_indices, routing_weights)
    else:
      shared_out = self.shared_expert(states_3d)
      shared_gate = jax.nn.sigmoid(self.shared_expert_gate(states_3d).astype(jnp.float32)).astype(shared_out.dtype)
      routing_weights, router_indices, router_probs = self.gate(states_3d)
      routed_out = self.experts(states_3d, router_indices, routing_weights)

    combined = (routed_out + shared_gate * shared_out).reshape(orig_shape)
    if return_router_topk:
      lead = orig_shape[:-1]
      return (
          combined,
          routing_weights.reshape(*lead, self.num_experts_per_tok),
          router_indices.reshape(*lead, self.num_experts_per_tok),
          router_probs.reshape(*lead, self.num_experts),
      )
    return combined


# =================================================================================================
# SplitMix64 n-gram hashing and per-layer embedding (PLE)
# =================================================================================================


# pylint: disable=no-name-in-module,too-many-positional-arguments

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
  """Exact 64-bit integer SplitMix64 mixing."""
  value = (value + _SPLITMIX_GAMMA) & _MASK64
  value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
  value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
  return (value ^ (value >> 31)) & _MASK64


splitmix64 = _splitmix64


def _is_prime(value: int) -> bool:
  """Returns True if value is prime."""
  if value < 2 or value % 2 == 0:
    return value == 2
  return all(value % d != 0 for d in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
  """Finds the count-th prime strictly greater than start."""
  prime = start
  for _ in range(count):
    prime += 1
    while not _is_prime(prime):
      prime += 1
  return prime


def compute_ple_buffers(
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 20_000_000,
    make_ngram_vocab_size_divisible_by: int = 128,
    vocab_size: int = 248320,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> tuple[list[int], list[int], list[int], int]:
  """Computes non-trainable PLE buffer arrays (multipliers, moduli, offsets, padded_vocab_size)."""
  half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
  base_seed = seed + _PRIME_1 * ple_layer_index
  multipliers = [
      2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(ngram_size)
  ]
  ngram_heads = (ngram_size - 1) * heads_per_ngram
  moduli, table_offsets, tot = [], [], 0
  for h in range(ngram_heads):
    sz = _find_nth_prime_after(ngram_vocab_size_base - 1, ple_layer_index * ngram_heads + h + 1)
    moduli.append(sz)
    table_offsets.append(tot)
    tot += sz
  padded_vocab_size = math.ceil(tot / make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by
  return multipliers, moduli, table_offsets, padded_vocab_size


def _shift_right_ignore_eos(token_history: jax.Array, shift: int, eos_token_id: int) -> jax.Array:
  """Shifts tokens right by shift positions, resetting context on EOS."""
  if shift == 0:
    return token_history
  b, s = token_history.shape
  pos = jnp.arange(s, dtype=jnp.int32)
  eos_pos = jnp.where(token_history == eos_token_id, pos[None, :], -1)
  prev_eos = jnp.concatenate([jnp.full((b, 1), -1, dtype=jnp.int32), jax.lax.cummax(eos_pos, axis=1)[:, :-1]], axis=1)
  src = pos - shift
  shifted = jnp.take_along_axis(token_history, jnp.maximum(src, 0)[None, :], axis=1)
  valid = (pos[None, :] - (prev_eos + 1) >= shift) & (src[None, :] >= 0)
  return jnp.where(valid, shifted, jnp.full_like(shifted, eos_token_id))


def _mul_u64_bytes(tokens: jax.Array, mult_bytes: jax.Array) -> jax.Array:
  """Multiplies tokens by 8-byte multiplier in uint32 with carry propagation."""
  t, carry, out = tokens.astype(jnp.uint32), jnp.zeros_like(tokens, dtype=jnp.uint32), []
  for b in range(8):
    prod = t * mult_bytes[b] + carry
    out.append(prod & jnp.uint32(0xFF))
    carry = prod >> jnp.uint32(8)
  return jnp.stack(out, axis=-1)


def _frozen_embed_lookup(embed: nnx.Embed, ids: jax.Array, table: jax.Array | None = None) -> jax.Array:
  """Read-only `nnx.Embed` lookup with the table param detached.

  `stop_gradient` applies both at the entry and inside `_lookup` so `shard_map`,
  `jax.checkpoint` and `jax.lax.scan` never receive a table-shaped cotangent.
  `table` optionally overrides the parameter value (e.g. a layout-constrained view of it).
  """

  def _freeze(var: Any) -> Any:
    if isinstance(var, nnx.Variable):
      return var.replace(jax.lax.stop_gradient(var.get_value()))
    return jax.lax.stop_gradient(var)

  graphdef, params, rest = nnx.split(embed, nnx.Param, ...)
  if table is not None:
    params = jax.tree.map(
        lambda var: var.replace(table) if isinstance(var, nnx.Variable) else var,
        params,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
  frozen_params = jax.tree.map(_freeze, params, is_leaf=lambda x: isinstance(x, nnx.Variable))

  def _lookup(local_params: Any) -> jax.Array:
    local_params = jax.tree.map(_freeze, local_params, is_leaf=lambda x: isinstance(x, nnx.Variable))
    return nnx.merge(graphdef, local_params, rest)(ids)

  return _lookup(frozen_params)


def _routed_rows_local(table: jax.Array, ids: jax.Array, axes: tuple[str, ...], num_shards: int, capacity: int) -> jax.Array:
  """Per-shard body of `routed_frozen_lookup`: exact lookup of `ids` (any shape) in a row-sharded table.

  Each id is sent to the shard owning its row with one `all_to_all`, the owner gathers the row from its local
  block, and a second `all_to_all` sends the rows back. Every shard sends at most `capacity` ids to each owner
  per round; rounds repeat until the fullest (shard, owner) bucket of the whole mesh is drained, so no id is ever
  dropped (with hashed ids one round is the normal case).
  """
  rows_per_shard, feat = table.shape
  flat = ids.reshape(-1).astype(jnp.int32)
  n = flat.shape[0]
  owner = flat // rows_per_shard
  local_row = flat - owner * rows_per_shard
  order = jnp.argsort(owner, stable=True)
  s_owner, s_row = owner[order], local_row[order]
  counts = jnp.zeros((num_shards,), jnp.int32).at[owner].add(1)
  starts = jnp.cumsum(counts) - counts
  pos = jnp.arange(n, dtype=jnp.int32) - starts[s_owner]
  rounds = (jax.lax.pmax(jnp.max(counts), axes) + capacity - 1) // capacity

  def _round(r, out_sorted):
    in_round = (pos >= r * capacity) & (pos < (r + 1) * capacity)
    slot = jnp.where(in_round, pos - r * capacity, capacity)  # out-of-round ids land in a dropped extra column
    req = jnp.zeros((num_shards, capacity + 1), jnp.int32).at[s_owner, slot].set(s_row)[:, :capacity]
    got = jax.lax.all_to_all(req, axes, 0, 0, tiled=False)  # [requester, capacity] rows asked of this shard
    rows = jnp.take(table, got.reshape(-1), axis=0).reshape(num_shards, capacity, feat)
    back = jax.lax.all_to_all(rows, axes, 0, 0, tiled=False)  # [owner, capacity, feat] answers to this shard
    mine = back[s_owner, jnp.minimum(slot, capacity - 1)]
    return jnp.where(in_round[:, None], mine, out_sorted)

  out_sorted = jax.lax.fori_loop(0, rounds, _round, jnp.zeros((n, feat), table.dtype))
  out = jnp.zeros_like(out_sorted).at[order].set(out_sorted)
  return out.reshape(*ids.shape, feat)


def routed_frozen_lookup(table: jax.Array, ids: jax.Array, batch_axes: tuple[str, ...], mesh: Any) -> jax.Array | None:
  """Looks up batch-sharded `ids` (b, ...) in a `table` sharded by rows over the same mesh axes.

  Returns `None` when the layout does not allow it (caller falls back to a plain gather). Forward only: the
  table is frozen, so no gradient flows to it.
  """
  num_shards = math.prod(int(mesh.shape[a]) for a in batch_axes)
  if num_shards <= 1 or table.shape[0] % num_shards or ids.shape[0] % num_shards:
    return None
  per_shard_ids = math.prod(ids.shape) // num_shards
  capacity = max(8, -(-2 * per_shard_ids // num_shards // 8) * 8)  # 2x the mean bucket, multiple of 8
  spec_ids = jax.sharding.PartitionSpec(batch_axes, *([None] * (ids.ndim - 1)))
  spec_out = jax.sharding.PartitionSpec(batch_axes, *([None] * ids.ndim))
  return jax.shard_map(
      functools.partial(_routed_rows_local, axes=batch_axes, num_shards=num_shards, capacity=capacity),
      mesh=mesh,
      in_specs=(jax.sharding.PartitionSpec(batch_axes, None), spec_ids),
      out_specs=spec_out,
      check_vma=False,
  )(jax.lax.stop_gradient(table), ids)


class Qwen3_8NGramEmbedding(nnx.Module):
  """Hashed n-gram embedding table with SplitMix64 multipliers."""

  def __init__(
      self,
      eos_token_id: int,
      vocab_size: int = 248320,
      ple_embed_dim: int = 2560,
      ngram_size: int = 3,
      heads_per_ngram: int = 8,
      ngram_vocab_size_base: int = 20_000_000,
      make_ngram_vocab_size_divisible_by: int = 128,
      seed: int = 1234,
      ple_layer_index: int = 0,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      routed_lookup: bool = False,
      table_gather_layout: bool = False,
      *,
      rngs: nnx.Rngs,
  ):
    super().__init__()
    # Kept in the signature for callers, but the table below is frozen, so the master-weight
    # precision does not apply to it.
    del weight_dtype
    self.sharding = sharding or DefaultSharding()
    self.routed_lookup = routed_lookup
    self.table_gather_layout = table_gather_layout
    self.ple_embed_dim = ple_embed_dim
    self.ngram_size = ngram_size
    self.heads_per_ngram = heads_per_ngram
    self.ngram_heads = (ngram_size - 1) * heads_per_ngram
    self.eos_token_id = eos_token_id

    if ple_embed_dim % self.ngram_heads != 0:
      raise ValueError(f"ple_embed_dim ({ple_embed_dim}) not divisible by ngram_heads ({self.ngram_heads}).")
    head_dim_per_ngram = ple_embed_dim // self.ngram_heads

    (
        self.layer_multipliers,
        self.head_vocab_sizes,
        self.head_offsets,
        self.padded_vocab_size,
    ) = compute_ple_buffers(
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        vocab_size,
        ple_layer_index,
        seed,
    )

    if (
        max(self.head_vocab_sizes) > (1 << 28)
        or self.padded_vocab_size >= (1 << 31)
        or vocab_size > (1 << 24)
        or eos_token_id >= (1 << 24)
    ):
      raise ValueError(
          "PLE hashing uint32 bounds exceeded: head vocab must be <= 2**28, padded vocab < 2**31, "
          f"vocab_size/eos_token_id < 2**24; got max head {max(self.head_vocab_sizes)}, "
          f"padded {self.padded_vocab_size}, vocab_size {vocab_size}, eos_token_id {eos_token_id}."
      )

    self._mult_bytes_tuple = tuple(tuple((m >> (8 * b)) & 0xFF for b in range(8)) for m in self.layer_multipliers)

    # Frozen PLE table: `nnx.Embed` names its weight `embedding`. `UntrainableParam` keeps the
    # checkpoint collection "params" and stops gradients on read, while `optimizers.untrainable_paths`
    # can find it so `freeze_params` keeps AdamW m/v and weight decay off this table.
    # It is never updated, so it needs no fp32 master copy and is created directly at compute
    # precision: that halves the resident 51.2B-parameter table without ever allocating the fp32 one.
    # Lookups are unchanged: `jnp.take` is pure indexing and `astype` rounds element-wise, so
    # `round(take(t, ids)) == take(round(t), ids)` -- the old fp32 table promoted to `dtype` before
    # the gather yields the same rows the bf16 table yields now.
    # At full size the table is the largest single weight in the model, and its feature dimension is too small to
    # divide over a large mesh, so it is the rows that are sharded.
    self.ngram_embedding = nnx.Embed(
        self.padded_vocab_size,
        head_dim_per_ngram,
        dtype=dtype,
        param_dtype=dtype,
        embedding_metadata=param_metadata(sharding or DefaultSharding(), "ngram_embedding", ("ngram_vocab", None)),
        rngs=rngs,
    )
    self.ngram_embedding.embedding = UntrainableParam(self.ngram_embedding.embedding.get_value())

  @property
  def head_vocab_sizes_arr(self) -> jax.Array:
    """Returns head vocabulary sizes as a uint32 JAX array."""
    return jnp.array(self.head_vocab_sizes, dtype=jnp.uint32)

  @property
  def head_offsets_arr(self) -> jax.Array:
    """Returns head vocabulary offsets as a uint32 JAX array."""
    return jnp.array(self.head_offsets, dtype=jnp.uint32)

  @property
  def mult_bytes(self) -> jax.Array:
    """Returns SplitMix64 multiplier bytes as a uint32 JAX array."""
    return jnp.array(self._mult_bytes_tuple, dtype=jnp.uint32)

  def compute_ngram_ids(self, input_ids: jax.Array) -> jax.Array:
    """Computes exact 64-bit n-gram hash IDs for each token position."""
    b = input_ids.shape[0]
    mult_bytes = self.mult_bytes
    head_vocab_sizes_arr = self.head_vocab_sizes_arr
    head_offsets_arr = self.head_offsets_arr
    context = jnp.full((b, self.ngram_size - 1), self.eos_token_id, dtype=input_ids.dtype)
    history = jnp.concatenate([context, input_ids], axis=-1)
    shifted_tokens = [_shift_right_ignore_eos(history, sh, self.eos_token_id) for sh in range(self.ngram_size)]
    shifted_bytes = [_mul_u64_bytes(shifted_tokens[p], mult_bytes[p]) for p in range(self.ngram_size)]

    blocks = []
    mixed = shifted_bytes[0]
    for ngram in range(2, self.ngram_size + 1):
      s_idx = (ngram - 2) * self.heads_per_ngram
      e_idx = s_idx + self.heads_per_ngram
      mixed = jnp.bitwise_xor(mixed, shifted_bytes[ngram - 1])  # Running XOR over the first `ngram` shifts.

      v = head_vocab_sizes_arr[s_idx:e_idx][None, None, :]
      rem = jnp.zeros((b, history.shape[1], v.shape[-1]), dtype=jnp.uint32)
      for b_idx in range(7, -1, -1):
        byte = mixed[:, :, b_idx : b_idx + 1]
        rem = (rem * jnp.uint32(16) + ((byte >> jnp.uint32(4)) & jnp.uint32(0xF))) % v
        rem = (rem * jnp.uint32(16) + (byte & jnp.uint32(0xF))) % v

      blocks.append((rem + head_offsets_arr[s_idx:e_idx][None, None, :]).astype(jnp.int32))

    return jnp.concatenate(blocks, axis=-1)[:, self.ngram_size - 1 :, :]

  def __call__(self, input_ids: jax.Array) -> jax.Array:
    ngram_ids = self.compute_ngram_ids(input_ids)
    table = self.ngram_embedding.embedding.get_value() if self.table_gather_layout else None
    if table is not None:
      table = pin_ple_table_gather_layout(table)
    # Our PLE table is always frozen, so the routed lookup is always forward only.
    if self.routed_lookup:
      ctx = _qsa_bsa.resolve_auto_mesh_context(self.sharding, probe=input_ids)
      batch_axes = ctx.batch_spec(input_ids.shape[0])
      if batch_axes:
        lookup_table = table if table is not None else self.ngram_embedding.embedding.get_value()
        embeds = routed_frozen_lookup(lookup_table, ngram_ids, tuple(batch_axes), ctx.shmap_mesh)
        if embeds is not None:
          embeds = shard_batch(embeds.astype(self.ngram_embedding.dtype or lookup_table.dtype), self.sharding)
          return embeds.reshape(input_ids.shape[0], -1, self.ple_embed_dim)
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.empty and mesh.size > 1:
      ngram_ids = self.sharding.constrain(ngram_ids, "ngram_ids", (None,) * ngram_ids.ndim)
    # Frozen PLE table: read-only lookup, no gradient back to the table.
    frozen = _frozen_embed_lookup(self.ngram_embedding, ngram_ids, table=table)
    embeds = shard_batch(frozen, self.sharding, "ngram_embeds")
    return embeds.reshape(input_ids.shape[0], -1, self.ple_embed_dim)


class Qwen3_8PLELayer(nnx.Module):
  """PLE layer injecting hashed n-gram features into hyper-connection streams."""

  def __init__(
      self,
      eos_token_id: int,
      emb_dim: int = 2560,
      hc_count: int = 4,
      vocab_size: int = 248320,
      ple_embed_dim: int = 2560,
      ngram_size: int = 3,
      heads_per_ngram: int = 8,
      ngram_vocab_size_base: int = 20_000_000,
      make_ngram_vocab_size_divisible_by: int = 128,
      ple_conv_kernel_size: int = 4,
      seed: int = 1234,
      ple_layer_index: int = 0,
      eps: float = 1e-6,
      dtype: Any = jnp.bfloat16,
      weight_dtype: Any = jnp.bfloat16,
      sharding: Sharding | None = None,
      routed_lookup: bool = False,
      table_gather_layout: bool = False,
      *,
      rngs: nnx.Rngs,
  ):
    super().__init__()
    self.emb_dim, self.hc_count = emb_dim, hc_count
    self.hc_hidden_size = emb_dim * hc_count
    self.short_conv_state_len = (ple_conv_kernel_size - 1) * ngram_size
    self.ple_conv_kernel_size, self.ngram_size = ple_conv_kernel_size, ngram_size
    self.gate_scale = 1.0 / math.sqrt(emb_dim)

    self.ple_embedding = Qwen3_8NGramEmbedding(
        eos_token_id,
        vocab_size,
        ple_embed_dim,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        seed,
        ple_layer_index,
        dtype,
        weight_dtype,
        sharding=sharding,
        routed_lookup=routed_lookup,
        table_gather_layout=table_gather_layout,
        rngs=rngs,
    )

    kw = {"dtype": dtype, "param_dtype": weight_dtype, "rngs": rngs}
    self.key_proj = _linear(ple_embed_dim, self.hc_hidden_size, sharding, "key_proj", ("embed", None), **kw)
    self.value_proj = _linear(ple_embed_dim, emb_dim, sharding, "value_proj", ("embed", None), **kw)

    norm_kw = {"group_size": emb_dim, "eps": eps, "sharding": sharding, "rngs": rngs}
    self.norm_key = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)
    self.norm_query = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)
    self.norm_conv = Qwen3_8RMSNorm(self.hc_hidden_size, **norm_kw)

    self.conv1d = _depthwise_conv1d(
        self.hc_hidden_size,
        ple_conv_kernel_size,
        sharding,
        "conv1d",
        kernel_dilation=(ngram_size,),
        padding="VALID",
        kernel_init=nnx.initializers.zeros_init(),
        **kw,
    )

  def _short_conv(self, hidden_states: jax.Array, segment_ids: jax.Array | None = None) -> jax.Array:
    """Applies the causal depthwise short convolution followed by SiLU.

    With `segment_ids`, taps never cross a document boundary (`gdn_boundary`); otherwise the input is
    left-padded by `short_conv_state_len` so the output keeps the input length.
    """
    if segment_ids is not None:
      conv_out = gdn_boundary.segmented_causal_dilated_depthwise_conv1d(
          hidden_states,
          self.conv1d.kernel[...],
          segment_ids,
          self.ple_conv_kernel_size,
          self.ngram_size,
          dtype=hidden_states.dtype,
      )
    else:
      padded = jnp.pad(hidden_states, ((0, 0), (self.short_conv_state_len, 0), (0, 0)))
      conv_out = self.conv1d(padded)
    return jax.nn.silu(conv_out)

  def __call__(
      self,
      hidden_states: jax.Array,
      input_ids: jax.Array,
      conv_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      *,
      precomputed_embeds: jax.Array | None = None,
  ) -> jax.Array:
    """Forward pass injecting hashed n-gram features into hidden streams."""
    is_4d = hidden_states.ndim == 4
    b, s = hidden_states.shape[:2]
    hidden_flat = hidden_states.reshape(b, s, self.hc_hidden_size) if is_4d else hidden_states

    embeds = self.ple_embedding(input_ids) if precomputed_embeds is None else precomputed_embeds
    key_normed = self.norm_key(self.key_proj(embeds)).reshape(b, s, self.hc_count, self.emb_dim)
    value = self.value_proj(embeds)
    query_normed = self.norm_query(hidden_flat).reshape(b, s, self.hc_count, self.emb_dim)

    gate = jnp.sum(key_normed.astype(jnp.float32) * query_normed.astype(jnp.float32), axis=-1, keepdims=True)
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate * self.gate_scale), 1e-6)) * jnp.sign(gate)
    gated_val = (jax.nn.sigmoid(gate) * value[:, :, None, :].astype(jnp.float32)).astype(hidden_states.dtype)

    gated_flat = gated_val.reshape(b, s, self.hc_hidden_size)
    gated_norm = self.norm_conv(gated_flat)

    if conv_mask is not None:
      m = conv_mask[:, :, None].astype(gated_flat.dtype)
      gated_flat, gated_norm = gated_flat * m, gated_norm * m

    out_flat = gated_flat + self._short_conv(gated_norm, segment_ids=segment_ids)
    if conv_mask is not None:
      # The dilated causal conv reads up to `short_conv_state_len` earlier positions, so without this the
      # right-padded positions after the last real token would pick up its activations.
      out_flat = out_flat * m
    return out_flat.reshape(b, s, self.hc_count, self.emb_dim) if is_4d else out_flat


# =================================================================================================
# Decoder layer, scannable 4-layer cycle, and scan helpers
# =================================================================================================


def build_ple_layer(
    config: Any,
    layer_idx: int = 1,
    *,
    sharding: Sharding | None = None,
    rngs: nnx.Rngs,
) -> Qwen3_8PLELayer | None:
  """Instantiates a Qwen3_8PLELayer if configured at layer_idx, else None."""
  if not (bool(config.use_ple_layer) and layer_idx == int(config.ple_layer_id)):
    return None
  c, dt, wdt = config, jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
  return Qwen3_8PLELayer(
      eos_token_id=int(c.ple_eos_token_id),
      emb_dim=int(c.emb_dim),
      hc_count=int(c.hc_count),
      vocab_size=int(c.vocab_size),
      ple_embed_dim=int(c.ple_embed_dim),
      ngram_size=int(c.ngram_size),
      heads_per_ngram=int(c.heads_per_ngram),
      ngram_vocab_size_base=int(c.ngram_vocab_size_base),
      make_ngram_vocab_size_divisible_by=int(c.make_ngram_vocab_size_divisible_by),
      seed=int(c.ple_seed),
      ple_conv_kernel_size=int(c.ple_conv_kernel_size),
      eps=float(c.normalization_layer_epsilon),
      dtype=dt,
      weight_dtype=wdt,
      sharding=sharding,
      routed_lookup=bool(getattr(c, "ple_routed_lookup", False)),
      table_gather_layout=bool(c.ple_table_gather_layout),
      rngs=rngs,
  )


class Qwen3_8DecoderLayer(nnx.Module):
  """Single decoder layer with Hyper-Connection residuals and MoE."""

  def __init__(
      self,
      config: Any,
      layer_idx: int,
      *,
      include_ple: bool = True,
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    c, emb, dt, wdt = config, int(config.emb_dim), jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    ckw = {
        "eps": float(c.normalization_layer_epsilon),
        "dtype": dt,
        "weight_dtype": wdt,
        "sharding": sharding_obj,
        "rngs": rngs,
    }
    hc_kw = {
        "emb_dim": emb,
        "hc_count": int(c.hc_count),
        "hc_lowrank": int(c.hc_lowrank),
        "fused": bool(getattr(c, "hc_fused", False)),
        "kernel": str(c.hc_kernel),
        **ckw,
    }
    cyc = int(c.inhomogeneous_layer_cycle_interval)
    self.layer_type = "linear_attention" if (layer_idx % cyc) != (cyc - 1) else "full_attention"
    self.attn_hyper_connection = Qwen3_8GatedResidual(use_combine=True, **hc_kw)
    if self.layer_type == "linear_attention":
      self.linear_attn = Qwen3_8GatedDeltaNet(
          emb_dim=emb,
          num_k_heads=int(c.gdn_num_key_heads),
          num_v_heads=int(c.gdn_num_value_heads),
          **ckw,
          head_k_dim=int(c.gdn_key_head_dim),
          head_v_dim=int(c.gdn_value_head_dim),
          chunk_size=int(c.gdn_chunk_size),
          conv_kernel_size=int(c.gdn_conv_kernel_dim),
          output_gate_activation=str(c.gdn_output_gate_activation),
          chunk_inverse=str(c.gdn_chunk_inverse),
          matmul_precision=str(getattr(c, "gdn_matmul_precision", "highest")),
          kernel=str(getattr(c, "gdn_kernel", "jax")),
          tokamax_two_pass_bf16=bool(getattr(c, "gdn_tokamax_two_pass_bf16", False)),
          tokamax_chunk_size=int(getattr(c, "gdn_tokamax_chunk_size", 0)),
          tokamax_chain_precision=str(getattr(c, "gdn_tokamax_chain_precision", "highest")),
          tokamax_mini_batch=int(getattr(c, "gdn_tokamax_mini_batch", 0)),
          tokamax_fused_conv_gate=bool(c.gdn_tokamax_fused_conv_gate),
          conv_impl=str(getattr(c, "gdn_conv_impl", "gather")),
          conv_boundary_elementwise=bool(getattr(c, "gdn_conv_boundary_elementwise", False)),
          two_phase=bool(c.gdn_two_phase),
          fuse_shared_projections=bool(getattr(c, "qwen38_fuse_shared_projections", False)),
          rmsnorm_gated_kernel=str(getattr(c, "gdn_rmsnorm_gated_kernel", "jax")),
      )
    else:
      self.self_attn = Qwen3_8SparseAttention(
          emb_dim=emb,
          num_query_heads=int(c.num_query_heads),
          num_kv_heads=int(c.num_kv_heads),
          head_dim=int(c.head_dim),
          partial_rotary_factor=float(c.partial_rotary_factor),
          rope_theta=float(c.rope_max_timescale),
          **ckw,
          mrope_section=tuple(c.mrope_section),
          index_n_heads=int(c.index_n_heads),
          index_kv_heads=int(c.index_kv_heads),
          index_head_dim=int(c.index_head_dim),
          token_budget=int(c.index_select_budget),
          compress_ratio=int(c.index_select_block_size),
          indexer_mask_mode=str(c.qsa_indexer_mask),
          attention_kernel=str(c.qsa_attention_kernel),
          indexer_local_idx_mode=str(c.qsa_indexer_local_idx),
          block_sparse_kernel=str(c.qsa_block_sparse_kernel),
          pallas_block_q=int(getattr(c, "qsa_pallas_block_q", 0)),
          fuse_shared_projections=bool(getattr(c, "qwen38_fuse_shared_projections", False)),
      )
    self.mlp_hyper_connection = Qwen3_8GatedResidual(use_combine=True, **hc_kw)
    m3_moe.set_gmm_tile_m_override(int(getattr(c, "moe_gmm_tile_m", 0)), int(getattr(c, "moe_tgmm_tile_m", 0)))
    moe_executor = m3_moe.moe_from_config(c, sharding_obj)
    if bool(c.moe_lean_dispatch):
      moe_executor = dataclasses.replace(
          moe_executor,
          lean_dispatch=True,
          lean_bf16_expert_out=bool(c.moe_lean_bf16_expert_out),
      )
    self.mlp = Qwen3_8SparseMoeBlock(
        emb_dim=emb,
        shared_expert_intermediate_size=int(c.mlp_dim),
        moe_mlp_dim=int(c.moe_mlp_dim),
        routed_scaling_factor=float(c.routed_scaling_factor),
        num_experts=int(c.num_experts),
        sharding=sharding_obj,
        rngs=rngs,
        num_experts_per_tok=int(c.num_experts_per_tok),
        norm_topk_prob=bool(c.norm_topk_prob),
        dtype=dt,
        weight_dtype=wdt,
        executor=moe_executor,
        gate_up_3d=bool(c.moe_gate_up_3d),
        fsdp_on_experts=bool(c.moe_fsdp_on_experts),
        topk_matmul_vjp=bool(getattr(c, "router_topk_matmul_vjp", False)),
        fuse_shared_projections=bool(getattr(c, "qwen38_fuse_shared_projections", False)),
    )
    self.ple = build_ple_layer(c, layer_idx, sharding=sharding_obj, rngs=rngs) if include_ple else None
    self.per_layer_lb_stats = bool(getattr(c, "moe_per_layer_lb_stats", False))
    self.num_experts = int(c.num_experts)

  def __call__(
      self,
      hidden_states: jax.Array,
      *,
      positions: jax.Array | None = None,
      conv_mask: jax.Array | None = None,
      mask_from_segments: bool = False,
      ple_input_ids: jax.Array | None = None,
      ple_embeds: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      lb_mask: jax.Array | None = None,
      return_aux: bool = False,
      prev_combine: tuple[jax.Array, jax.Array] | None = None,
      defer_mlp_combine: bool = False,
  ) -> Any:
    """Executes single decoder layer forward pass."""
    hidden_states = checkpoint_name(hidden_states, "decoder_layer_input")
    if prev_combine is not None and self.ple is None and self.attn_hyper_connection.kernel == "pallas":
      prev_out, prev_inj = prev_combine
      hidden_states, mixed, inject = self.attn_hyper_connection.combine_and_before_block(
          hidden_states, prev_out, prev_inj
      )
    else:
      if prev_combine is not None:
        prev_out, prev_inj = prev_combine
        hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_out, prev_inj)
      if self.ple is not None and (ple_input_ids is not None or ple_embeds is not None):
        hidden_states = pin_hidden_minor_layout(
            hidden_states
            + self.ple(
                hidden_states,
                ple_input_ids,
                conv_mask=conv_mask,
                segment_ids=segment_ids,
                precomputed_embeds=ple_embeds,
            )
        )
      mixed, inject = self.attn_hyper_connection.before_block(hidden_states)
    if self.layer_type == "linear_attention":
      attn_out = self.linear_attn(
          mixed, attention_mask=conv_mask, segment_ids=segment_ids, mask_from_segments=mask_from_segments
      )
      s_idx = None
    else:
      # Never force `return_selected_blocks=True` on the Pallas block-sparse flash path solely for `return_aux`,
      # because training only needs router LB stats and forcing `return_selected_blocks=True` silently disables
      # the fused Pallas Radix-Select Indexer and keeps 58.7 MB/layer of unused `s_idx` alive.
      need_s_idx = self.self_attn.attention_kernel == "dense" or (
          return_aux and getattr(self.self_attn, "block_sparse_kernel", "jax") != "pallas"
      )
      if need_s_idx:
        attn_out, s_idx = self.self_attn(
            mixed, position_ids=positions, attention_mask=conv_mask, segment_ids=segment_ids, return_selected_blocks=True
        )
      else:
        attn_out = self.self_attn(
            mixed,
            position_ids=positions,
            attention_mask=conv_mask,
            segment_ids=segment_ids,
            return_selected_blocks=False,
        )
        s_idx = None
    if self.mlp_hyper_connection.kernel == "pallas":
      hidden_states, mixed, inject = self.mlp_hyper_connection.combine_and_before_block(
          hidden_states, attn_out, inject
      )
    else:
      hidden_states = shard_batch(self.attn_hyper_connection.combine(hidden_states, attn_out, inject), self.sharding)
      mixed, inject = self.mlp_hyper_connection.before_block(hidden_states)
    mlp_out, r_w, r_idx, r_probs = self.mlp(mixed, return_router_topk=True)
    if defer_mlp_combine and self.mlp_hyper_connection.kernel == "pallas":
      out_state: Any = (hidden_states, mlp_out, inject)
    else:
      out_state = shard_batch(self.mlp_hyper_connection.combine(hidden_states, mlp_out, inject), self.sharding)
    if return_aux and self.per_layer_lb_stats:
      r_probs_f32 = r_probs.astype(jnp.float32)
      reduce_axes = tuple(range(r_probs_f32.ndim - 1))
      eff_m = lb_mask if lb_mask is not None else ((segment_ids != 0) if segment_ids is not None else None)
      if eff_m is not None:
        m_f32 = (eff_m != 0).astype(jnp.float32)
        m_slots = jnp.broadcast_to(jnp.expand_dims(m_f32, -1), r_idx.shape).reshape(-1)
        tok_per_exp = jnp.bincount(r_idx.reshape(-1), weights=m_slots, length=self.num_experts).astype(jnp.float32)
        prob_sum = jnp.sum(r_probs_f32 * jnp.expand_dims(m_f32, -1), axis=reduce_axes)
        tot_rows = jnp.sum(m_f32)
      else:
        tok_per_exp = jnp.bincount(r_idx.reshape(-1), length=self.num_experts).astype(jnp.float32)
        prob_sum = jnp.sum(r_probs_f32, axis=reduce_axes)
        tot_rows = jnp.asarray(float(r_probs_f32.size // self.num_experts), dtype=jnp.float32)
      aux = {
          "router_prob_sum": prob_sum,
          "tokens_per_expert_sum": tok_per_exp,
          "total_rows": tot_rows,
          **({"selected_block_indices": s_idx} if s_idx is not None else {}),
      }
      return out_state, aux
    aux = {
        "router_indices": r_idx,
        "routing_weights": r_w,
        "router_probs": r_probs,
        **({"selected_block_indices": s_idx} if s_idx is not None else {}),
    }
    return (out_state, aux) if return_aux else out_state


class Qwen3_8CycleBlock(nnx.Module):
  """4-layer cycle block composed of 3 GDN layers and 1 QSA layer."""

  def __init__(self, config: Any, *, sharding: Sharding | None = None, rngs: nnx.Rngs):
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    self.gdn_0, self.gdn_1, self.gdn_2, self.qsa_3 = (
        Qwen3_8DecoderLayer(config, i, include_ple=False, sharding=sharding_obj, rngs=rngs) for i in range(4)
    )


def _is_nnx_var(node: Any) -> bool:
  """Returns whether `node` is an `nnx.Variable` leaf for `jax.tree.map`."""
  return isinstance(node, nnx.Variable)


def _stack_cycle_vars(first: Any, *others: Any) -> Any:
  """Stacks per-cycle `nnx.Variable` leaves along axis 0 while prepending `None` to `out_sharding`."""
  if not isinstance(first, nnx.Variable):
    return jnp.stack([first, *others], axis=0)
  stacked = jnp.stack([first.get_value(), *(o.get_value() for o in others)], axis=0)
  spec = first.get_metadata().get("out_sharding")
  if isinstance(spec, jax.sharding.PartitionSpec):
    new_spec = jax.sharding.PartitionSpec(None, *spec)
    cur_sharding = getattr(first.get_value(), "sharding", None)
    if isinstance(cur_sharding, jax.sharding.NamedSharding):
      stacked = jax.device_put(stacked, jax.sharding.NamedSharding(cur_sharding.mesh, new_spec))
    return first.replace(
        stacked, out_sharding=new_spec, eager_sharding=bool(first.get_metadata().get("eager_sharding", False))
    )
  return first.replace(stacked)


def _strip_cycle_axis(var: Any) -> Any:
  """Drops the leading `None` scan axis from `out_sharding` metadata inside `apply_scanned_cycles`."""
  if isinstance(var, nnx.Variable):
    spec = var.get_metadata().get("out_sharding")
    if isinstance(spec, jax.sharding.PartitionSpec) and len(spec) > 0:
      return var.replace(out_sharding=jax.sharding.PartitionSpec(*spec[1:]))
  return var


def create_scanned_cycles(
    config: Any,
    num_cycles: int,
    *,
    sharding: Sharding | None = None,
    rngs: nnx.Rngs,
) -> Qwen3_8CycleBlock:
  """Creates scanned cycle block with stacked parameters along cycle axis."""
  if int(config.inhomogeneous_layer_cycle_interval) != 4:
    raise ValueError(
        f"Scanned cycles require inhomogeneous_layer_cycle_interval == 4, got "
        f"{config.inhomogeneous_layer_cycle_interval}."
    )
  if int(config.num_decoder_layers) % 4 != 0:
    raise ValueError(f"Scanned cycles require num_decoder_layers to be a multiple of 4, got {config.num_decoder_layers}.")
  if bool(config.use_ple_layer) and int(config.ple_layer_id) != 1:
    raise ValueError(f"Scanned cycles only support ple_layer_id == 1, got {config.ple_layer_id}.")
  sharding_obj = sharding or sharding_from_config(config)
  sp = [nnx.split(Qwen3_8CycleBlock(config, sharding=sharding_obj, rngs=rngs), nnx.Param, ...) for _ in range(num_cycles)]
  stacked_trees = [jax.tree.map(_stack_cycle_vars, *(s[i] for s in sp), is_leaf=_is_nnx_var) for i in (1, 2)]
  return nnx.merge(sp[0][0], *stacked_trees)


def _coerce_remat_callable(remat: Any) -> Callable[..., Any] | None:
  """Extracts a `jax.checkpoint` policy callable from `remat` (`Remat`, callable, or `None`)."""
  return m3_core_remat.policy_callable(remat)


def _run_qwen3_8_sublayer(
    layer: Qwen3_8DecoderLayer,
    hidden_states: jax.Array,
    *,
    eff_policy: Callable[..., Any] | None,
    return_aux: bool,
    positions: jax.Array | None = None,
    conv_mask: jax.Array | None = None,
    mask_from_segments: bool = False,
    ple_input_ids: jax.Array | None = None,
    ple_embeds: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    lb_mask: jax.Array | None = None,
    prevent_cse: bool = True,
    defer_mlp_combine: bool = False,
) -> Any:
  """Executes one unscanned `Qwen3_8DecoderLayer`, wrapping in `jax.checkpoint` if active."""
  dyn_kw = {
      k: v
      for k, v in (
          ("positions", positions),
          ("conv_mask", conv_mask),
          ("ple_input_ids", ple_input_ids),
          ("ple_embeds", ple_embeds),
          ("segment_ids", segment_ids),
          ("lb_mask", lb_mask),
      )
      if v is not None
  }
  static_kw = dict(
      return_aux=return_aux, defer_mlp_combine=defer_mlp_combine, mask_from_segments=mask_from_segments
  )
  if eff_policy is None:
    return layer(hidden_states, **static_kw, **dyn_kw)
  gd, lp, lr = nnx.split(layer, nnx.Param, ...)

  def _eval_layer(h_in, p_in, r_in, kw_in):
    mod = nnx.merge(gd, p_in, r_in)
    out = mod(h_in, **static_kw, **kw_in)
    _, _, updated_r = nnx.split(mod, nnx.Param, ...)
    return out, updated_r

  out, new_lr = jax.checkpoint(_eval_layer, policy=eff_policy, prevent_cse=bool(prevent_cse))(
      hidden_states, lp, lr, dyn_kw
  )
  if jax.tree.leaves(new_lr):
    nnx.update(layer, new_lr)
  return out


def apply_scanned_cycles(
    cycles: Qwen3_8CycleBlock,
    ple_layer: Qwen3_8PLELayer | None,
    hidden_states: jax.Array,
    *,
    num_cycles: int,
    positions: jax.Array | None = None,
    conv_mask: jax.Array | None = None,
    mask_from_segments: bool = False,
    ple_input_ids: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    return_aux: bool = False,
    remat: bool = False,
    remat_policy: Any = None,
    sharding: Sharding | None = None,
    peel_ple_cycle: bool = False,
    scan_unroll: int = 1,
    prevent_cse: bool = True,
    peeled_prevent_cse: bool = True,
    unroll_single_scan: bool = False,
    defer_final_combine: bool = False,
) -> Any:
  """Executes scan over stacked cycle weights with per-sublayer checkpointing.

  Read-only frozen PLE lookups (`ple_freeze_table=True`) are hoisted outside `gdn_1`'s `jax.checkpoint`
  so SplitMix64 hashing, sorting, and All-to-All table gathers are never recomputed in backward.
  """
  eff_policy = _coerce_remat_callable(remat_policy)
  if eff_policy is None and remat:
    eff_policy = cp.nothing_saveable
  use_remat = eff_policy is not None
  cyc_sharding = sharding or getattr(cycles, "sharding", None)
  precomputed_ple_embeds: jax.Array | None = None
  if (
      ple_layer is not None
      and ple_input_ids is not None
      and bool(getattr(ple_layer.ple_embedding, "freeze_table", True))
  ):
    precomputed_ple_embeds = jax.lax.stop_gradient(ple_layer.ple_embedding(ple_input_ids))

  if not use_remat:
    c_def, c_params, c_rest = nnx.split(cycles, nnx.Param, ...)
    p_def, p_state = nnx.split(ple_layer) if ple_layer is not None else (None, None)

    def ple_step(h, cyc_idx):
      if p_def is not None and ple_input_ids is not None:
        return jax.lax.cond(
            cyc_idx == 0,
            lambda x: x
            + nnx.merge(p_def, p_state)(
                x,
                ple_input_ids,
                conv_mask=conv_mask,
                segment_ids=segment_ids,
                precomputed_embeds=precomputed_ple_embeds,
            ),
            lambda x: x,
            h,
        )
      return h

    def _unremat_scan_fn(carry, xs):
      carry = shard_batch(carry, cyc_sharding)
      p_slice = jax.tree.map(_strip_cycle_axis, xs[0], is_leaf=_is_nnx_var)
      r_slice = jax.tree.map(_strip_cycle_axis, xs[1], is_leaf=_is_nnx_var)
      blk = nnx.merge(c_def, p_slice, r_slice)
      kw = dict(
          positions=positions, conv_mask=conv_mask, segment_ids=segment_ids, mask_from_segments=mask_from_segments
      )
      if return_aux:
        h, a0 = blk.gdn_0(carry, return_aux=True, **kw)
        h, a1 = blk.gdn_1(ple_step(h, xs[2]), return_aux=True, **kw)
        h, a2 = blk.gdn_2(h, return_aux=True, **kw)
        h, a3 = blk.qsa_3(h, return_aux=True, **kw)
        return shard_batch(h, cyc_sharding), (a0, a1, a2, a3)
      h = ple_step(blk.gdn_0(carry, **kw), xs[2])
      return shard_batch(blk.qsa_3(blk.gdn_2(blk.gdn_1(h, **kw), **kw), **kw), cyc_sharding), None

    eff_unroll = min(max(1, int(scan_unroll)), max(1, num_cycles))
    res = jax.lax.scan(_unremat_scan_fn, hidden_states, (c_params, c_rest, jnp.arange(num_cycles)), unroll=eff_unroll)
    if return_aux:
      return res[0], [jax.tree.map(lambda x, c=c: x[c], res[1][k]) for c in range(num_cycles) for k in range(4)]
    return res[0]

  sub_names = ("gdn_0", "gdn_1", "gdn_2", "qsa_3")
  sub_defs: dict[str, Any] = {}
  sub_params: dict[str, Any] = {}
  sub_rests: dict[str, Any] = {}
  for name in sub_names:
    gd, lp, lr = nnx.split(getattr(cycles, name), nnx.Param, ...)
    sub_defs[name] = gd
    sub_params[name] = lp
    sub_rests[name] = lr

  p_def, p_params, p_rest = nnx.split(ple_layer, nnx.Param, ...) if ple_layer is not None else (None, None, None)
  if precomputed_ple_embeds is not None:
    # Frozen PLE lookup was hoisted above; drop the giant embedding table from `scan` / `remat2` inputs
    # (whether it lives in `p_params` or in `p_rest` as a frozen variable).
    def _strip_ple_emb(tree: Any) -> Any:
      return jax.tree.map(
          lambda v: v.replace(jnp.zeros((), dtype=jnp.float32)) if _is_nnx_var(v) else jnp.zeros((), dtype=jnp.float32),
          tree,
          is_leaf=_is_nnx_var,
      )

    if p_params is not None and "ple_embedding" in p_params:
      p_params = nnx.State({k: (_strip_ple_emb(v) if k == "ple_embedding" else v) for k, v in p_params.items()})
    if p_rest is not None and "ple_embedding" in p_rest:
      p_rest = nnx.State({k: (_strip_ple_emb(v) if k == "ple_embedding" else v) for k, v in p_rest.items()})
  dyn_kw = {
      k: v for k, v in (("positions", positions), ("conv_mask", conv_mask), ("segment_ids", segment_ids)) if v is not None
  }
  ple_kw = {k: v for k, v in (("conv_mask", conv_mask), ("segment_ids", segment_ids)) if v is not None}

  peel = bool(peel_ple_cycle) and p_def is not None and ple_input_ids is not None and num_cycles > 1
  n_scan_eff = (num_cycles - 1) if peel else num_cycles
  scan_eff_policy = m3_core_remat.scan_safe_policy(eff_policy) if n_scan_eff == 1 else eff_policy
  fuse_cross_hc = cycles.gdn_0.mlp_hyper_connection.kernel == "pallas"

  def _shard_state(st: Any) -> Any:
    if isinstance(st, tuple):
      return tuple(shard_batch(v, cyc_sharding) for v in st)
    return shard_batch(st, cyc_sharding)

  def _run_slot(
      name: str,
      h_in: Any,
      p_slice: Any,
      r_slice: Any,
      cyc_idx: jax.Array,
      ple_mode: str = "cond",
      defer_mlp_combine: bool = False,
      in_scan: bool = True,
  ) -> Any:
    gd = sub_defs[name]
    lp = jax.tree.map(_strip_cycle_axis, p_slice, is_leaf=_is_nnx_var)
    lr = jax.tree.map(_strip_cycle_axis, r_slice, is_leaf=_is_nnx_var)
    # Keep `jax.lax.cond` inside `gdn_1`'s outer `jax.checkpoint` (matching unscanned `layers_1`) so
    # `cond` linearization never pads the false branch with `p_params`-shaped residuals across cycles.
    with_ple = name == "gdn_1" and p_def is not None and ple_input_ids is not None and ple_mode != "off"

    def _eval_slot(x_in, p_in, r_in, kw_in, cyc_in, pp_in, pr_in, pids_in, pkw_in, pemb_in):
      prev_comb = None
      if isinstance(x_in, tuple):
        x_in, p_out, p_inj = x_in
        prev_comb = (p_out, p_inj)
      if with_ple and ple_mode == "on":
        x_in = shard_batch(
            x_in + nnx.merge(p_def, pp_in, pr_in)(x_in, pids_in, precomputed_embeds=pemb_in, **pkw_in),
            cyc_sharding,
        )
      elif with_ple:
        x_in = jax.lax.cond(
            cyc_in == 0,
            lambda z: z + nnx.merge(p_def, pp_in, pr_in)(z, pids_in, precomputed_embeds=pemb_in, **pkw_in),
            lambda z: z,
            x_in,
        )
        x_in = shard_batch(x_in, cyc_sharding)
      lyr = nnx.merge(gd, p_in, r_in)
      return lyr(
          x_in,
          return_aux=return_aux,
          prev_combine=prev_comb,
          mask_from_segments=mask_from_segments,
          defer_mlp_combine=defer_mlp_combine,
          **kw_in,
      )

    args = (
        h_in,
        lp,
        lr,
        dyn_kw,
        cyc_idx if with_ple else None,
        p_params if with_ple else None,
        p_rest if with_ple else None,
        ple_input_ids if with_ple else None,
        ple_kw if with_ple else None,
        precomputed_ple_embeds if with_ple else None,
    )
    if use_remat:
      slot_policy = scan_eff_policy if in_scan else eff_policy
      slot_prevent_cse = bool(prevent_cse) if in_scan else bool(peeled_prevent_cse)
      return jax.checkpoint(_eval_slot, policy=slot_policy, prevent_cse=slot_prevent_cse)(*args)
    return _eval_slot(*args)

  def _cycle(carry, p_slices, r_slices, cyc_idx, ple_mode, *, in_scan: bool = True, defer_qsa_combine: bool = False):
    h = _shard_state(carry) if isinstance(carry, tuple) else shard_batch(carry, cyc_sharding)
    # Cross-layer HC fusion: fuse mlp_hc.combine into next sublayer's attn_hc.before_block.
    # Skip gdn_0 -> gdn_1 ONLY when PLE may execute between them (ple_mode != "off" and PLE exists).
    has_ple_before_gdn1 = p_def is not None and ple_input_ids is not None and ple_mode != "off"
    d0 = fuse_cross_hc and not has_ple_before_gdn1
    d1 = fuse_cross_hc
    d2 = fuse_cross_hc
    d3 = bool(defer_qsa_combine and fuse_cross_hc)
    if return_aux:
      h, a0 = _run_slot("gdn_0", h, p_slices["gdn_0"], r_slices["gdn_0"], cyc_idx, ple_mode, defer_mlp_combine=d0, in_scan=in_scan)
      h, a1 = _run_slot("gdn_1", _shard_state(h), p_slices["gdn_1"], r_slices["gdn_1"], cyc_idx, ple_mode, defer_mlp_combine=d1, in_scan=in_scan)
      h, a2 = _run_slot("gdn_2", _shard_state(h), p_slices["gdn_2"], r_slices["gdn_2"], cyc_idx, ple_mode, defer_mlp_combine=d2, in_scan=in_scan)
      h, a3 = _run_slot("qsa_3", _shard_state(h), p_slices["qsa_3"], r_slices["qsa_3"], cyc_idx, ple_mode, defer_mlp_combine=d3, in_scan=in_scan)
      out_h = _shard_state(h) if d3 else shard_batch(h, cyc_sharding)
      return out_h, (a0, a1, a2, a3)
    h = _shard_state(_run_slot("gdn_0", h, p_slices["gdn_0"], r_slices["gdn_0"], cyc_idx, ple_mode, defer_mlp_combine=d0, in_scan=in_scan))
    h = _shard_state(_run_slot("gdn_1", h, p_slices["gdn_1"], r_slices["gdn_1"], cyc_idx, ple_mode, defer_mlp_combine=d1, in_scan=in_scan))
    h = _shard_state(_run_slot("gdn_2", h, p_slices["gdn_2"], r_slices["gdn_2"], cyc_idx, ple_mode, defer_mlp_combine=d2, in_scan=in_scan))
    h = _run_slot("qsa_3", h, p_slices["qsa_3"], r_slices["qsa_3"], cyc_idx, ple_mode, defer_mlp_combine=d3, in_scan=in_scan)
    return (_shard_state(h) if d3 else shard_batch(h, cyc_sharding)), None

  def scan_fn(carry, xs):
    p_slices, r_slices, cyc_idx = xs
    return _cycle(carry, p_slices, r_slices, cyc_idx, "off" if peel else "cond", in_scan=True)

  def _take(tree, sl):
    return jax.tree.map(lambda v: v.replace(v.get_value()[sl]) if _is_nnx_var(v) else v[sl], tree, is_leaf=_is_nnx_var)

  first_aux = None
  scan_params, scan_rests, cyc_ids, n_scan = sub_params, sub_rests, jnp.arange(num_cycles), num_cycles
  if peel:
    unroll_remaining_one = bool(unroll_single_scan) and (num_cycles - 1 == 1)
    hidden_states, first_aux = _cycle(
        hidden_states,
        _take(sub_params, 0),
        _take(sub_rests, 0),
        jnp.int32(0),
        "on",
        in_scan=False,
        defer_qsa_combine=unroll_remaining_one,
    )
    if unroll_remaining_one:
      # Eliminate the degenerate 1-trip while barrier on 8-layer models and fuse cross-cycle L3->L4 HC
      # (and optionally L7->hyper_connection_mixer when defer_final_combine=True).
      hidden_states, second_aux = _cycle(
          hidden_states,
          _take(sub_params, 1),
          _take(sub_rests, 1),
          jnp.int32(1),
          "off",
          in_scan=False,
          defer_qsa_combine=bool(defer_final_combine),
      )
      if return_aux:
        return hidden_states, list(first_aux) + list(second_aux)
      return hidden_states
    scan_params, scan_rests = _take(sub_params, slice(1, None)), _take(sub_rests, slice(1, None))
    cyc_ids, n_scan = jnp.arange(1, num_cycles), num_cycles - 1

  # Retain the trip-count-1 while loop as a memory barrier when `n_scan == 1` so XLA does not
  # inline the single cycle and overlap activation temporaries across the remat boundary.
  eff_unroll = min(max(1, int(scan_unroll)), max(1, n_scan))
  with m3_core_remat.trip_count_one_scan_barrier(n_scan == 1):
    res = jax.lax.scan(scan_fn, hidden_states, (scan_params, scan_rests, cyc_ids), unroll=eff_unroll)
  if return_aux:
    auxs = [jax.tree.map(lambda x, c=c: x[c], res[1][k]) for c in range(n_scan) for k in range(4)]
    return res[0], (list(first_aux) + auxs) if peel else auxs
  return res[0]


def copy_unscanned_to_scanned(unscanned_decoder: Any, scanned_decoder: Any) -> None:
  """Copies and stacks weights from unscanned decoder layers into scanned cycles."""
  u, s = getattr(unscanned_decoder, "decoder", unscanned_decoder), getattr(scanned_decoder, "decoder", scanned_decoder)
  if u.scan_layers or not s.scan_layers:
    raise ValueError(f"Expected an unscanned and a scanned decoder, got scan_layers={u.scan_layers}, {s.scan_layers}.")
  if u.num_layers != 4 * s.num_cycles:
    raise ValueError(f"Layer count mismatch: unscanned={u.num_layers} layers, scanned={s.num_cycles} cycles of 4.")
  if u.ple_layer_id != s.ple_layer_id:
    raise ValueError(f"PLE layer mismatch: unscanned ple_layer_id={u.ple_layer_id}, scanned={s.ple_layer_id}.")
  if hasattr(unscanned_decoder, "lm_head") and hasattr(scanned_decoder, "lm_head"):
    nnx.update(scanned_decoder.lm_head, nnx.state(unscanned_decoder.lm_head))
  u_mtp, s_mtp = getattr(unscanned_decoder, "mtp", None), getattr(scanned_decoder, "mtp", None)
  if (u_mtp is not None) != (s_mtp is not None):
    raise ValueError(f"MTP presence mismatch: unscanned={u_mtp is not None}, scanned={s_mtp is not None}.")
  if u_mtp is not None:
    nnx.update(s_mtp, nnx.state(u_mtp))

  def get_sub(l, a):
    return (l.attn_hyper_connection, getattr(l, a), l.mlp_hyper_connection, l.mlp)

  for k, name in enumerate(["gdn_0", "gdn_1", "gdn_2", "qsa_3"]):
    a = "linear_attn" if k < 3 else "self_attn"
    st = [nnx.state(get_sub(getattr(u, f"layers_{4 * c + k}"), a)) for c in range(s.num_cycles)]
    nnx.update(get_sub(getattr(s.cycles, name), a), jax.tree.map(_stack_cycle_vars, *st, is_leaf=_is_nnx_var))
  for m in ("token_embedder", "hyper_connection_mixer"):
    nnx.update(getattr(s, m), nnx.state(getattr(u, m)))
  if u.ple_layer_id is not None:
    nnx.update(s.ple, nnx.state(getattr(u, f"layers_{u.ple_layer_id}").ple))


# =================================================================================================
# Multi-token prediction (MTP) draft block
# =================================================================================================


class Qwen3_8MTPBlock(nnx.Module):
  """Single-layer MTP draft block fusing next-token embeddings and HC streams."""

  def __init__(self, config: Any, *, sharding: Sharding | None = None, rngs: nnx.Rngs):
    self.config, self.emb_dim = config, int(config.emb_dim)
    self.hc_count, self.hc_lowrank = int(config.hc_count), int(config.hc_lowrank)
    self.remat_policy: Callable[..., Any] | None = None
    self.remat = False
    sharding_obj = sharding or sharding_from_config(config)
    self.sharding = sharding_obj
    dt, wdt, eps = jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype), float(config.normalization_layer_epsilon)
    self.pre_fc_norm_embedding = Qwen3_8RMSNorm(self.emb_dim, eps=eps, sharding=sharding_obj, rngs=rngs)
    self.pre_fc_norm_hidden = Qwen3_8RMSNorm(self.hc_count * self.emb_dim, eps=eps, sharding=sharding_obj, rngs=rngs)
    l_kw = {"dtype": dt, "param_dtype": wdt, "rngs": rngs}
    self.fc_embedding = _linear(self.emb_dim, self.emb_dim, sharding_obj, "fc_embedding", ("embed", None), **l_kw)
    self.fc_hidden = _linear(self.emb_dim, self.emb_dim, sharding_obj, "fc_hidden", ("embed", None), **l_kw)
    cyc = int(config.inhomogeneous_layer_cycle_interval)
    self.layers_0 = Qwen3_8DecoderLayer(config, layer_idx=cyc - 1, include_ple=False, sharding=sharding_obj, rngs=rngs)
    self.hyper_connection_mixer = Qwen3_8GatedResidual(
        emb_dim=self.emb_dim,
        hc_count=self.hc_count,
        hc_lowrank=self.hc_lowrank,
        use_combine=False,
        eps=eps,
        dtype=dt,
        weight_dtype=wdt,
        fused=bool(getattr(config, "hc_fused", False)),
        kernel=str(config.hc_kernel),
        sharding=sharding_obj,
        rngs=rngs,
    )
    self.peeled_remat_prevent_cse = bool(getattr(config, "qwen38_peeled_remat_prevent_cse", True))

  def __call__(
      self,
      hc_hidden_states: jax.Array,
      next_token_embeds: jax.Array,
      *,
      positions: jax.Array | None = None,
      conv_mask: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      lb_mask: jax.Array | None = None,
      return_aux: bool = False,
  ) -> jax.Array | tuple[jax.Array, dict[str, Any]]:
    """Forward pass fusing next-token embeddings with HC hidden states."""
    expected_dim = self.hc_count * self.emb_dim
    if hc_hidden_states.shape[-1] != expected_dim:
      raise ValueError(
          f"hc_hidden_states last dimension {hc_hidden_states.shape[-1]} "
          f"must equal hc_count * emb_dim ({expected_dim})."
      )
    expected_embed_shape = (*hc_hidden_states.shape[:-1], self.emb_dim)
    if next_token_embeds.shape != expected_embed_shape:
      raise ValueError(f"next_token_embeds shape {next_token_embeds.shape} must match {expected_embed_shape}.")
    e_proj = self.fc_embedding(self.pre_fc_norm_embedding(next_token_embeds))
    h_norm = self.pre_fc_norm_hidden(hc_hidden_states).reshape(*hc_hidden_states.shape[:-1], self.hc_count, self.emb_dim)
    # Applied with the streams folded into the sequence, `[B, S * hc_count, E]`: on the 4-D form the partitioner
    # returns a wrong `fc_hidden` kernel gradient when the batch and the sequence are sharded on different mesh axes
    # (`fsdp` x `context`; seen with JAX 0.11.1 and 0.12.1).
    h_proj = self.fc_hidden(h_norm.reshape(h_norm.shape[0], -1, self.emb_dim)).reshape(h_norm.shape)
    h_mtp_in = (h_proj + jnp.expand_dims(e_proj, axis=-2)).reshape(hc_hidden_states.shape)
    eff_policy = self.remat_policy if self.remat else None
    if self.remat and eff_policy is None:
      eff_policy = cp.nothing_saveable
    if lb_mask is None and self.layers_0.per_layer_lb_stats:
      b_sz, s_len = hc_hidden_states.shape[:2]
      if segment_ids is not None:
        m_mtp = ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
      else:
        m_mtp = jnp.ones((b_sz, max(0, s_len - 1)), dtype=jnp.float32)
      lb_mask = jnp.pad(m_mtp, ((0, 0), (0, 1)))
    defer_mtp_combine = (
        self.hyper_connection_mixer.kernel == "pallas" and self.layers_0.mlp_hyper_connection.kernel == "pallas"
    )
    out = _run_qwen3_8_sublayer(
        self.layers_0,
        h_mtp_in,
        eff_policy=eff_policy,
        return_aux=return_aux,
        positions=positions,
        conv_mask=conv_mask,
        segment_ids=segment_ids,
        lb_mask=lb_mask,
        prevent_cse=self.peeled_remat_prevent_cse,
        defer_mlp_combine=defer_mtp_combine,
    )
    h_layer, aux = out if return_aux else (out, None)
    if isinstance(h_layer, tuple):
      h_prev, mlp_out, inj = h_layer
      _, h_out = self.hyper_connection_mixer.combine_and_mix_input(h_prev, mlp_out, inj)
    else:
      h_out = self.hyper_connection_mixer.mix_input(h_layer)
    return (h_out, aux) if return_aux else h_out

  def set_remat(self, remat: Any) -> None:
    """Updates the MTP block's activation checkpointing policy in place."""
    self.remat_policy = _coerce_remat_callable(remat)
    self.remat = self.remat_policy is not None


# =================================================================================================
# Cross-entropy, router load-balancing, and total training loss
# =================================================================================================


def cross_entropy_loss(
    logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Computes cross-entropy loss between logits and target token IDs in float32."""
  if logits.size == 0 or targets.size == 0:
    raise ValueError("logits and targets must be non-empty.")
  if logits.shape[:-1] != targets.shape:
    raise ValueError(f"logits prefix shape {logits.shape[:-1]} must match targets shape {targets.shape}.")
  if mask is not None and mask.shape != targets.shape:
    raise ValueError(f"mask shape {mask.shape} must match targets shape {targets.shape}.")
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  loss = -jnp.take_along_axis(log_probs, jnp.expand_dims(targets, -1), axis=-1).squeeze(-1)
  if mask is not None:
    m = mask.astype(jnp.float32)
    return jnp.sum(loss * m) / jnp.maximum(jnp.sum(m), 1.0)
  return jnp.mean(loss)


def router_load_balancing_loss(
    aux_list: Any,
    num_experts: int,
    mask: jax.Array | None = None,
    mtp_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
) -> jax.Array:
  """Computes MoE router load balancing auxiliary loss across decoder layers."""
  if aux_list is None:
    raise ValueError("aux_list cannot be None.")
  eff_mask: jax.Array | None = None
  if mask is not None:
    eff_mask = mask != 0
  if segment_ids is not None:
    seg_valid = segment_ids != 0
    eff_mask = seg_valid if eff_mask is None else (eff_mask & seg_valid)
  eff_mtp_mask = (mtp_mask != 0) if mtp_mask is not None else eff_mask

  if isinstance(aux_list, dict):
    if "layer_aux" not in aux_list:
      raise ValueError("aux_list dict must contain 'layer_aux'.")
    layer_items = [(layer, eff_mask) for layer in aux_list["layer_aux"]]
    if aux_list.get("mtp_aux") is not None:
      layer_items.append((aux_list["mtp_aux"], eff_mtp_mask))
  elif isinstance(aux_list, (list, tuple)):
    layer_items = [(layer, eff_mask) for layer in aux_list]
  else:
    raise ValueError(f"Unsupported aux_list type: {type(aux_list)}.")
  if not layer_items:
    raise ValueError("aux_list contains no layers.")
  for i, (layer_aux, _) in enumerate(layer_items):
    if not isinstance(layer_aux, dict):
      raise ValueError(f"Layer {i} aux must be a dict.")
    has_pre = "router_prob_sum" in layer_aux and "tokens_per_expert_sum" in layer_aux and "total_rows" in layer_aux
    has_raw = "router_probs" in layer_aux and "router_indices" in layer_aux
    if not (has_pre or has_raw):
      raise ValueError(f"Layer {i} aux must contain either pre-reduced LB stats or ('router_probs', 'router_indices').")

  tokens_per_expert_sum = jnp.zeros(num_experts, dtype=jnp.float32)
  router_prob_sum = jnp.zeros(num_experts, dtype=jnp.float32)
  total_rows = jnp.array(0.0, dtype=jnp.float32)

  for layer_aux, layer_mask in layer_items:
    if "router_prob_sum" in layer_aux:
      tokens_per_expert_sum = tokens_per_expert_sum + layer_aux["tokens_per_expert_sum"].astype(jnp.float32)
      router_prob_sum = router_prob_sum + layer_aux["router_prob_sum"].astype(jnp.float32)
      total_rows = total_rows + layer_aux["total_rows"].astype(jnp.float32)
      continue
    r_probs = layer_aux["router_probs"].astype(jnp.float32)
    r_idx = layer_aux["router_indices"]
    prob_reduce_axes = tuple(range(r_probs.ndim - 1))
    if layer_mask is not None:
      m = (layer_mask != 0).astype(jnp.float32)
      m_slots = jnp.broadcast_to(jnp.expand_dims(m, -1), r_idx.shape).reshape(-1)
      tokens_per_expert_sum = tokens_per_expert_sum + jnp.bincount(
          r_idx.reshape(-1), weights=m_slots, length=num_experts
      ).astype(jnp.float32)
      router_prob_sum = router_prob_sum + jnp.sum(r_probs * jnp.expand_dims(m, -1), axis=prob_reduce_axes)
      total_rows = total_rows + jnp.sum(m)
    else:
      tokens_per_expert_sum = tokens_per_expert_sum + jnp.bincount(
          r_idx.reshape(-1), length=num_experts
      ).astype(jnp.float32)
      router_prob_sum = router_prob_sum + jnp.sum(r_probs, axis=prob_reduce_axes)
      total_rows = total_rows + float(r_probs.size // num_experts)

  denom = jnp.maximum(total_rows, 1.0)
  tokens_per_expert = tokens_per_expert_sum / denom
  router_prob_per_expert = router_prob_sum / denom
  return (num_experts * jnp.sum(tokens_per_expert * router_prob_per_expert)).astype(jnp.float32)


def compute_total_loss(
    model: Any,
    input_tokens: jax.Array,
    target_tokens: jax.Array,
    *,
    target_mask: jax.Array | None = None,
    router_mask: jax.Array | None = None,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    router_aux_coeff: float | None = None,
    mtp_loss_coeff: float | None = None,
    use_mtp: bool = True,
    **kwargs: Any,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes primary CE loss, router load balancing loss, and optional MTP loss."""
  if router_aux_coeff is None:
    router_aux_coeff = getattr(model.config, "load_balance_loss_weight", None)
  if router_aux_coeff is None:
    raise ValueError("router_aux_coeff must be specified or present in model.config.load_balance_loss_weight.")
  router_aux_coeff = float(router_aux_coeff)

  run_mtp, need_aux = use_mtp and (model.mtp is not None), router_aux_coeff > 0.0
  out = model(
      input_tokens,
      positions,
      segment_ids,
      return_aux=need_aux,
      return_mtp=run_mtp,
      **kwargs,
  )
  primary_out = out[0] if (run_mtp or need_aux) else out
  aux = out[1] if (run_mtp or need_aux) else None
  mtp_out = aux["mtp_logits"] if (run_mtp and need_aux) else (out[1] if run_mtp else None)

  eff_target_mask = target_mask
  if segment_ids is not None:
    seg_valid = (segment_ids != 0).astype(jnp.float32)
    eff_target_mask = seg_valid if eff_target_mask is None else (eff_target_mask.astype(jnp.float32) * seg_valid)
  primary_loss = cross_entropy_loss(primary_out, target_tokens, mask=eff_target_mask)

  mtp_aux_mask = None
  mtp_router_mask = None
  mtp_loss = None
  if run_mtp and mtp_out is not None:
    if mtp_out.shape[1] <= 1:
      mtp_loss = jnp.array(0.0, dtype=jnp.float32)
      mtp_aux_mask = jnp.zeros_like(target_tokens, dtype=jnp.float32)
      mtp_router_mask = mtp_aux_mask
    else:
      same_seg = (
          ((segment_ids[:, :-1] == segment_ids[:, 1:]) & (segment_ids[:, :-1] != 0)).astype(jnp.float32)
          if segment_ids is not None
          else None
      )
      m = (
          target_mask[:, 1:].astype(jnp.float32)
          if target_mask is not None
          else jnp.ones_like(target_tokens[:, 1:], dtype=jnp.float32)
      )
      if same_seg is not None:
        m = m * same_seg
      mtp_aux_mask = jnp.pad(m, ((0, 0), (0, 1)))
      if router_mask is not None:
        mr = router_mask[:, 1:].astype(jnp.float32)
        if same_seg is not None:
          mr = mr * same_seg
        mtp_router_mask = jnp.pad(mr, ((0, 0), (0, 1)))
      else:
        mtp_router_mask = mtp_aux_mask
      mtp_loss = cross_entropy_loss(mtp_out[:, :-1, :], target_tokens[:, 1:], mask=m)

  router_loss = (
      router_load_balancing_loss(
          aux,
          int(model.config.num_experts),
          mask=router_mask if router_mask is not None else target_mask,
          mtp_mask=mtp_router_mask,
          segment_ids=segment_ids,
      )
      if need_aux
      else jnp.array(0.0, dtype=jnp.float32)
  )
  total_loss = primary_loss + router_aux_coeff * router_loss
  metrics = {"total_loss": total_loss, "primary_loss": primary_loss, "router_loss": router_loss}

  if mtp_loss is not None:
    if mtp_loss_coeff is None:
      mtp_loss_coeff_val = getattr(model.config, "mtp_loss_scaling_factor", None)
    else:
      mtp_loss_coeff_val = mtp_loss_coeff
    if mtp_loss_coeff_val is None:
      raise ValueError(
          "mtp_loss_coeff must be specified or present in model.config.mtp_loss_scaling_factor when MTP is enabled."
      )
    alpha = float(mtp_loss_coeff_val)
    total_loss = total_loss + alpha * mtp_loss
    metrics["total_loss"], metrics["mtp_loss"] = total_loss, mtp_loss

  return total_loss, metrics


# =================================================================================================
# Decoder backbone, top-level model, and factory
# =================================================================================================


def _positions_and_conv_mask(
    tokens: jax.Array,
    positions: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Computes default positions and convolution mask if not provided."""
  b, s = tokens.shape
  pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)) if positions is None else positions
  cmask = (segment_ids != 0).astype(jnp.int32) if segment_ids is not None else None
  return pos, cmask


class Qwen3_8Decoder(nnx.Module):
  """Decoder stack with token embedding, 4-stream residual, and final mixer."""

  def __init__(self, config: Any, *, sharding: Sharding | None = None, rngs: nnx.Rngs):
    c, dt, wdt = config, jnp.dtype(config.dtype), jnp.dtype(config.weight_dtype)
    self.sharding = sharding or DefaultSharding()
    self.emb_dim, self.vocab_size, self.eos_token_id = int(c.emb_dim), int(c.vocab_size), int(c.ple_eos_token_id)
    self.num_layers, self.hc_count, self.scan_layers = int(c.num_decoder_layers), int(c.hc_count), bool(c.scan_layers)
    self.remat_policy: Callable[..., Any] | None = None
    self.remat = False
    self.dtype, self.weight_dtype = dt, wdt
    self.sharding = sharding or sharding_from_config(config)
    table_shape = (self.vocab_size, self.emb_dim)
    self.token_embedder = nnx.Embed(
        *table_shape,
        dtype=dt,
        param_dtype=wdt,
        embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
        rngs=rngs,
    )
    self.ple_layer_id = int(c.ple_layer_id) if bool(c.use_ple_layer) else None
    self.peel_ple_cycle = bool(getattr(c, "ple_peel_first_cycle", False))
    self.scan_cycle_unroll = int(getattr(c, "scan_cycle_unroll", 1))
    self.scan_remat_prevent_cse = bool(getattr(c, "qwen38_scan_remat_prevent_cse", True))
    self.peeled_remat_prevent_cse = bool(getattr(c, "qwen38_peeled_remat_prevent_cse", True))
    self.unroll_single_scan_cycle = bool(getattr(c, "qwen38_unroll_single_scan_cycle", False))
    if self.scan_layers:
      if int(config.inhomogeneous_layer_cycle_interval) != 4:
        raise ValueError(
            f"Scanned cycles require inhomogeneous_layer_cycle_interval == 4, got "
            f"{config.inhomogeneous_layer_cycle_interval}."
        )
      if self.num_layers % 4 != 0:
        raise ValueError(f"Scanned cycles require num_decoder_layers to be a multiple of 4, got {self.num_layers}.")
      if bool(config.use_ple_layer) and int(config.ple_layer_id) != 1:
        raise ValueError(f"Scanned cycles only support ple_layer_id == 1, got {config.ple_layer_id}.")
      self.num_cycles = self.num_layers // 4
      self.cycles = create_scanned_cycles(config, self.num_cycles, sharding=self.sharding, rngs=rngs)
      self.ple = build_ple_layer(config, sharding=self.sharding, rngs=rngs)
    else:
      for i in range(self.num_layers):
        setattr(self, f"layers_{i}", Qwen3_8DecoderLayer(config, i, include_ple=True, sharding=self.sharding, rngs=rngs))
    self.hyper_connection_mixer = Qwen3_8GatedResidual(
        emb_dim=self.emb_dim,
        hc_count=self.hc_count,
        hc_lowrank=int(config.hc_lowrank),
        use_combine=False,
        eps=float(config.normalization_layer_epsilon),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        fused=bool(getattr(config, "hc_fused", False)),
        kernel=str(config.hc_kernel),
        sharding=self.sharding,
        rngs=rngs,
    )

  def __call__(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      return_aux: bool = False,
      return_pre_mixer: bool = False,
      return_tok_emb: bool = False,
  ) -> Any:
    """Forward pass computing full decoder representations."""
    tok = decoder_input_tokens
    pos, cmask = _positions_and_conv_mask(tok, decoder_positions, decoder_segment_ids)
    pids = tok if cmask is None else jnp.where(cmask.astype(jnp.bool_), tok, self.eos_token_id)
    tok_emb = shard_batch(pin_hidden_minor_layout(self.token_embedder(tok)), self.sharding, "token_embeds")
    h, aux_list = (
        init_hyper_connection_streams(tok_emb, hc_count=self.hc_count, sharding=self.sharding),
        [],
    )
    eff_policy = self.remat_policy if self.remat else None
    if self.remat and eff_policy is None:
      eff_policy = cp.nothing_saveable
    if self.scan_layers:
      res = apply_scanned_cycles(
          self.cycles,
          self.ple,
          h,
          num_cycles=self.num_cycles,
          positions=pos,
          conv_mask=cmask,
          mask_from_segments=decoder_segment_ids is not None,
          ple_input_ids=pids,
          segment_ids=decoder_segment_ids,
          return_aux=return_aux,
          remat=self.remat,
          remat_policy=eff_policy,
          sharding=self.sharding,
          peel_ple_cycle=self.peel_ple_cycle,
          scan_unroll=self.scan_cycle_unroll,
          prevent_cse=self.scan_remat_prevent_cse,
          peeled_prevent_cse=self.peeled_remat_prevent_cse,
          unroll_single_scan=self.unroll_single_scan_cycle,
          defer_final_combine=(self.hyper_connection_mixer.kernel == "pallas"),
      )
      h, aux_list = res if return_aux else (res, [])
    else:
      for i in range(self.num_layers):
        lyr = getattr(self, f"layers_{i}")
        ple_emb = None
        if lyr.ple is not None and bool(getattr(lyr.ple.ple_embedding, "freeze_table", True)):
          ple_emb = jax.lax.stop_gradient(lyr.ple.ple_embedding(pids))
        out = _run_qwen3_8_sublayer(
            lyr,
            h,
            eff_policy=eff_policy,
            return_aux=return_aux,
            positions=pos,
            conv_mask=cmask,
            mask_from_segments=decoder_segment_ids is not None,
            ple_input_ids=pids,
            ple_embeds=ple_emb,
            segment_ids=decoder_segment_ids,
        )
        h, _ = (out[0], aux_list.append(out[1])) if return_aux else (out, None)
    if isinstance(h, tuple):
      h_prev, mlp_out, inj = h
      h_4stream, h_mixed = self.hyper_connection_mixer.combine_and_mix_input(h_prev, mlp_out, inj)
      h_4stream = shard_batch(h_4stream, self.sharding)
      h_mixed = shard_batch(h_mixed, self.sharding, "mixed_streams")
    else:
      h_4stream, h_mixed = h, shard_batch(self.hyper_connection_mixer.mix_input(h), self.sharding, "mixed_streams")
    if return_pre_mixer:
      if return_tok_emb:
        return (h_mixed, h_4stream, aux_list, tok_emb) if return_aux else (h_mixed, h_4stream, tok_emb)
      return (h_mixed, h_4stream, aux_list) if return_aux else (h_mixed, h_4stream)
    return (h_mixed, aux_list) if return_aux else h_mixed

  def set_remat(self, remat: Any) -> None:
    """Updates the decoder's per-sublayer activation checkpointing policy in place."""
    self.remat_policy = _coerce_remat_callable(remat)
    self.remat = self.remat_policy is not None


class Qwen3_8FlashNextModel(nnx.Module):
  """Top-level Qwen3.8-Flash-Next model with decoder and lm_head."""

  def __init__(
      self,
      config: Any,
      mesh: Any = None,
      *,
      quant_mode: str = "train",
      sharding: Sharding | None = None,
      rngs: nnx.Rngs,
  ):
    if isinstance(config, Qwen3_8FlashNextConfig):
      raise NotImplementedError(
          "Building Qwen3.8-Flash-Next from a `Qwen3_8FlashNextConfig` is not supported yet: its MoE executor reads "
          "backend settings (`megablox`, `use_tokamax_gmm`, ...) that `ModelConfig` does not carry. Pass a "
          "`pyconfig` config instead."
      )
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    with enter_mesh_scope(mesh, shard_mode=getattr(config, "shard_mode", "auto")):
      self.config, self.mesh, self.quant_mode = config, mesh, quant_mode
      self.sharding = sharding or sharding_from_config(config)
      self.decoder = Qwen3_8Decoder(config, sharding=self.sharding, rngs=rngs)
      self.lm_head = _linear(
          self.decoder.emb_dim,
          self.decoder.vocab_size,
          self.sharding,
          "lm_head",
          ("embed", "vocab"),
          dtype=self.decoder.dtype,
          param_dtype=self.decoder.weight_dtype,
          rngs=rngs,
      )
      mtp_layers = int(getattr(config, "mtp_num_layers", 0))
      if mtp_layers not in (0, 1):
        raise ValueError(f"mtp_num_layers must be 0 or 1, got {mtp_layers}.")
      self.mtp = Qwen3_8MTPBlock(config, sharding=self.sharding, rngs=rngs) if mtp_layers > 0 else None
    if entered_mesh:
      end_eager_placement(self)

  def logits_from_hidden_states_for_vocab_tiling(
      self,
      hidden_states: jax.Array,
      deterministic: bool = True,
      model_mode: str | None = None,
      **kwargs: Any,
  ) -> jax.Array:
    """Projects post-mixer hidden states to logits for vocab tiling; chunk logits sharding is owned by the loss."""
    del deterministic, model_mode, kwargs
    return self.lm_head(hidden_states)

  def __call__(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      *,
      enable_dropout: bool = False,
      return_hidden_states: bool = False,
      return_aux: bool = False,
      return_mtp: bool = False,
      return_mtp_hidden_states: bool = False,
      next_tokens: jax.Array | None = None,
      **kwargs: Any,
  ) -> Any:
    """Forward pass computing language model logits and optional aux outputs.

    With `return_mtp_hidden_states=True` (requires `return_mtp` and `return_hidden_states`), the MTP
    branch skips the dense `[batch, seq, vocab]` projection and returns the block's hidden states for
    the vocabulary-tiled MTP CE instead: `(aux_dict, h_mixed, mtp_hidden_states)` under `return_aux`,
    else `(mtp_hidden_states, h_mixed)`. Project them with
    `logits_from_hidden_states_for_vocab_tiling`, since MTP shares `lm_head` with the main head.
    """
    del enable_dropout, kwargs
    if return_mtp_hidden_states and not (return_mtp and return_hidden_states):
      raise ValueError("return_mtp_hidden_states requires return_mtp=True and return_hidden_states=True.")
    # Tiled CE needs post-mixer hidden states; the dense head is applied by the caller.
    if return_mtp:
      if self.mtp is None:
        raise ValueError("MTP module not initialized.")
      reuse_emb = bool(getattr(self.config, "mtp_reuse_input_embedding", False)) and next_tokens is None
      dec_out = self.decoder(
          decoder_input_tokens,
          decoder_positions,
          decoder_segment_ids,
          return_aux=return_aux,
          return_pre_mixer=True,
          return_tok_emb=reuse_emb,
      )
      h_mixed, h_4stream = dec_out[0], dec_out[1]
      aux_list = dec_out[2] if return_aux else []
      if reuse_emb:
        tok_emb = dec_out[3] if return_aux else dec_out[2]
        next_tok_emb = jnp.pad(tok_emb[:, 1:, :], ((0, 0), (0, 1), (0, 0)))
        if decoder_segment_ids is not None:
          same_seg = (decoder_segment_ids != 0) & (
              decoder_segment_ids == jnp.pad(decoder_segment_ids[:, 1:], ((0, 0), (0, 1)))
          )
          next_tok_emb = jnp.where(same_seg[..., None], next_tok_emb, jnp.zeros((), dtype=next_tok_emb.dtype))
        next_tok_emb = shard_batch(pin_hidden_minor_layout(next_tok_emb), self.sharding, "next_token_embeds")
      else:
        if next_tokens is not None:
          next_tok = next_tokens
        else:
          next_tok = jnp.pad(decoder_input_tokens[:, 1:], ((0, 0), (0, 1)))
          if decoder_segment_ids is not None:
            same_seg = (decoder_segment_ids != 0) & (
                decoder_segment_ids == jnp.pad(decoder_segment_ids[:, 1:], ((0, 0), (0, 1)))
            )
            next_tok = jnp.where(same_seg, next_tok, 0)
        next_tok_emb = shard_batch(
            pin_hidden_minor_layout(self.decoder.token_embedder(next_tok)), self.sharding, "next_token_embeds"
        )
      pos, cmask = _positions_and_conv_mask(decoder_input_tokens, decoder_positions, decoder_segment_ids)
      mtp_out = self.mtp(
          h_4stream,
          next_tok_emb,
          positions=pos,
          conv_mask=cmask,
          segment_ids=decoder_segment_ids,
          return_aux=return_aux,
      )
      mtp_h, mtp_aux = mtp_out if return_aux else (mtp_out, None)
      if return_mtp_hidden_states:
        # The tiled CE applies `lm_head` outside the model, so the dense projection is skipped.
        if return_aux:
          return {"layer_aux": aux_list, "mtp_aux": mtp_aux}, h_mixed, mtp_h
        return mtp_h, h_mixed
      mtp_logits = shard_batch(self.lm_head(mtp_h), self.sharding, "mtp_logits")
      aux_dict = {"layer_aux": aux_list, "mtp_aux": mtp_aux, "mtp_logits": mtp_logits} if return_aux else None
      if return_hidden_states:
        return (aux_dict, h_mixed) if return_aux else (mtp_logits, h_mixed)
      logits = shard_batch(self.lm_head(h_mixed), self.sharding, "logits")
      return (logits, aux_dict) if return_aux else (logits, mtp_logits)

    out = self.decoder(decoder_input_tokens, decoder_positions, decoder_segment_ids, return_aux=return_aux)
    hidden_states = out[0] if return_aux else out
    if return_hidden_states:
      return (out[1], hidden_states) if return_aux else hidden_states
    logits = shard_batch(self.lm_head(hidden_states), self.sharding, "logits")
    return (logits, out[1]) if return_aux else logits


def create_qwen3_8_flash_next_model(
    config: Any,
    mesh: Any = None,
    *,
    rngs: nnx.Rngs | None = None,
    quant_mode_str: str = "train",
    sharding: Sharding | None = None,
    **_: Any,
) -> Qwen3_8FlashNextModel:
  """Factory function creating a Qwen3_8FlashNextModel instance."""
  return Qwen3_8FlashNextModel(
      config=config,
      mesh=mesh,
      quant_mode=quant_mode_str,
      sharding=sharding or sharding_from_config(config),
      rngs=rngs or nnx.Rngs(params=0),
  )
