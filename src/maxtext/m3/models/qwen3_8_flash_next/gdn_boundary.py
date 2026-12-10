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

"""Packed-sequence boundary masks for the m3 Qwen3.8-Flash-Next GDN.

Masks carry a singleton head axis so they broadcast over the m3 kernel layout.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

from maxtext.kernels.attention import gdn_packing


def canonicalize_segment_ids(segment_ids: jax.Array) -> jax.Array:
  """Relabels raw 1-indexed doc IDs, keeping 0 as padding."""
  return gdn_packing.canonicalize_segment_ids(segment_ids)


def encode_segment_ids(segment_ids: jax.Array, init_seg: jax.Array | None = None) -> jax.Array:
  """Encodes canonical IDs as +doc for valid and -last-active-doc for padding."""
  return gdn_packing.encode_segment_ids(segment_ids, init_seg=init_seg)


def segmented_causal_depthwise_conv1d(
    qkv: jax.Array,
    conv_weight: jax.Array,
    segment_ids: jax.Array,
    kernel_size: int,
    dtype: Any | None = None,
    boundary_elementwise: bool = False,
) -> jax.Array:
  """Causal depthwise Conv1D with per-tap same-document masking; `gdn_packing` canonicalizes raw IDs."""
  return gdn_packing.segmented_causal_depthwise_conv1d(
      qkv=qkv,
      conv_weight=conv_weight,
      conv_bias=None,
      segment_ids=segment_ids,
      kernel_size=kernel_size,
      dtype=dtype,
      boundary_elementwise=boundary_elementwise,
  )


def segmented_causal_depthwise_conv1d_shift(
    qkv: jax.Array,
    conv_weight: jax.Array,
    segment_ids: jax.Array,
    kernel_size: int,
    dtype: Any | None = None,
) -> jax.Array:
  """Same result as `segmented_causal_depthwise_conv1d`, as kernel_size shifted multiply-adds (one fusion).

  Output t sums w[K-1-lag] * x[t-lag] over the lags whose token is in t's canonical document; padding tokens
  (id <= 0) contribute nothing and output 0. float32 accumulation, like the HIGHEST-precision reference.
  """
  b, s, _ = qkv.shape
  seg = canonicalize_segment_ids(jnp.broadcast_to(segment_ids, (b, s)))
  valid = seg > 0
  w = conv_weight.reshape(kernel_size, -1).astype(jnp.float32)
  x = jnp.where(valid[:, :, None], qkv, jnp.zeros((), qkv.dtype)).astype(jnp.float32)
  acc = x * w[kernel_size - 1]
  for lag in range(1, min(kernel_size, s)):
    x_lag = jnp.pad(x[:, : s - lag], ((0, 0), (lag, 0), (0, 0)))
    seg_lag = jnp.pad(seg[:, : s - lag], ((0, 0), (lag, 0)))
    same = (seg_lag == seg) & valid
    acc = acc + jnp.where(same[:, :, None], x_lag, 0.0) * w[kernel_size - 1 - lag]
  acc = jnp.where(valid[:, :, None], acc, 0.0)
  return acc.astype(dtype if dtype is not None else qkv.dtype)


def segmented_causal_dilated_depthwise_conv1d(
    qkv: jax.Array,
    conv_weight: jax.Array,
    segment_ids: jax.Array,
    kernel_size: int,
    dilation: int,
    dtype: Any | None = None,
) -> jax.Array:
  """Dilated causal depthwise Conv1D matching `nnx.Conv(padding="VALID")` tap positions.

  A tap survives only within the same canonical document; padding is 0.
  """
  b, s, _ = qkv.shape
  halo_len = (kernel_size - 1) * dilation
  seg_2d = jnp.broadcast_to(segment_ids, (b, s))
  seg_pos = canonicalize_segment_ids(seg_2d)
  conv_input = jnp.pad(qkv, ((0, 0), (halo_len, 0), (0, 0)))
  full_seg = jnp.pad(seg_pos, ((0, 0), (halo_len, 0)))
  conv_input_masked = jnp.where((full_seg > 0)[:, :, None], conv_input, 0.0)
  tap_idx = jnp.arange(s)[None, :] + jnp.arange(kernel_size)[:, None] * dilation
  taps = jax.vmap(lambda x: x[tap_idx])(conv_input_masked).transpose(0, 2, 1, 3).astype(jnp.float32)
  tap_seg = jax.vmap(lambda x: x[tap_idx])(full_seg).transpose(0, 2, 1)
  same_doc = (tap_seg == seg_pos[:, :, None]) & (seg_pos > 0)[:, :, None]
  weight = conv_weight[:, 0, :].astype(jnp.float32)
  out = jnp.einsum("bskc,kc->bsc", jnp.where(same_doc[..., None], taps, 0.0), weight, precision=jax.lax.Precision.HIGHEST)
  out = jnp.where((seg_pos > 0)[:, :, None], out, 0.0)
  return out.astype(dtype if dtype is not None else qkv.dtype)


@dataclasses.dataclass(frozen=True)
class ChunkBoundaryMasks:
  """Segment-local decay and state-carry masks for one chunked GDN pass."""

  g_cumsum: jax.Array  # (b, h, n, c) segment-local cumulative decay
  decay_mask: jax.Array  # (b, h, n, c, c) exp(g_i - g_j) on same-doc causal entries
  m_in: jax.Array  # (b, 1, n, c) previous state continues into position
  m_out: jax.Array  # (b, 1, n, c) position updates the chunk-end state
  m_keep: jax.Array  # (b, 1, n, 1) previous state survives the chunk
  valid_c: jax.Array  # (b, 1, n, c) bool valid token


def prepare_chunk_masks(
    segment_ids: jax.Array,
    g_c: jax.Array,
    *,
    chunk_size: int,
    initial_state: jax.Array | None = None,
    init_seg: jax.Array | None = None,
) -> ChunkBoundaryMasks:
  """Builds m_in/m_out/m_keep masks for the m3 chunk kernel.

  `init_seg` (or `initial_state`) continues the first document; tail padding stays negative.
  """
  b, _, num_chunks, c = g_c.shape
  if c != chunk_size:
    raise ValueError(f"Expected chunked g with chunk_size={chunk_size}, got {c}.")
  seg_2d = jnp.broadcast_to(segment_ids, (b, num_chunks * c))
  if init_seg is None:
    seg_2d = canonicalize_segment_ids(seg_2d)
    if initial_state is not None:
      init_seg = jnp.ones((b,), dtype=jnp.float32)
  s_enc = encode_segment_ids(seg_2d, init_seg=init_seg)
  seg_c = s_enc.reshape(b, 1, num_chunks, c)
  valid_c = seg_c > 0.5
  active_c = jnp.abs(seg_c)
  active_last = active_c[..., -1:]
  if init_seg is not None:
    init_active = jnp.abs(init_seg.astype(jnp.float32).reshape(b, 1, 1))
  else:
    init_active = jnp.zeros((b, 1, 1), dtype=jnp.float32)
  seg_prev = jnp.concatenate([init_active, active_c[..., -1][..., :-1]], axis=-1)[..., None]

  same_active = (jnp.abs(active_c[..., :, None] - active_c[..., None, :]) < 0.5) & (active_c[..., :, None] > 0.5)
  mask_cumsum = jnp.tril(jnp.ones((c, c), dtype=jnp.float32)) * same_active.astype(jnp.float32)
  g_cumsum = jnp.matmul(
      mask_cumsum, jnp.expand_dims(jnp.where(valid_c, g_c, 0.0), -1), precision=jax.lax.Precision.HIGHEST
  ).squeeze(-1)
  same_valid = (jnp.abs(seg_c[..., :, None] - seg_c[..., None, :]) < 0.5) & valid_c[..., :, None]
  mask_causal = jnp.tril(jnp.ones((c, c), dtype=jnp.bool_)) & same_valid
  g_diff = jnp.expand_dims(g_cumsum, -1) - jnp.expand_dims(g_cumsum, -2)
  g_diff = jnp.where(mask_causal, jnp.tril(g_diff), -1e30)
  decay_mask = jnp.exp(g_diff)
  m_in = ((jnp.abs(seg_c - seg_prev) < 0.5) & (seg_prev > 0.5)).astype(jnp.float32)
  m_out = ((jnp.abs(seg_c - active_last) < 0.5) & (active_last > 0.5)).astype(jnp.float32)
  m_keep = ((jnp.abs(active_last - seg_prev) < 0.5) & (seg_prev > 0.5)).astype(jnp.float32)
  return ChunkBoundaryMasks(g_cumsum, decay_mask, m_in, m_out, m_keep, valid_c)


def prepare_recurrent_masks(
    segment_ids: jax.Array,
    g: jax.Array,
    *,
    initial_state: jax.Array | None = None,
    init_seg: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Returns (keep, valid) masks; `keep` resets state on doc change, `valid` zeros padding outputs."""
  b, h, s = g.shape
  seg_2d = jnp.broadcast_to(segment_ids, (b, s))
  if init_seg is None:
    seg_2d = canonicalize_segment_ids(seg_2d)
    if initial_state is not None:
      init_seg = jnp.ones((b,), dtype=jnp.float32)
  s_enc = encode_segment_ids(seg_2d, init_seg=init_seg)
  init_active = (
      jnp.abs(init_seg.astype(jnp.float32).reshape(b, 1))
      if init_seg is not None
      else jnp.zeros((b, 1), dtype=jnp.float32)
  )
  active = jnp.abs(s_enc)
  keep = ((jnp.abs(active - init_active) < 0.5) & (init_active > 0.5)).astype(jnp.float32)
  valid = (s_enc > 0.5).astype(jnp.float32)
  return jnp.broadcast_to(keep[:, None, :], (b, h, s)), jnp.broadcast_to(valid[:, None, :], (b, h, s))
