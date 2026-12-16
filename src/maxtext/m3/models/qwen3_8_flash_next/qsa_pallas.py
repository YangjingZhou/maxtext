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

"""Pallas Mosaic TPU7x (Ironwood) kernels for Qwen3.8 QSA block-sparse FlashAttention.

Hardware-aligned design for TPU7x (per TensorCore / JAX device: 256x256 MXU,
1153.5 TFLOP/s BF16, 64 MiB VMEM, 94.74 GiB HBM3e @ 3.69 TB/s):

1. **256x256 MXU saturation via GQA head-stacking**:
   Qwen3.8 QSA has `H_q=24, H_kv=2` (`G=12`) and `D=256`. Stacking `g_chunk`
   query heads (e.g. `g_chunk=4` at `b_q=128` -> `M=512 = 2x256`, `b_kv=256`)
   feeds full `512x256 @ 256x256` tiles into the weight-stationary 256x256 MXU,
   amortizing K/V systolic-array loads and enabling MXU/VPU software pipelining
   across the `G // g_chunk = 3` head chunks inside each KV tile.

2. **VMEM-resident K/V/dK/dV + Single-Pass Fused Backward (S_kv <= 8192)**:
   Because `H_kv=2`, a full sequence of `K, V` (bf16) + `dK, dV` (f32) for one
   `(batch, kv_head)` is only `12 MiB` at `S=4096` (`24 MiB` at `S=8192`), well
   within TPU7x's `64 MiB` VMEM. Keeping `K, V, dK_scr, dV_scr` resident in VMEM
   across the `q_tile` grid (`pl.Buffered(1)`) achieves:
   - **Single-pass backward**: computes `Q@K^T`, bitmap unpack, `exp2`, and
     `dO@V^T` ONCE (5 MXU matmuls instead of 7 in split dQ+dKV, -29% MXU, -50%
     VPU exp2/unpack), with zero inter-kernel launch barrier.
   - **32x less K/V HBM traffic** and single-shot `dK/dV` HBM writeback.
   - **DMA-compute overlap (TPU PDL)**: double-buffering `Q, O, dO, gate, dQ,
     q_bitmap` across the `num_q_tiles` grid overlaps tile `q_i-1` HBM writeback
     and tile `q_i+1` HBM prefetch with tile `q_i` MXU/VPU execution.
   - Automatic fallback to split `dQ` + `dKV` Pallas kernels when `S_kv` exceeds
     the VMEM residency threshold (e.g. `S > 8192`).

3. **Fused Output Gate Epilogue/Prologue & In-Kernel `delta`**:
   Optionally fuses `out = attn_out * sigmoid(gate)` into the forward epilogue
   and `(d_attn, d_gate, delta)` into the backward prologue inside VMEM, saving
   two full `[B, S, 6144]` HBM read/write passes and separate kernel launches.

4. **Strict TPU Mosaic (8 sublanes x 128 lanes) alignment**:
   Zero minor-axis sub-lane slicing and zero dynamic slicing on sublane/lane
   axes (`num_kv_tiles` is a leading non-minor axis on VMEM-resident buffers).
"""

import functools
import math
from typing import Any

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core.sharding import Sharding
from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as bsa

LANES = 128
SUBLANES = 8
_NEG_INF = -1e30
_LOG2E = 1.4426950408889634
# TPU7x has 64 MiB VMEM per TensorCore; reserve <= 28 MiB for resident K/V/dK/dV
# (at S=4096, D=256 bf16: K+V=4 MiB, dK+dV=8 MiB -> 12 MiB; at S=8192 -> 24 MiB).
_MAX_RESIDENT_KV_BYTES = 28 * 1024 * 1024


def _round_up(a: int, b: int) -> int:
  return (a + b - 1) // b * b


def _pick_g_chunk(g_heads: int, b_q: int, *, target_m: int = 512) -> int:
  """Picks the largest divisor `g_chunk` of `g_heads` with `g_chunk * b_q <= target_m`."""
  best = 1
  for cand in range(1, g_heads + 1):
    if g_heads % cand == 0 and cand * b_q <= target_m:
      best = cand
  return best


def _expand_bits_x4(words: jax.Array) -> jax.Array:
  """Expands each bit of uint32 `words` (..., W) into 4 consecutive bits -> (..., 4 * W)."""
  b0 = words & jnp.uint32(0xFF)
  b1 = (words >> jnp.uint32(8)) & jnp.uint32(0xFF)
  b2 = (words >> jnp.uint32(16)) & jnp.uint32(0xFF)
  b3 = (words >> jnp.uint32(24)) & jnp.uint32(0xFF)
  stacked = jnp.stack([b0, b1, b2, b3], axis=-1)
  x = (stacked | (stacked << jnp.uint32(12))) & jnp.uint32(0x000F000F)
  x = (x | (x << jnp.uint32(6))) & jnp.uint32(0x03030303)
  x = (x | (x << jnp.uint32(3))) & jnp.uint32(0x11111111)
  x = x | (x << jnp.uint32(1)) | (x << jnp.uint32(2)) | (x << jnp.uint32(3))
  return x.reshape(*words.shape[:-1], words.shape[-1] * 4)


def _expand_bits_general(words: jax.Array, compress_ratio: int, num_tok_words: int) -> jax.Array:
  """General bit repetition by `compress_ratio` from block words (..., W_blk) -> token words (..., num_tok_words)."""
  if compress_ratio == 4:
    expanded = _expand_bits_x4(words)
    if expanded.shape[-1] >= num_tok_words:
      return expanded[..., :num_tok_words]
    return jnp.pad(expanded, [(0, 0)] * (expanded.ndim - 1) + [(0, num_tok_words - expanded.shape[-1])])
  if compress_ratio == 1:
    if words.shape[-1] >= num_tok_words:
      return words[..., :num_tok_words]
    return jnp.pad(words, [(0, 0)] * (words.ndim - 1) + [(0, num_tok_words - words.shape[-1])])

  tok_pos = jnp.arange(num_tok_words * 32, dtype=jnp.int32).reshape(num_tok_words, 32)
  blk_idx = tok_pos // compress_ratio
  blk_word = jnp.clip(blk_idx >> 5, 0, words.shape[-1] - 1)
  blk_bit = (blk_idx & 31).astype(jnp.uint32)
  in_range = (blk_idx >> 5) < words.shape[-1]
  gathered = jnp.take(words, blk_word, axis=-1)
  bits = jnp.where(in_range, (gathered >> blk_bit) & jnp.uint32(1), jnp.uint32(0))
  shifts = jnp.arange(32, dtype=jnp.uint32)
  return jnp.bitwise_or.reduce(bits << shifts, axis=-1)


def _shift_bitvector_left(bits: jax.Array, shift: jax.Array) -> jax.Array:
  """Shifts a multi-word bitvector `bits` (B, S_q, W) toward higher bit indices by `shift` (B, S_q) >= 0."""
  w = bits.shape[-1]
  word_shift = shift >> 5
  bit_shift = (shift & 31).astype(jnp.uint32)

  w_iota = jnp.arange(w, dtype=jnp.int32)[None, None, :]
  src_lo = w_iota - word_shift[:, :, None]
  valid_lo = (src_lo >= 0) & (src_lo < w)
  val_lo = jnp.take_along_axis(bits, jnp.clip(src_lo, 0, w - 1), axis=-1)
  lo_part = jnp.where(valid_lo, val_lo << bit_shift[:, :, None], jnp.uint32(0))

  src_hi = src_lo - 1
  has_hi = bit_shift[:, :, None] > jnp.uint32(0)
  valid_hi = has_hi & (src_hi >= 0) & (src_hi < w)
  val_hi = jnp.take_along_axis(bits, jnp.clip(src_hi, 0, w - 1), axis=-1)
  hi_shift = jnp.where(has_hi, jnp.uint32(32) - bit_shift[:, :, None], jnp.uint32(0))
  hi_part = jnp.where(valid_hi, val_hi >> hi_shift, jnp.uint32(0))
  return lo_part | hi_part


def _transpose_32x32_bits(x: jax.Array) -> jax.Array:
  """Transposes 32x32 bit matrices: bit k of x[..., p, w] -> bit p of out[..., k, w]."""
  lead = x.shape[:-2]
  w = x.shape[-1]
  for step, mask in (
      (16, jnp.uint32(0x0000FFFF)),
      (8, jnp.uint32(0x00FF00FF)),
      (4, jnp.uint32(0x0F0F0F0F)),
      (2, jnp.uint32(0x33333333)),
      (1, jnp.uint32(0x55555555)),
  ):
    y = x.reshape(*lead, 32 // (2 * step), 2, step, w)
    lo = y[..., 0, :, :]
    hi = y[..., 1, :, :]
    t = ((lo >> jnp.uint32(step)) ^ hi) & mask
    hi_new = hi ^ t
    lo_new = lo ^ (t << jnp.uint32(step))
    x = jnp.stack([lo_new, hi_new], axis=-3).reshape(*lead, 32, w)
  return x


def build_qsa_token_bitmap(
    packed_block_mask: jax.Array,
    doc_start_q: jax.Array | None,
    *,
    compress_ratio: int,
    s_kv_pad: int,
    b_q: int,
    b_kv: int,
    q_tile_offset: jax.Array | int = 0,
    unpacked: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Builds Q-packed token bitmap `(B, num_q_tiles, 8, s_kv_pad)` and `tile_nonempty (B, num_q_tiles, num_kv_tiles)`."""
  if b_q < SUBLANES or b_q > 32 * SUBLANES or b_q % SUBLANES != 0:
    raise ValueError(f"Expected 8 <= b_q <= 256 and b_q % 8 == 0, got b_q={b_q}.")
  if s_kv_pad % 32 != 0 or s_kv_pad % b_kv != 0:
    raise ValueError(f"Expected s_kv_pad ({s_kv_pad}) divisible by 32 and b_kv ({b_kv}).")

  b_loc, s_q_pad, _ = packed_block_mask.shape
  num_q_tiles = s_q_pad // b_q
  num_kv_tiles = s_kv_pad // b_kv
  num_tok_words = s_kv_pad // 32
  q_bits = b_q // SUBLANES

  local_tok_bits = _expand_bits_general(packed_block_mask, compress_ratio, num_tok_words)
  kv_bits = local_tok_bits if (unpacked or doc_start_q is None) else _shift_bitvector_left(local_tok_bits, doc_start_q)

  x = kv_bits.reshape(b_loc, num_q_tiles, q_bits, SUBLANES, num_tok_words).transpose(0, 1, 3, 2, 4)
  if q_bits < 32:
    x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, 32 - q_bits), (0, 0)))
  xt = _transpose_32x32_bits(x)
  q_bitmap = xt.swapaxes(-1, -2).reshape(b_loc, num_q_tiles, SUBLANES, s_kv_pad)

  tile_has_bits = (
      jnp.bitwise_or.reduce(
          q_bitmap.reshape(b_loc, num_q_tiles, SUBLANES, num_kv_tiles, b_kv),
          axis=(2, 4),
      )
      != jnp.uint32(0)
  )
  q_t = (jnp.arange(num_q_tiles, dtype=jnp.int32) + jnp.asarray(q_tile_offset, dtype=jnp.int32))[:, None]
  kv_t = jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, :]
  q_start = q_t * b_q
  q_end = q_start + (b_q - 1)
  k_start = kv_t * b_kv
  k_end = k_start + (b_kv - 1)
  causal_tile = k_start <= q_end
  tail_overlap = k_end >= (q_start - (compress_ratio - 1))
  tile_nonempty = (causal_tile[None, :, :] & (tile_has_bits | tail_overlap[None, :, :])).astype(jnp.int32)
  return q_bitmap, tile_nonempty


def _build_next_active_index(active: jax.Array) -> jax.Array:
  """Points each inactive slot to the next active slot so Pallas skips DMA on inactive runs."""
  n = active.shape[-1]
  idx = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), active.shape)
  sentinel = jnp.int32(n)
  masked = jnp.where(active != 0, idx, sentinel)
  rev_min = jax.lax.associative_scan(jnp.minimum, masked[..., ::-1], axis=-1)[..., ::-1]
  last_active = jnp.max(jnp.where(active != 0, idx, jnp.int32(0)), axis=-1, keepdims=True)
  return jnp.where(rev_min < sentinel, rev_min, last_active).astype(jnp.int32)


def _unpack_q_bitmap(bm_u32: jax.Array, *, b_q: int) -> jax.Array:
  """Unpacks `(8, b_kv)` uint32 bitmap into `(b_q, b_kv)` bool with zero cross-lane shuffles."""
  q_bits = b_q // SUBLANES
  slices = [((bm_u32 >> jnp.uint32(p)) & jnp.uint32(1)) != jnp.uint32(0) for p in range(q_bits)]
  return jnp.concatenate(slices, axis=0)


def _tile_row_lanes(row_vec: jax.Array, width: int) -> jax.Array:
  """Expands a `(rows, lane_width)` replicated-lane array to `(rows, width)` without sub-lane slicing."""
  lw = row_vec.shape[1]
  if width == lw:
    return row_vec
  if width % lw == 0:
    return jnp.tile(row_vec, (1, width // lw))
  if lw > width:
    return row_vec[:, :width]
  return jnp.broadcast_to(row_vec[:, :1], (row_vec.shape[0], width))


def _compute_tile_mask(
    bm_u32: jax.Array,
    seg_q_tile: jax.Array | None,
    tail_q_tile: jax.Array | None,
    seg_k_tile: jax.Array | None,
    lpos_k_tile: jax.Array | None,
    q_tile_global: jax.Array,
    kv_tile_idx: jax.Array,
    *,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    unpacked: bool,
) -> jax.Array:
  """Reconstructs `(b_q, b_kv)` boolean validity mask in VMEM with strict (8, 128) alignment."""
  is_selected = _unpack_q_bitmap(bm_u32, b_q=b_q)
  q_idx = q_tile_global * b_q + jax.lax.broadcasted_iota(jnp.int32, (b_q, b_kv), 0)
  k_idx = kv_tile_idx * b_kv + jax.lax.broadcasted_iota(jnp.int32, (b_q, b_kv), 1)
  causal = k_idx <= q_idx
  if unpacked:
    tail_start = ((q_idx + 1) // compress_ratio) * compress_ratio
    in_tail = k_idx >= tail_start
    return causal & (is_selected | in_tail)

  assert seg_q_tile is not None and tail_q_tile is not None and seg_k_tile is not None and lpos_k_tile is not None
  seg_q = _tile_row_lanes(seg_q_tile, b_kv)
  tail_q = _tile_row_lanes(tail_q_tile, b_kv)
  seg_k = jnp.broadcast_to(seg_k_tile[:1, :], (b_q, b_kv))
  lpos_k = jnp.broadcast_to(lpos_k_tile[:1, :], (b_q, b_kv))
  same_doc = (seg_q == seg_k) & (seg_q != 0)
  in_tail = lpos_k >= tail_q
  return same_doc & causal & (is_selected | in_tail)


def _dot(a: jax.Array, b: jax.Array, ca: int, cb: int, precision: Any) -> jax.Array:
  return jax.lax.dot_general(
      a,
      b,
      (((ca,), (cb,)), ((), ())),
      precision=precision,
      preferred_element_type=jnp.float32,
  )


def _single_buffered_spec(block_shape, index_map, *, interpret: bool) -> pl.BlockSpec:
  if interpret:
    return pl.BlockSpec(block_shape, index_map)
  return pl.BlockSpec(block_shape, index_map, pipeline_mode=pl.Buffered(1))


# =================================================================================================
# TPU7x VMEM-resident Forward Kernel (K, V resident per (b, h_kv); Q/O/gate double-buffered over q_i)
# =================================================================================================


def _build_active_kv_list(tile_nonempty: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Builds compact SMEM active-KV tile indices and counts per `(b, q_tile)`."""
  num_kv_tiles = tile_nonempty.shape[-1]
  mask = tile_nonempty != 0
  active_cnt = jnp.sum(mask, axis=-1).astype(jnp.int32)
  kv_idx = jnp.broadcast_to(jnp.arange(num_kv_tiles, dtype=jnp.int32)[None, None, :], tile_nonempty.shape)
  sorted_keys = jnp.sort(jnp.where(mask, kv_idx, num_kv_tiles + kv_idx), axis=-1)
  active_idx = jnp.where(sorted_keys < num_kv_tiles, sorted_keys, 0).astype(jnp.int32)
  return active_idx, active_cnt


def _qsa_fwd_resident_kernel(
    active_kv_idx_ref,
    active_kv_cnt_ref,
    q_tile_off_ref,
    q_ref,        # (num_g_chunks, g_chunk * b_q, d)
    k_full_ref,   # (num_kv_tiles, b_kv, d)
    v_full_ref,   # (num_kv_tiles, b_kv, d)
    bm_row_ref,   # (num_kv_tiles, 8, b_kv)
    gate_ref,     # (num_g_chunks, g_chunk * b_q, d) or None
    seg_q_ref,    # (b_q, lane_width) or None
    tail_q_ref,   # (b_q, lane_width) or None
    seg_k_ref,    # (num_kv_tiles, 8, b_kv) or None
    lpos_k_ref,   # (num_kv_tiles, 8, b_kv) or None
    out_ref,      # (num_g_chunks, g_chunk * b_q, d)  (gated if fused, else attn_out)
    lse_ref,      # (num_g_chunks, g_chunk * b_q, lane_width)
    o_scr,        # (num_g_chunks, g_chunk * b_q, d) f32
    m_scr,        # (num_g_chunks, g_chunk * b_q, lane_width) f32
    l_scr,        # (num_g_chunks, g_chunk * b_q, lane_width) f32
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  del num_kv_tiles
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  q_tile_global = q_i + q_tile_off_ref[0]
  m_rows = g_chunk * b_q
  d = q_ref.shape[-1]

  o_scr[...] = jnp.zeros_like(o_scr)
  m_scr[...] = jnp.full(m_scr.shape, _NEG_INF, dtype=jnp.float32)
  l_scr[...] = jnp.zeros_like(l_scr)

  seg_q_val = None if unpacked else seg_q_ref[...]
  tail_q_val = None if unpacked else tail_q_ref[...]

  def _kv_body(pos, _):
    kv_i = active_kv_idx_ref[b_i, q_i, pos]
    valid_mask = _compute_tile_mask(
        bm_row_ref[kv_i],
        seg_q_val,
        tail_q_val,
        None if unpacked else seg_k_ref[kv_i],
        None if unpacked else lpos_k_ref[kv_i],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_full_ref[kv_i]
    v_tile = v_full_ref[kv_i]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      scores = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores = jnp.where(mask_c, scores, _NEG_INF)
      m_prev = m_scr[c_i]
      l_prev = l_scr[c_i]
      m_ij = jnp.broadcast_to(jnp.max(scores, axis=-1, keepdims=True), (m_rows, lane_width))
      m_new = jnp.maximum(m_prev, m_ij)
      alpha = jnp.exp2(m_prev - m_new)
      m_new_kv = _tile_row_lanes(m_new, b_kv)
      p = jnp.exp2(jnp.where(mask_c, scores - m_new_kv, _NEG_INF))
      p_sum = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (m_rows, lane_width))
      l_new = l_prev * alpha + p_sum
      pv = _dot(p.astype(v_tile.dtype), v_tile, 1, 0, prec)
      o_scr[c_i] = o_scr[c_i] * _tile_row_lanes(alpha, d) + pv
      m_scr[c_i] = m_new
      l_scr[c_i] = l_new
    return None

  jax.lax.fori_loop(0, active_kv_cnt_ref[b_i, q_i], _kv_body, None)

  for c_i in range(num_g_chunks):
    l_fin = jnp.maximum(l_scr[c_i], 1e-12)
    attn_c = (o_scr[c_i] / _tile_row_lanes(l_fin, d)).astype(out_ref.dtype)
    lse_ref[c_i] = m_scr[c_i] + jnp.log2(l_fin)
    if fuse_gate:
      g_val = gate_ref[c_i].astype(jnp.float32)
      out_ref[c_i] = (attn_c.astype(jnp.float32) * jax.nn.sigmoid(g_val)).astype(out_ref.dtype)
    else:
      out_ref[c_i] = attn_c


# =================================================================================================
# TPU7x Single-Pass Fused Backward Kernel (K, V, dK, dV resident in VMEM; 5 MXU matmuls instead of 7)
# =================================================================================================


def _qsa_bwd_fused_resident_kernel(
    active_kv_idx_ref,
    active_kv_cnt_ref,
    q_tile_off_ref,
    q_ref,         # (num_g_chunks, m_rows, d)
    out_ref,       # (num_g_chunks, m_rows, d) gated out if fuse_gate else raw attn_out
    do_ref,        # (num_g_chunks, m_rows, d) d_gated if fuse_gate else d_attn
    gate_ref,      # (num_g_chunks, m_rows, d) or None
    k_full_ref,    # (num_kv_tiles, b_kv, d)
    v_full_ref,    # (num_kv_tiles, b_kv, d)
    lse_ref,       # (num_g_chunks, m_rows, lane_width)
    bm_row_ref,    # (num_kv_tiles, 8, b_kv)
    seg_q_ref,     # (b_q, lane_width) or None
    tail_q_ref,    # (b_q, lane_width) or None
    seg_k_ref,     # (num_kv_tiles, 8, b_kv) or None
    lpos_k_ref,    # (num_kv_tiles, 8, b_kv) or None
    dq_ref,        # (num_g_chunks, m_rows, d)
    dk_ref,        # (num_kv_tiles, b_kv, d) f32 (Buffered(1) in-place accumulator; no duplicate dk_scr!)
    dv_ref,        # (num_kv_tiles, b_kv, d) f32 (Buffered(1) in-place accumulator; no duplicate dv_scr!)
    dgate_ref,     # (num_g_chunks, m_rows, d) or None
    dq_scr,        # (num_g_chunks, m_rows, d) f32
    do_scr,        # (num_g_chunks, m_rows, d) act_dtype
    delta_scr,     # (num_g_chunks, m_rows, lane_width) f32
    *,
    num_q_tiles: int,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  q_tile_global = q_i + q_tile_off_ref[0]
  m_rows = g_chunk * b_q
  d_dim = k_full_ref.shape[-1]

  @pl.when(q_i == 0)
  def _init_dkv():
    z_kv = jnp.zeros((b_kv, d_dim), dtype=dk_ref.dtype)
    for kv_j in range(num_kv_tiles):
      dk_ref[kv_j] = z_kv
      dv_ref[kv_j] = z_kv

  z_q = jnp.zeros((m_rows, d_dim), dtype=dq_scr.dtype)
  for c_i in range(num_g_chunks):
    dq_scr[c_i] = z_q

  # Fused prologue: out_c = attn * s_g when fuse_gate, so:
  #   delta = sum(attn * (dgated * s_g)) == sum(out_c * dgated)
  #   dgate = dgated * attn * s_g * (1 - s_g) == dgated * out_c * (1 - s_g)
  for c_i in range(num_g_chunks):
    out_c = out_ref[c_i].astype(jnp.float32)
    if fuse_gate:
      dgated_c = do_ref[c_i].astype(jnp.float32)
      s_g = jax.nn.sigmoid(gate_ref[c_i].astype(jnp.float32))
      do_c_f32 = dgated_c * s_g
      dgate_ref[c_i] = (dgated_c * out_c * (1.0 - s_g)).astype(dgate_ref.dtype)
      do_scr[c_i] = do_c_f32.astype(do_scr.dtype)
      delta_c = jnp.sum(out_c * dgated_c, axis=-1, keepdims=True)
    else:
      do_c_f32 = do_ref[c_i].astype(jnp.float32)
      do_scr[c_i] = do_ref[c_i]
      delta_c = jnp.sum(out_c * do_c_f32, axis=-1, keepdims=True)
    delta_scr[c_i] = jnp.broadcast_to(delta_c, (m_rows, lane_width))

  seg_q_val = None if unpacked else seg_q_ref[...]
  tail_q_val = None if unpacked else tail_q_ref[...]

  def _kv_body(pos, _):
    kv_i = active_kv_idx_ref[b_i, q_i, pos]
    valid_mask = _compute_tile_mask(
        bm_row_ref[kv_i],
        seg_q_val,
        tail_q_val,
        None if unpacked else seg_k_ref[kv_i],
        None if unpacked else lpos_k_ref[kv_i],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_full_ref[kv_i]
    v_tile = v_full_ref[kv_i]
    dk_tile = dk_ref[kv_i]
    dv_tile = dv_ref[kv_i]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_scr[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      lse_kv = _tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = _tile_row_lanes(delta_scr[c_i], b_kv)
      p = jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF))
      dv_tile = dv_tile + _dot(p.astype(do_c.dtype), do_c, 0, 0, prec)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds_cast = (p * (dp - delta_kv)).astype(q_c.dtype)
      dq_scr[c_i] = dq_scr[c_i] + _dot(ds_cast, k_tile, 1, 0, prec)
      dk_tile = dk_tile + _dot(ds_cast, q_c, 0, 0, prec)
    dk_ref[kv_i] = dk_tile
    dv_ref[kv_i] = dv_tile
    return None

  jax.lax.fori_loop(0, active_kv_cnt_ref[b_i, q_i], _kv_body, None)

  # Hoisted power-of-2 scale (1/sqrt(256)=2^-4): bit-exact outside inner KV loop.
  for c_i in range(num_g_chunks):
    dq_ref[c_i] = (dq_scr[c_i] * scale).astype(dq_ref.dtype)

  @pl.when(q_i == num_q_tiles - 1)
  def _finalize_dk():
    for kv_j in range(num_kv_tiles):
      dk_ref[kv_j] = dk_ref[kv_j] * scale


# =================================================================================================
# Streaming Fallback Kernels (for ultra-long sequences where K/V/dK/dV exceed VMEM budget)
# =================================================================================================


def _qsa_fwd_streaming_kernel(
    nonempty_ref,
    next_kv_ref,
    q_tile_off_ref,
    q_ref,
    k_ref,
    v_ref,
    bm_ref,
    gate_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    out_ref,
    lse_ref,
    o_scr,
    m_scr,
    l_scr,
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale_log2: float,
    unpacked: bool,
    fuse_gate: bool,
    prec: Any,
):
  del next_kv_ref
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  kv_i = pl.program_id(3)
  m_rows = g_chunk * b_q
  d = q_ref.shape[-1]

  @pl.when(kv_i == 0)
  def _init():
    o_scr[...] = jnp.zeros_like(o_scr)
    m_scr[...] = jnp.full(m_scr.shape, _NEG_INF, dtype=jnp.float32)
    l_scr[...] = jnp.zeros_like(l_scr)

  @pl.when(nonempty_ref[b_i, q_i, kv_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = _compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      scores = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores = jnp.where(mask_c, scores, _NEG_INF)
      m_prev = m_scr[c_i]
      l_prev = l_scr[c_i]
      m_ij = jnp.broadcast_to(jnp.max(scores, axis=-1, keepdims=True), (m_rows, lane_width))
      m_new = jnp.maximum(m_prev, m_ij)
      alpha = jnp.exp2(m_prev - m_new)
      m_new_kv = _tile_row_lanes(m_new, b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores - m_new_kv, _NEG_INF)), 0.0)
      p_sum = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (m_rows, lane_width))
      l_new = l_prev * alpha + p_sum
      pv = _dot(p.astype(v_tile.dtype), v_tile, 1, 0, prec)
      o_scr[c_i] = o_scr[c_i] * _tile_row_lanes(alpha, d) + pv
      m_scr[c_i] = m_new
      l_scr[c_i] = l_new

  @pl.when(kv_i == num_kv_tiles - 1)
  def _finalize():
    for c_i in range(num_g_chunks):
      l_fin = jnp.maximum(l_scr[c_i], 1e-12)
      attn_c = (o_scr[c_i] / _tile_row_lanes(l_fin, d)).astype(out_ref.dtype)
      lse_ref[c_i] = m_scr[c_i] + jnp.log2(l_fin)
      if fuse_gate:
        g_val = gate_ref[c_i].astype(jnp.float32)
        out_ref[c_i] = (attn_c.astype(jnp.float32) * jax.nn.sigmoid(g_val)).astype(out_ref.dtype)
      else:
        out_ref[c_i] = attn_c


def _qsa_bwd_dq_streaming_kernel(
    nonempty_ref,
    next_kv_ref,
    q_tile_off_ref,
    q_ref,
    do_ref,
    k_ref,
    v_ref,
    lse_ref,
    delta_ref,
    bm_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    dq_ref,
    dq_scr,
    *,
    num_kv_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    prec: Any,
):
  del next_kv_ref
  b_i = pl.program_id(0)
  q_i = pl.program_id(2)
  kv_i = pl.program_id(3)

  @pl.when(kv_i == 0)
  def _init():
    dq_scr[...] = jnp.zeros_like(dq_scr)

  @pl.when(nonempty_ref[b_i, q_i, kv_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = _compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_ref[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores_log2 = jnp.where(mask_c, scores_log2, _NEG_INF)
      lse_kv = _tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = _tile_row_lanes(delta_ref[c_i], b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF)), 0.0)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds = p * (dp - delta_kv) * scale
      dq_scr[c_i] = dq_scr[c_i] + _dot(ds.astype(k_tile.dtype), k_tile, 1, 0, prec)

  @pl.when(kv_i == num_kv_tiles - 1)
  def _finalize():
    dq_ref[...] = dq_scr[...].astype(dq_ref.dtype)


def _qsa_bwd_dkv_streaming_kernel(
    nonempty_t_ref,
    next_q_ref,
    q_tile_off_ref,
    q_ref,
    do_ref,
    k_ref,
    v_ref,
    lse_ref,
    delta_ref,
    bm_ref,
    seg_q_ref,
    tail_q_ref,
    seg_k_ref,
    lpos_k_ref,
    dk_ref,
    dv_ref,
    dk_scr,
    dv_scr,
    *,
    num_q_tiles: int,
    num_g_chunks: int,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    compress_ratio: int,
    scale: float,
    scale_log2: float,
    unpacked: bool,
    prec: Any,
):
  del next_q_ref
  b_i = pl.program_id(0)
  kv_i = pl.program_id(2)
  q_i = pl.program_id(3)

  @pl.when(q_i == 0)
  def _init():
    dk_scr[...] = jnp.zeros_like(dk_scr)
    dv_scr[...] = jnp.zeros_like(dv_scr)

  @pl.when(nonempty_t_ref[b_i, kv_i, q_i] != 0)
  def _body():
    q_tile_global = q_i + q_tile_off_ref[0]
    valid_mask = _compute_tile_mask(
        bm_ref[...],
        None if unpacked else seg_q_ref[...],
        None if unpacked else tail_q_ref[...],
        None if unpacked else seg_k_ref[...],
        None if unpacked else lpos_k_ref[...],
        q_tile_global,
        kv_i,
        b_q=b_q,
        b_kv=b_kv,
        compress_ratio=compress_ratio,
        unpacked=unpacked,
    )
    mask_c = valid_mask if g_chunk == 1 else jnp.tile(valid_mask, (g_chunk, 1))
    k_tile = k_ref[...]
    v_tile = v_ref[...]
    dk_acc = dk_scr[...]
    dv_acc = dv_scr[...]
    for c_i in range(num_g_chunks):
      q_c = q_ref[c_i]
      do_c = do_ref[c_i]
      scores_log2 = _dot(q_c, k_tile, 1, 1, prec) * scale_log2
      scores_log2 = jnp.where(mask_c, scores_log2, _NEG_INF)
      lse_kv = _tile_row_lanes(lse_ref[c_i], b_kv)
      delta_kv = _tile_row_lanes(delta_ref[c_i], b_kv)
      p = jnp.where(mask_c, jnp.exp2(jnp.where(mask_c, scores_log2 - lse_kv, _NEG_INF)), 0.0)
      dv_acc = dv_acc + _dot(p.astype(do_c.dtype), do_c, 0, 0, prec)
      dp = _dot(do_c, v_tile, 1, 1, prec)
      ds = p * (dp - delta_kv) * scale
      dk_acc = dk_acc + _dot(ds.astype(q_c.dtype), q_c, 0, 0, prec)
    dk_scr[...] = dk_acc
    dv_scr[...] = dv_acc

  @pl.when(q_i == num_q_tiles - 1)
  def _finalize():
    dk_ref[...] = dk_scr[...]
    dv_ref[...] = dv_scr[...]


# =================================================================================================
# Local Launch Wrappers
# =================================================================================================


def _broadcast_q_meta(arr: jax.Array, lane_width: int) -> jax.Array:
  return jnp.broadcast_to(arr[:, :, None], (*arr.shape, lane_width))


def _broadcast_k_meta(arr: jax.Array) -> jax.Array:
  return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], SUBLANES, arr.shape[1]))


def _to_q_chunks(arr_bshd: jax.Array, *, num_q_tiles: int, b_q: int, h_kv: int, num_g_chunks: int, g_chunk: int) -> jax.Array:
  """Reshapes `(B, S_q, H_q, D)` -> `(B, H_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, D)`."""
  b_loc, _, _, d = arr_bshd.shape
  return (
      arr_bshd.reshape(b_loc, num_q_tiles, b_q, h_kv, num_g_chunks, g_chunk, d)
      .transpose(0, 3, 1, 4, 5, 2, 6)
      .reshape(b_loc, h_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, d)
  )


def _from_q_chunks(arr_chunks: jax.Array, *, b_loc: int, s_q: int, h_q: int, b_q: int, g_chunk: int) -> jax.Array:
  """Reshapes `(B, H_kv, num_q_tiles, num_g_chunks, g_chunk * b_q, D)` -> `(B, S_q, H_q, D)`."""
  _, h_kv, num_q_tiles, num_g_chunks, _, d = arr_chunks.shape
  return (
      arr_chunks.reshape(b_loc, h_kv, num_q_tiles, num_g_chunks, g_chunk, b_q, d)
      .transpose(0, 2, 5, 1, 3, 4, 6)
      .reshape(b_loc, s_q, h_q, d)
  )


def _use_resident_kv_path(s_kv: int, d: int, dtype: Any, *, resident_kv: bool | None) -> bool:
  if resident_kv is not None:
    return resident_kv
  # K (act) + V (act) + dK (f32) + dV (f32) for one (b, h_kv).
  act_bytes = jnp.dtype(dtype).itemsize
  kv_bytes = s_kv * d * (2 * act_bytes + 8)
  return kv_bytes <= _MAX_RESIDENT_KV_BYTES


def _pallas_fwd_local(
    q_c: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    q_bm_t: jax.Array,
    tile_nonempty: jax.Array,
    gate_c: jax.Array | None,
    seg_q_b: jax.Array | None,
    tail_q_b: jax.Array | None,
    seg_k_t: jax.Array | None,
    lpos_k_t: jax.Array | None,
    q_tile_offset: jax.Array,
    *,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    unpacked: bool,
    resident_kv: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs forward Pallas kernel. Returns `(out_c, raw_attn_c, lse_compact)`."""
  b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, d = q_c.shape
  num_kv_tiles = k_t.shape[2]
  q_tile_off_arr = jnp.asarray([q_tile_offset], dtype=jnp.int32).reshape(1)
  prec = jax.lax.Precision.HIGHEST if q_c.dtype == jnp.float32 else None
  fuse_gate = gate_c is not None

  if resident_kv:
    in_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        pl.BlockSpec((None, None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)) if fuse_gate else None,
    ]
    if unpacked:
      in_specs.extend([None, None, None, None])
    else:
      in_specs.extend([
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          _single_buffered_spec((None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret),
          _single_buffered_spec((None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret),
      ])

    active_kv_idx, active_kv_cnt = _build_active_kv_list(tile_nonempty)
    out_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
    ]
    out_shape: list[Any] = [
        jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
        jax.ShapeDtypeStruct((b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    scratch_shapes = [
        pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    out_c, lse_lanes = pl.pallas_call(
        functools.partial(
            _qsa_fwd_resident_kernel,
            num_kv_tiles=num_kv_tiles,
            num_g_chunks=num_g_chunks,
            g_chunk=g_chunk,
            b_q=b_q,
            b_kv=b_kv,
            lane_width=lane_width,
            compress_ratio=compress_ratio,
            scale_log2=scale * _LOG2E,
            unpacked=unpacked,
            fuse_gate=fuse_gate,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(b_loc, h_kv, num_q_tiles),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        interpret=interpret,
        name="qsa_block_sparse_fwd_resident",
    )(active_kv_idx, active_kv_cnt, q_tile_off_arr, q_c, k_t, v_t, q_bm_t, gate_c, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
    return out_c, lse_lanes[..., 0]

  # Streaming fallback (S_kv > VMEM budget)
  next_kv = _build_next_active_index(tile_nonempty)
  in_specs = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, qi, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)) if fuse_gate else None,
  ]
  if unpacked:
    in_specs.extend([None, None, None, None])
  else:
    in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
    ])
  out_specs = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
  ]
  out_shape = [
      jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
      jax.ShapeDtypeStruct((b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, lane_width), jnp.float32),
  ]
  scratch_shapes = [
      pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
      pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
      pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
  ]
  out_c, lse_lanes = pl.pallas_call(
      functools.partial(
          _qsa_fwd_streaming_kernel,
          num_kv_tiles=num_kv_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=compress_ratio,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          fuse_gate=fuse_gate,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_q_tiles, num_kv_tiles),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=56 * 1024 * 1024,
      ),
      interpret=interpret,
      name="qsa_block_sparse_fwd_streaming",
  )(tile_nonempty, next_kv, q_tile_off_arr, q_c, k_t, v_t, q_bm_t, gate_c, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
  return out_c, lse_lanes[..., 0]


def _pallas_bwd_local(
    q_c: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    attn_c: jax.Array,
    lse_compact: jax.Array,
    do_c: jax.Array,
    gate_c: jax.Array | None,
    q_bm_t: jax.Array,
    tile_nonempty: jax.Array,
    seg_q_b: jax.Array | None,
    tail_q_b: jax.Array | None,
    seg_k_t: jax.Array | None,
    lpos_k_t: jax.Array | None,
    q_tile_offset: jax.Array,
    *,
    g_chunk: int,
    b_q: int,
    b_kv: int,
    lane_width: int,
    compress_ratio: int,
    scale: float,
    unpacked: bool,
    resident_kv: bool,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Runs backward Pallas kernel (single-pass fused when resident_kv else split dQ+dKV)."""
  b_loc, h_kv, num_q_tiles, num_g_chunks, m_rows, d = q_c.shape
  num_kv_tiles = k_t.shape[2]
  prec = jax.lax.Precision.HIGHEST if q_c.dtype == jnp.float32 else None
  q_tile_off_arr = jnp.asarray([q_tile_offset], dtype=jnp.int32).reshape(1)
  lse = jnp.broadcast_to(lse_compact[..., None], (*lse_compact.shape, lane_width))
  fuse_gate = gate_c is not None

  if resident_kv:
    in_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)) if fuse_gate else None,
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        pl.BlockSpec((None, None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, qi, 0, 0, 0)),
    ]
    if unpacked:
      in_specs.extend([None, None, None, None])
    else:
      in_specs.extend([
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, *_: (b, qi, 0)),
          _single_buffered_spec((None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret),
          _single_buffered_spec((None, num_kv_tiles, SUBLANES, b_kv), lambda b, h, qi, *_: (b, 0, 0, 0), interpret=interpret),
      ])

    out_specs: list[Any] = [
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)),
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        _single_buffered_spec((None, None, num_kv_tiles, b_kv, d), lambda b, h, qi, *_: (b, h, 0, 0, 0), interpret=interpret),
        pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, *_: (b, h, qi, 0, 0, 0)) if fuse_gate else None,
    ]
    out_shape: list[Any] = [
        jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
        jax.ShapeDtypeStruct(k_t.shape, jnp.float32),
        jax.ShapeDtypeStruct(v_t.shape, jnp.float32),
        jax.ShapeDtypeStruct(gate_c.shape, gate_c.dtype) if fuse_gate else None,
    ]
    active_kv_idx, active_kv_cnt = _build_active_kv_list(tile_nonempty)
    scratch_shapes = [
        pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32),
        pltpu.VMEM((num_g_chunks, m_rows, d), do_c.dtype),
        pltpu.VMEM((num_g_chunks, m_rows, lane_width), jnp.float32),
    ]
    dq_c, dk_t, dv_t, dgate_c = pl.pallas_call(
        functools.partial(
            _qsa_bwd_fused_resident_kernel,
            num_q_tiles=num_q_tiles,
            num_kv_tiles=num_kv_tiles,
            num_g_chunks=num_g_chunks,
            g_chunk=g_chunk,
            b_q=b_q,
            b_kv=b_kv,
            lane_width=lane_width,
            compress_ratio=compress_ratio,
            scale=scale,
            scale_log2=scale * _LOG2E,
            unpacked=unpacked,
            fuse_gate=fuse_gate,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(b_loc, h_kv, num_q_tiles),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        interpret=interpret,
        name="qsa_block_sparse_bwd_fused",
    )(active_kv_idx, active_kv_cnt, q_tile_off_arr, q_c, attn_c, do_c, gate_c, k_t, v_t, lse, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
    return dq_c, dk_t, dv_t, dgate_c

  # Streaming fallback: optional gate backward + delta outside, then split dQ and dKV kernels.
  if fuse_gate:
    assert gate_c is not None
    s_g = jax.nn.sigmoid(gate_c.astype(jnp.float32))
    dgated_f = do_c.astype(jnp.float32)
    out_f = attn_c.astype(jnp.float32)
    d_attn_c = (dgated_f * s_g).astype(do_c.dtype)
    dgate_c = (dgated_f * out_f * (1.0 - s_g)).astype(gate_c.dtype)
    delta_c = jnp.sum(out_f * dgated_f, axis=-1)
  else:
    d_attn_c = do_c
    dgate_c = None
    delta_c = jnp.sum(attn_c.astype(jnp.float32) * d_attn_c.astype(jnp.float32), axis=-1)
  delta = jnp.broadcast_to(delta_c[..., None], (*delta_c.shape, lane_width))

  next_kv = _build_next_active_index(tile_nonempty)
  dq_in_specs: list[Any] = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, h, nkv[b, qi, kvi], 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
      pl.BlockSpec((None, None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, qi, nkv[b, qi, kvi], 0, 0)),
  ]
  if unpacked:
    dq_in_specs.extend([None, None, None, None])
  else:
    dq_in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, qi, kvi, *_: (b, qi, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, qi, kvi, _ne, nkv, _qo: (b, nkv[b, qi, kvi], 0, 0)),
    ])

  dq_c = pl.pallas_call(
      functools.partial(
          _qsa_bwd_dq_streaming_kernel,
          num_kv_tiles=num_kv_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          compress_ratio=compress_ratio,
          scale=scale,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_q_tiles, num_kv_tiles),
          in_specs=dq_in_specs,
          out_specs=pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, qi, kvi, *_: (b, h, qi, 0, 0, 0)),
          scratch_shapes=[pltpu.VMEM((num_g_chunks, m_rows, d), jnp.float32)],
      ),
      out_shape=jax.ShapeDtypeStruct(q_c.shape, q_c.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=56 * 1024 * 1024,
      ),
      interpret=interpret,
      name="qsa_block_sparse_bwd_dq_streaming",
  )(tile_nonempty, next_kv, q_tile_off_arr, q_c, d_attn_c, k_t, v_t, lse, delta, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)

  nonempty_t = tile_nonempty.swapaxes(1, 2)
  next_q = _build_next_active_index(nonempty_t)
  dkv_in_specs: list[Any] = [
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, d), lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
      pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0)),
      pl.BlockSpec((None, None, None, num_g_chunks, m_rows, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, h, nq[b, kvi, qi], 0, 0, 0)),
      pl.BlockSpec((None, None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], kvi, 0, 0)),
  ]
  if unpacked:
    dkv_in_specs.extend([None, None, None, None])
  else:
    dkv_in_specs.extend([
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], 0)),
        pl.BlockSpec((None, b_q, lane_width), lambda b, h, kvi, qi, _ne, nq, _qo: (b, nq[b, kvi, qi], 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, *_: (b, kvi, 0, 0)),
        pl.BlockSpec((None, None, SUBLANES, b_kv), lambda b, h, kvi, qi, *_: (b, kvi, 0, 0)),
    ])

  dk_t, dv_t = pl.pallas_call(
      functools.partial(
          _qsa_bwd_dkv_streaming_kernel,
          num_q_tiles=num_q_tiles,
          num_g_chunks=num_g_chunks,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          compress_ratio=compress_ratio,
          scale=scale,
          scale_log2=scale * _LOG2E,
          unpacked=unpacked,
          prec=prec,
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(b_loc, h_kv, num_kv_tiles, num_q_tiles),
          in_specs=dkv_in_specs,
          out_specs=[
              pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
              pl.BlockSpec((None, None, None, b_kv, d), lambda b, h, kvi, qi, *_: (b, h, kvi, 0, 0)),
          ],
          scratch_shapes=[
              pltpu.VMEM((b_kv, d), jnp.float32),
              pltpu.VMEM((b_kv, d), jnp.float32),
          ],
      ),
      out_shape=[
          jax.ShapeDtypeStruct(k_t.shape, jnp.float32),
          jax.ShapeDtypeStruct(v_t.shape, jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=56 * 1024 * 1024,
      ),
      interpret=interpret,
      name="qsa_block_sparse_bwd_dkv_streaming",
  )(nonempty_t, next_q, q_tile_off_arr, q_c, d_attn_c, k_t, v_t, lse, delta, q_bm_t, seg_q_b, tail_q_b, seg_k_t, lpos_k_t)
  return dq_c, dk_t, dv_t, dgate_c


def _default_block_sizes(s: int, d: int, *, interpret: bool) -> tuple[int, int]:
  del d
  if not interpret:
    # TPU7x 256x256 MXU: b_q=64 with g_chunk=12 gives M=768 (3x256 MXU, single g_chunk), exact h_idx*b_q=256
    # in the fused indexer, and finer 64x16 skip grid at S=4096 (verified 4.116 ms vs 4.250 ms at b_q=128).
    b_q = 64 if s >= 64 else _round_up(max(8, s), 8)
    b_kv = 256 if s >= 256 else 128
    return min(b_q, 256), b_kv
  b_q = 128 if s >= 512 else (64 if s >= 128 else (32 if s >= 64 else 16))
  b_kv = 128 if s >= 512 else (64 if s >= 128 else 32)
  return b_q, b_kv


def _use_interpret() -> bool:
  mesh_check = jax.sharding.get_abstract_mesh()
  return not m3_kernels.is_tpu_mesh(mesh_check) if not mesh_check.empty else jax.default_backend() != "tpu"


def _qsa_indexer_radix_kernel(
    tile_needs_topk_ref,  # SMEM (B, num_q_tiles) i32
    q_rot_ref,            # (h_idx, b_q, d_idx)
    bk_ref,               # (m_pad, d_idx)
    blk_end_ref,          # (SUBLANES, m_pad) i32
    blk_seg_ref,          # (SUBLANES, m_pad) i32
    blk_val_ref,          # (SUBLANES, m_pad) i32
    seg_q_ref,            # (b_q, lane_width) i32
    bm_out_ref,           # (SUBLANES, m_pad) u32
    *,
    b_q: int,
    h_idx: int,
    m_pad: int,
    d_idx: int,
    k_top: int,
    unpacked: bool,
    prec: Any,
):
  """Fused QSA Lightning Indexer + exact bit-serial Radix-Select + direct (8, M) bitmap pack."""
  b_i = pl.program_id(0)
  q_i = pl.program_id(1)

  q_pos = q_i * b_q + jax.lax.broadcasted_iota(jnp.int32, (b_q, m_pad), 0)
  sub_reps = b_q // SUBLANES
  blk_end = jnp.tile(blk_end_ref[...], (sub_reps, 1))
  blk_val = jnp.tile(blk_val_ref[...], (sub_reps, 1)) != 0
  if unpacked:
    valid_q_block = blk_val & (blk_end <= q_pos)
  else:
    seg_q = _tile_row_lanes(seg_q_ref[...], m_pad)
    blk_seg = jnp.tile(blk_seg_ref[...], (sub_reps, 1))
    valid_q_block = blk_val & (blk_seg == seg_q) & (blk_end <= q_pos) & (seg_q != 0)

  def _pack_bits(in_topk_bool: jax.Array) -> jax.Array:
    bm = jnp.zeros((SUBLANES, m_pad), dtype=jnp.uint32)
    for p in range(b_q // SUBLANES):
      bm = bm | (in_topk_bool[p * SUBLANES : (p + 1) * SUBLANES, :].astype(jnp.uint32) << jnp.uint32(p))
    return bm

  @pl.when(tile_needs_topk_ref[b_i, q_i] == 0)
  def _short_circuit():
    bm_out_ref[...] = _pack_bits(valid_q_block)

  @pl.when(tile_needs_topk_ref[b_i, q_i] != 0)
  def _score_and_select():
    # Single MXU matmul: (h_idx * b_q, d_idx) @ (m_pad, d_idx)^T -> (h_idx * b_q, m_pad) f32.
    q_flat = q_rot_ref[...].reshape(h_idx * b_q, d_idx)
    raw = jax.lax.dot_general(
        q_flat,
        bk_ref[...],
        (((1,), (1,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )
    scores = jnp.sum(jnp.maximum(raw.reshape(h_idx, b_q, m_pad), 0.0), axis=0)
    # All scores >= 0.0 -> IEEE-754 bitcast i32 is non-negative and strictly order-preserving;
    # invalid entries map to -1 (< 0), enabling native signed i32 31-step radix-select.
    s_scores = jax.lax.bitcast_convert_type(scores, jnp.int32)
    s_key = jnp.where(valid_q_block, s_scores, jnp.int32(-1))

    # 31-step bit-serial radix-select for exact k_top-th largest value tau (compact (b_q, lw) carry).
    lw = seg_q_ref.shape[-1]

    def _radix_step(_, state):
      prefix, bit = state
      cand = prefix | bit
      cand_full = _tile_row_lanes(cand, m_pad)
      cnt = jnp.sum((s_key >= cand_full).astype(jnp.int32), axis=-1, keepdims=True)
      next_prefix = jnp.where(jnp.broadcast_to(cnt, (b_q, lw)) >= k_top, cand, prefix)
      return next_prefix, (bit >> jnp.int32(1))

    tau_lw, _ = jax.lax.fori_loop(
        0,
        31,
        _radix_step,
        (jnp.zeros((b_q, lw), dtype=jnp.int32), jnp.int32(1 << 30)),
    )
    tau = _tile_row_lanes(tau_lw, m_pad)
    gt = valid_q_block & (s_key > tau)
    eq = valid_q_block & (s_key == tau)
    rem_col = k_top - jnp.sum(gt.astype(jnp.int32), axis=-1, keepdims=True)
    rem = _tile_row_lanes(jnp.broadcast_to(rem_col, (b_q, lw)), m_pad)
    # Exact tie-breaking (lowest block index wins, matching lax.top_k) via single exact MXU upper-tri cumsum.
    tri_u = (
        jax.lax.broadcasted_iota(jnp.int32, (m_pad, m_pad), 0)
        <= jax.lax.broadcasted_iota(jnp.int32, (m_pad, m_pad), 1)
    ).astype(jnp.bfloat16)
    eq_rank = jax.lax.dot_general(
        eq.astype(jnp.bfloat16),
        tri_u,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    in_topk = gt | (eq & (eq_rank <= rem))
    bm_out_ref[...] = _pack_bits(in_topk)


def qsa_indexer_bitmap_pallas(
    q_rot: jax.Array,
    block_keys: jax.Array,
    group_starts: jax.Array,
    block_valid: jax.Array,
    block_seg_ids: jax.Array,
    segment_ids: jax.Array,
    doc_start: jax.Array,
    is_block_start: jax.Array | None,
    *,
    k_top: int,
    compress_ratio: int,
    b_q: int | None = None,
    b_kv: int | None = None,
    unpacked: bool = False,
    sharding: bsa.Sharding | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Computes `(q_bm_t, tile_nonempty)` directly from indexer `q_rot` and `block_keys` in Pallas.

  Bypasses `jax.lax.top_k`, `pack_qsa_block_mask_32bit`, and `build_qsa_token_bitmap` with exact
  bit-for-bit parity (including lowest-index tie-breaking and packed document boundaries).
  """
  interpret = _use_interpret()
  b, s, h_idx, d_idx = q_rot.shape
  m_blocks = block_keys.shape[1]
  c = compress_ratio
  if b_q is None or b_kv is None:
    def_bq, def_bkv = _default_block_sizes(s, max(d_idx, 256), interpret=interpret)
    b_q = def_bq if b_q is None else b_q
    b_kv = def_bkv if b_kv is None else b_kv
  assert s % b_q == 0 and s % b_kv == 0, f"s={s} must be divisible by b_q={b_q}, b_kv={b_kv}"
  num_q_tiles = s // b_q
  num_kv_tiles = s // b_kv
  lane_width = LANES if not interpret else min(LANES, b_kv)
  m_align = LANES if not interpret else 32
  m_pad = ((m_blocks + m_align - 1) // m_align) * m_align
  pad_m = m_pad - m_blocks

  ctx = bsa.resolve_auto_mesh_context(sharding, probe=q_rot)
  use_sharding = ctx.active
  b_spec = ctx.batch_spec(b)
  length_axes = tuple(bsa.get_length_mesh_axes(ctx.sharding)) if use_sharding else ()
  q_seq_shards = math.prod(ctx.mesh.shape[ax] for ax in length_axes) if length_axes else 1
  use_q_seq_shard_map = bool(length_axes) and (s % (q_seq_shards * b_q) == 0)
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None

  def _run_local(qr_a, bk_a, gs_a, bv_a, bs_a, seg_a, ds_a, ibs_a):
    b_loc, s_loc = seg_a.shape
    nq_loc = s_loc // b_q
    prec = jax.lax.Precision.HIGHEST if qr_a.dtype == jnp.float32 else None
    q_tile_off = jnp.int32(0)
    if use_q_seq_shard_map:
      q_shard_idx = jnp.int32(0)
      for ax in length_axes:
        q_shard_idx = q_shard_idx * int(ctx.mesh.shape[ax]) + jax.lax.axis_index(ax)
      q_tile_off = q_shard_idx * jnp.int32(nq_loc)

    # Short-circuit tiles where every query has <= k_top complete preceding blocks.
    q_global_pos = (q_tile_off * b_q + jnp.arange(s_loc, dtype=jnp.int32))[None, :]
    local_pos = q_global_pos - ds_a
    tile_max_lpos = jnp.max(local_pos.reshape(b_loc, nq_loc, b_q), axis=-1)
    tile_needs_topk = (tile_max_lpos >= (k_top + 1) * c - 1).astype(jnp.int32)

    # Prepare padded block arrays & tile-aligned layouts.
    if pad_m > 0:
      bk_p = jnp.pad(bk_a, ((0, 0), (0, pad_m), (0, 0)))
      gs_p = jnp.pad(gs_a, ((0, 0), (0, pad_m)), constant_values=s + c)
      bv_p = jnp.pad(bv_a.astype(jnp.int32), ((0, 0), (0, pad_m)), constant_values=0)
      bs_p = jnp.pad(bs_a, ((0, 0), (0, pad_m)), constant_values=0)
    else:
      bk_p = bk_a
      gs_p = gs_a
      bv_p = bv_a.astype(jnp.int32)
      bs_p = bs_a

    # Shift block_end by -q_tile_off*b_q so kernel uses local q_i*b_q directly.
    blk_end_b = _broadcast_k_meta(gs_p + (c - 1) - q_tile_off * b_q)
    blk_seg_b = _broadcast_k_meta(bs_p)
    blk_val_b = _broadcast_k_meta(bv_p)
    seg_q_b = _broadcast_q_meta(seg_a, lane_width)
    # Transpose q_rot to (b_loc, nq_loc, h_idx, b_q, d_idx) for contiguous per-tile DMA.
    qr_t = qr_a.reshape(b_loc, nq_loc, b_q, h_idx, d_idx).transpose(0, 1, 3, 2, 4)

    bm_blk = pl.pallas_call(
        functools.partial(
            _qsa_indexer_radix_kernel,
            b_q=b_q,
            h_idx=h_idx,
            m_pad=m_pad,
            d_idx=d_idx,
            k_top=k_top,
            unpacked=unpacked,
            prec=prec,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_loc, nq_loc),
            in_specs=[
                pl.BlockSpec((None, None, h_idx, b_q, d_idx), lambda bi, qi, *_: (bi, qi, 0, 0, 0)),
                _single_buffered_spec((None, m_pad, d_idx), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                _single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                _single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                _single_buffered_spec((None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, 0, 0), interpret=interpret),
                pl.BlockSpec((None, b_q, lane_width), lambda bi, qi, *_: (bi, qi, 0)),
            ],
            out_specs=pl.BlockSpec((None, None, SUBLANES, m_pad), lambda bi, qi, *_: (bi, qi, 0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((b_loc, nq_loc, SUBLANES, m_pad), jnp.uint32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        interpret=interpret,
        name="qsa_indexer_radix_bitmap",
    )(tile_needs_topk, qr_t, bk_p, blk_end_b, blk_seg_b, blk_val_b, seg_q_b)

    bm_valid = bm_blk[:, :, :, :m_blocks]  # (b_loc, nq_loc, 8, m_blocks)
    if unpacked:
      bm_tok = jnp.repeat(bm_valid, c, axis=-1)
      if bm_tok.shape[-1] < s:
        bm_tok = jnp.pad(bm_tok, ((0, 0), (0, 0), (0, 0), (0, s - bm_tok.shape[-1])))
      else:
        bm_tok = bm_tok[..., :s]
    else:
      assert ibs_a is not None
      # Map each global token k to its owning complete block index m in [0, m_blocks).
      tok_pos = jnp.arange(s, dtype=jnp.int32)[None, :]
      tok_blk_raw = jnp.cumsum(ibs_a.astype(jnp.int32), axis=1) - 1
      tok_blk_idx = jnp.clip(tok_blk_raw, 0, m_blocks - 1)
      own_start = jnp.take_along_axis(gs_a, tok_blk_idx, axis=1)
      own_val = jnp.take_along_axis(bv_a, tok_blk_idx, axis=1)
      in_complete_blk = (tok_blk_raw >= 0) & own_val & (tok_pos >= own_start) & (tok_pos < own_start + c)
      bm_gathered = jnp.take_along_axis(bm_valid, tok_blk_idx[:, None, None, :], axis=-1)
      bm_tok = jnp.where(in_complete_blk[:, None, None, :], bm_gathered, jnp.uint32(0))

    q_bm_t = bm_tok.reshape(b_loc, nq_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 1, 3, 2, 4)
    has_sel = jnp.bitwise_or.reduce(q_bm_t, axis=(-2, -1)) != jnp.uint32(0)

    q_starts = (q_tile_off + jnp.arange(nq_loc, dtype=jnp.int32)) * b_q
    q_ends = q_starts + (b_q - 1)
    k_starts = jnp.arange(num_kv_tiles, dtype=jnp.int32) * b_kv
    k_ends = k_starts + (b_kv - 1)
    causal_overlap = k_starts[None, :] <= q_ends[:, None]
    tail_lb = q_starts[:, None] if unpacked else (q_starts[:, None] - (c - 1))
    tail_overlap = (k_ends[None, :] >= tail_lb) & (k_starts[None, :] <= q_ends[:, None])
    tile_ne = ((has_sel | tail_overlap[None, :, :]) & causal_overlap[None, :, :]).astype(jnp.int32)
    return q_bm_t, tile_ne

  if use_sharding and (b_spec is not None or length_spec is not None):
    P = jax.sharding.PartitionSpec
    in_specs = (
        P(b_spec, length_spec, None, None),
        P(b_spec, None, None),
        P(b_spec, None),
        P(b_spec, None),
        P(b_spec, None),
        P(b_spec, length_spec),
        P(b_spec, length_spec),
        P(b_spec, None) if is_block_start is not None else P(),
    )
    out_specs = (P(b_spec, length_spec, None, None, None), P(b_spec, length_spec, None))
    ibs_arg = is_block_start if is_block_start is not None else jnp.zeros((1,), dtype=jnp.bool_)
    return jax.shard_map(
        lambda qr, bk, gs, bv, bs, seg, ds, ibs: _run_local(
            qr, bk, gs, bv, bs, seg, ds, None if is_block_start is None else ibs
        ),
        mesh=ctx.shmap_mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )(q_rot, block_keys, group_starts, block_valid, block_seg_ids, segment_ids, doc_start, ibs_arg)

  return _run_local(q_rot, block_keys, group_starts, block_valid, block_seg_ids, segment_ids, doc_start, is_block_start)


def flash_block_sparse_attention_pallas(
    query_states: jax.Array,
    key_states: jax.Array,
    value_states: jax.Array,
    selected_block_indices: jax.Array,
    *,
    compress_ratio: int,
    attention_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    doc_start: jax.Array | None = None,
    output_gate: jax.Array | None = None,
    precomputed_bitmap: tuple[jax.Array, jax.Array] | None = None,
    block_q: int | None = None,
    block_kv: int | None = None,
    sharding: Sharding | None = None,
    kv_sharded_on_length: bool = False,
    resident_kv: bool | None = None,
    interpret: bool | None = None,
) -> jax.Array:
  """Runs QSA block-sparse FlashAttention via TPU7x-optimized Pallas kernels.

  When `output_gate` (`(B, S, H_q * D)` or `(B, S, H_q, D)`) is provided, fuses
  `attn_output * sigmoid(output_gate)` into the forward epilogue and backward
  prologue inside VMEM, eliminating an extra HBM roundtrip and kernel launch.
  """
  b, s, h_q, d = query_states.shape
  c = compress_ratio
  scale = 1.0 / math.sqrt(float(d))

  if interpret is None:
    mesh_check = jax.sharding.get_abstract_mesh()
    interpret = not m3_kernels.is_tpu_mesh(mesh_check) if not mesh_check.empty else jax.default_backend() != "tpu"

  if not interpret and d % LANES != 0:
    raise ValueError(f"QSA Pallas kernel requires head_dim % {LANES} == 0 on TPU, got head_dim={d}.")

  def_bq, def_bkv = _default_block_sizes(s, d, interpret=interpret)
  b_q = def_bq if block_q is None else int(block_q)
  b_kv = def_bkv if block_kv is None else int(block_kv)
  if b_q < SUBLANES or b_q > 32 * SUBLANES or b_q % SUBLANES != 0:
    raise ValueError(f"QSA Pallas kernel requires 8 <= block_q <= 256 and block_q % 8 == 0, got block_q={b_q}.")
  if not interpret and b_kv % LANES != 0:
    raise ValueError(f"QSA Pallas kernel requires block_kv % {LANES} == 0 on TPU, got block_kv={b_kv}.")
  if interpret and b_kv % 8 != 0:
    raise ValueError(f"QSA Pallas kernel requires block_kv % 8 == 0, got block_kv={b_kv}.")

  tile_lcm = math.lcm(b_q, b_kv, 32)
  pad_len = (tile_lcm - s % tile_lcm) % tile_lcm
  s_pad = s + pad_len
  num_blocks = max(1, s // c)

  unpacked = (segment_ids is None and attention_mask is None) and (pad_len == 0)
  if segment_ids is None and attention_mask is None:
    seg = jnp.ones((b, s), dtype=jnp.int32)
    doc_start_arr = jnp.zeros((b, s), dtype=jnp.int32)
    local_pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
  else:
    seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    if attention_mask is not None:
      seg = jnp.where(attention_mask != 0, seg, 0)
    if doc_start is None:
      doc_start_arr = bsa.compute_qsa_doc_start(seg)
    else:
      doc_start_arr = doc_start.astype(jnp.int32)
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start_arr

  use_precomputed = precomputed_bitmap is not None and pad_len == 0
  if not use_precomputed:
    num_block_words = max(1, (num_blocks + 31) // 32)
    packed_block_mask = bsa.pack_qsa_block_mask_32bit(selected_block_indices, num_block_words)
  else:
    packed_block_mask = None

  q, k, v = query_states, key_states, value_states
  gate_4d = output_gate.reshape(b, s, h_q, d) if output_gate is not None else None
  if pad_len > 0:
    q = jnp.pad(q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    if gate_4d is not None:
      gate_4d = jnp.pad(gate_4d, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    assert packed_block_mask is not None
    packed_block_mask = jnp.pad(packed_block_mask, ((0, 0), (0, pad_len), (0, 0)))
    seg = jnp.pad(seg, ((0, 0), (0, pad_len)), constant_values=0)
    doc_start_arr = jnp.pad(doc_start_arr, ((0, 0), (0, pad_len)), constant_values=0)
    local_pos = jnp.pad(local_pos, ((0, 0), (0, pad_len)), constant_values=0)

  ctx = bsa.resolve_auto_mesh_context(sharding, probe=q)
  mesh = ctx.mesh
  sharding_obj = ctx.sharding
  use_sharding = ctx.active
  b_spec = ctx.batch_spec(b)

  head_axes = bsa.get_heads_mesh_axes(sharding_obj) if use_sharding else ()
  head_shards = math.prod(mesh.shape[ax] for ax in head_axes) if head_axes else 1
  h_kv_total = k.shape[2]
  tp_spec: tuple[str, ...] | None = None
  if head_axes and h_q % head_shards == 0:
    if h_kv_total % head_shards == 0:
      tp_spec = head_axes
    elif head_shards % h_kv_total == 0:
      rep = head_shards // h_kv_total
      k = jnp.repeat(k, rep, axis=2)
      v = jnp.repeat(v, rep, axis=2)
      tp_spec = head_axes

  length_axes = bsa.get_length_mesh_axes(sharding_obj) if use_sharding else ()
  q_seq_shards = math.prod(mesh.shape[ax] for ax in length_axes) if length_axes else 1
  use_q_seq_shard_map = bool(length_axes) and s_pad % (q_seq_shards * b_q) == 0
  length_spec: tuple[str, ...] | None = length_axes if use_q_seq_shard_map else None
  shmap_mesh = ctx.shmap_mesh

  use_sharded_kv = kv_sharded_on_length and use_q_seq_shard_map and pad_len == 0
  kv_seq_spec: tuple[str, ...] | None = length_spec if use_sharded_kv else None
  seq_axis_name: Any = length_axes[0] if len(length_axes) == 1 else length_axes

  def _constrain_outer(x: jax.Array, *axes: tuple[str, ...] | None) -> jax.Array:
    if not use_sharding or (b_spec is None and tp_spec is None and length_spec is None):
      return x
    return ctx.constrain(x, jax.sharding.PartitionSpec(*axes))

  q = _constrain_outer(q, b_spec, length_spec, tp_spec, None)
  k = _constrain_outer(k, b_spec, kv_seq_spec, tp_spec, None)
  v = _constrain_outer(v, b_spec, kv_seq_spec, tp_spec, None)
  if gate_4d is not None:
    gate_4d = _constrain_outer(gate_4d, b_spec, length_spec, tp_spec, None)
  if precomputed_bitmap is not None and pad_len == 0:
    pre_q_bm_t, pre_tile_ne = precomputed_bitmap
    pre_q_bm_t = checkpoint_name(_constrain_outer(pre_q_bm_t, b_spec, length_spec, None, None, None), "qsa_packed_mask")
    pre_tile_ne = checkpoint_name(_constrain_outer(pre_tile_ne, b_spec, length_spec, None), "qsa_packed_mask")
    packed_block_mask = None
  else:
    pre_q_bm_t = pre_tile_ne = None
    packed_block_mask = checkpoint_name(_constrain_outer(packed_block_mask, b_spec, length_spec, None), "qsa_packed_mask")
  seg_q = _constrain_outer(seg, b_spec, length_spec)
  doc_start_q = _constrain_outer(doc_start_arr, b_spec, length_spec)
  local_pos_q = _constrain_outer(local_pos, b_spec, length_spec)
  seg_k = _constrain_outer(seg, b_spec, None)
  local_pos_k = _constrain_outer(local_pos, b_spec, None)
  if not unpacked:
    local_pos_q = checkpoint_name(local_pos_q, "qsa_local_pos")
    local_pos_k = checkpoint_name(local_pos_k, "qsa_local_pos")

  lane_width = LANES if not interpret else min(LANES, b_kv)
  has_gate = gate_4d is not None

  def _q_tile_offset(num_q_tiles: int) -> jax.Array:
    if not use_q_seq_shard_map:
      return jnp.int32(0)
    q_shard_idx = jnp.int32(0)
    for ax in length_axes:
      q_shard_idx = q_shard_idx * int(mesh.shape[ax]) + jax.lax.axis_index(ax)
    return q_shard_idx * jnp.int32(num_q_tiles)

  def _run_local(
      q_in: jax.Array,
      k_in: jax.Array,
      v_in: jax.Array,
      gate_in: jax.Array | None,
      pbm_in: jax.Array | None,
      pre_bm_in: jax.Array | None,
      pre_ne_in: jax.Array | None,
      seg_q_in: jax.Array,
      ds_q_in: jax.Array,
      lpos_q_in: jax.Array,
      seg_k_in: jax.Array,
      lpos_k_in: jax.Array,
  ) -> jax.Array:
    @jax.custom_vjp
    def _op(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_ne_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a):
      out, _ = _op_fwd(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_ne_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a)
      return out

    def _op_fwd(q_a, k_a, v_a, g_a, pbm_a, pre_bm_a, pre_ne_a, sq_a, dsq_a, lpq_a, sk_a, lpk_a):
      k_full = jax.lax.all_gather(k_a, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else k_a
      v_full = jax.lax.all_gather(v_a, axis_name=seq_axis_name, axis=1, tiled=True) if use_sharded_kv else v_a
      b_loc, s_q_loc, h_q_loc, _ = q_a.shape
      _, s_kv_loc, h_kv_loc, _ = k_full.shape
      g_loc = h_q_loc // h_kv_loc
      num_q_tiles = s_q_loc // b_q
      num_kv_tiles = s_kv_loc // b_kv
      g_chunk = _pick_g_chunk(g_loc, b_q, target_m=768 if b_q <= 64 else 512)
      num_g_chunks = g_loc // g_chunk
      q_tile_off = _q_tile_offset(num_q_tiles)
      use_res = _use_resident_kv_path(s_kv_loc, d, q_a.dtype, resident_kv=resident_kv)

      q_c = _to_q_chunks(q_a, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
      gate_c = (
          _to_q_chunks(g_a, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
          if has_gate
          else None
      )
      k_t = k_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      v_t = v_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      if pre_bm_a is not None:
        q_bm_t, tile_ne = pre_bm_a, pre_ne_a
      else:
        q_bm, tile_ne = build_qsa_token_bitmap(
            pbm_a,
            None if unpacked else dsq_a,
            compress_ratio=c,
            s_kv_pad=s_kv_loc,
            b_q=b_q,
            b_kv=b_kv,
            q_tile_offset=q_tile_off,
            unpacked=unpacked,
        )
        # (B, num_q_tiles, num_kv_tiles, 8, b_kv) -> kv_i is a non-minor leading axis!
        q_bm_t = q_bm.reshape(b_loc, num_q_tiles, SUBLANES, num_kv_tiles, b_kv).transpose(0, 1, 3, 2, 4)
      if unpacked:
        seg_q_b = tail_q_b = seg_k_t = lpos_k_t = None
      else:
        tail_start_q = ((lpq_a + 1) // c) * c
        seg_q_b = _broadcast_q_meta(sq_a, lane_width)
        tail_q_b = _broadcast_q_meta(tail_start_q, lane_width)
        seg_k_t = _broadcast_k_meta(sk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)
        lpos_k_t = _broadcast_k_meta(lpk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)

      out_c, lse_compact = _pallas_fwd_local(
          q_c,
          k_t,
          v_t,
          q_bm_t,
          tile_ne,
          gate_c,
          seg_q_b,
          tail_q_b,
          seg_k_t,
          lpos_k_t,
          q_tile_off,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=c,
          scale=scale,
          unpacked=unpacked,
          resident_kv=use_res,
          interpret=interpret,
      )
      out_c = checkpoint_name(out_c, "context")
      lse_compact = checkpoint_name(lse_compact, "context")
      out = _from_q_chunks(out_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
      # Save q_c, gate_c, out_c directly, and reuse k_t/v_t when KV is not seq-sharded (eliminates 2 bwd KV transposes).
      k_saved = k_a if use_sharded_kv else k_t
      v_saved = v_a if use_sharded_kv else v_t
      return out, (q_c, k_saved, v_saved, gate_c, q_bm_t, tile_ne, sq_a, lpq_a, sk_a, lpk_a, out_c, lse_compact)

    def _op_bwd(res, do):
      q_c, k_saved, v_saved, gate_c, q_bm_t, tile_ne, sq_a, lpq_a, sk_a, lpk_a, out_c, lse_compact = res
      b_loc, s_q_loc, h_q_loc, _ = do.shape
      if use_sharded_kv:
        k_full = jax.lax.all_gather(k_saved, axis_name=seq_axis_name, axis=1, tiled=True)
        v_full = jax.lax.all_gather(v_saved, axis_name=seq_axis_name, axis=1, tiled=True)
        _, s_kv_loc, h_kv_loc, _ = k_full.shape
        num_kv_tiles = s_kv_loc // b_kv
        k_t = k_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
        v_t = v_full.transpose(0, 2, 1, 3).reshape(b_loc, h_kv_loc, num_kv_tiles, b_kv, d)
      else:
        k_t, v_t = k_saved, v_saved
        _, h_kv_loc, num_kv_tiles, _, _ = k_t.shape
        s_kv_loc = num_kv_tiles * b_kv
      g_loc = h_q_loc // h_kv_loc
      num_q_tiles = s_q_loc // b_q
      g_chunk = _pick_g_chunk(g_loc, b_q, target_m=768 if b_q <= 64 else 512)
      num_g_chunks = g_loc // g_chunk
      q_tile_off = _q_tile_offset(num_q_tiles)
      use_res = _use_resident_kv_path(s_kv_loc, d, q_c.dtype, resident_kv=resident_kv)

      do_c = _to_q_chunks(do, num_q_tiles=num_q_tiles, b_q=b_q, h_kv=h_kv_loc, num_g_chunks=num_g_chunks, g_chunk=g_chunk)
      if unpacked:
        seg_q_b = tail_q_b = seg_k_t = lpos_k_t = None
      else:
        tail_start_q = ((lpq_a + 1) // c) * c
        seg_q_b = _broadcast_q_meta(sq_a, lane_width)
        tail_q_b = _broadcast_q_meta(tail_start_q, lane_width)
        seg_k_t = _broadcast_k_meta(sk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)
        lpos_k_t = _broadcast_k_meta(lpk_a).reshape(b_loc, SUBLANES, num_kv_tiles, b_kv).transpose(0, 2, 1, 3)

      dq_c, dk_t, dv_t, dgate_c = _pallas_bwd_local(
          q_c,
          k_t,
          v_t,
          out_c,
          lse_compact,
          do_c,
          gate_c,
          q_bm_t,
          tile_ne,
          seg_q_b,
          tail_q_b,
          seg_k_t,
          lpos_k_t,
          q_tile_off,
          g_chunk=g_chunk,
          b_q=b_q,
          b_kv=b_kv,
          lane_width=lane_width,
          compress_ratio=c,
          scale=scale,
          unpacked=unpacked,
          resident_kv=use_res,
          interpret=interpret,
      )
      dq = _from_q_chunks(dq_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
      dgate = (
          _from_q_chunks(dgate_c, b_loc=b_loc, s_q=s_q_loc, h_q=h_q_loc, b_q=b_q, g_chunk=g_chunk)
          if has_gate and dgate_c is not None
          else None
      )
      dk_full = dk_t.reshape(b_loc, h_kv_loc, s_kv_loc, d).transpose(0, 2, 1, 3)
      dv_full = dv_t.reshape(b_loc, h_kv_loc, s_kv_loc, d).transpose(0, 2, 1, 3)
      if use_sharded_kv:
        dk = jax.lax.psum_scatter(dk_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(k_saved.dtype)
        dv = jax.lax.psum_scatter(dv_full, axis_name=seq_axis_name, scatter_dimension=1, tiled=True).astype(v_saved.dtype)
      else:
        dk = dk_full.astype(k_saved.dtype)
        dv = dv_full.astype(v_saved.dtype)
      return dq, dk, dv, dgate, None, None, None, None, None, None, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(q_in, k_in, v_in, gate_in, pbm_in, pre_bm_in, pre_ne_in, seg_q_in, ds_q_in, lpos_q_in, seg_k_in, lpos_k_in)

  if use_sharding and (b_spec is not None or tp_spec is not None or length_spec is not None):
    pspec = jax.sharding.PartitionSpec
    q_spec = pspec(b_spec, length_spec, tp_spec, None)
    out_pad = jax.shard_map(
        _run_local,
        mesh=shmap_mesh,
        in_specs=(
            q_spec,
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            pspec(b_spec, kv_seq_spec, tp_spec, None),
            q_spec if has_gate else None,
            pspec(b_spec, length_spec, None) if not use_precomputed else None,
            pspec(b_spec, length_spec, None, None, None) if use_precomputed else None,
            pspec(b_spec, length_spec, None) if use_precomputed else None,
            pspec(b_spec, length_spec),
            pspec(b_spec, length_spec),
            pspec(b_spec, length_spec),
            pspec(b_spec, None),
            pspec(b_spec, None),
        ),
        out_specs=q_spec,
        check_vma=False,
    )(q, k, v, gate_4d, packed_block_mask, pre_q_bm_t, pre_tile_ne, seg_q, doc_start_q, local_pos_q, seg_k, local_pos_k)
  else:
    out_pad = _run_local(q, k, v, gate_4d, packed_block_mask, pre_q_bm_t, pre_tile_ne, seg_q, doc_start_q, local_pos_q, seg_k, local_pos_k)

  if pad_len > 0:
    out_pad = out_pad[:, :s, :, :]
  return out_pad.reshape(b, s, h_q * d)
