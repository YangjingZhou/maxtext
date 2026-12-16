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

"""Pallas TPU7x kernels for the 4-stream gated residual (hyper-connection).

Math per token (k streams of width e, low rank r; x is the [k * e] residual, g = 1 + norm scale):
  rstd_i  = rsqrt(mean(x_i^2) + eps)                    normed_i = x_i * rstd_i * g_i
  z       = normed @ [W_down | W_inject]                 (one matmul; W_inject sits in the padding lanes of W_down)
  down    = silu(z[:r] / k)                              up = sigmoid(down @ W_up)
  mixed   = mean_i(up_i * normed_i)                      inject = 2 * sigmoid(z[r:r + k] / k)

v2 TPU7x optimizations over v1:
  1. Forward saves compact per-stream `rstd` ([T, k] f32, ~458 KB at B=7, S=4096), eliminating
     all RMSNorm variance/rsqrt recomputation and extra `x_ref` passes in both backward kernels.
  2. Backward pass 1 computes `dd = dz_up @ W_up^T` directly from `wu` (dropping the duplicate
     7.5 MiB `wut` VMEM/HBM copy) AND accumulates `d(W_up)` in f32 while `dz_up` is live in
     registers. Backward pass 2 no longer recomputes `dz_up` or `d(W_up)` (-1/3 MXU matmuls,
     no `dz_scr` VMEM spill).
  3. Backward pass 2 caches `xh` in VMEM (eliminating the 3rd pass over `x_ref` and `x * rstd`
     recomputation) and feeds `n` directly from registers into `d(W_c)` when `rb == tb`.
  4. `hc_combine_and_pre_pallas` fuses `prev.combine(x, block_out, prev_inject)` into the next
     `before_block`: forward computes `x_mid = x + block_out * prev_inject` and `rstd` in the
     same single pass over `x`, and backward fuses `d_block_out` / `d_prev_inject` into pass 2's
     `dx` epilogue, eliminating a full `[T, k * e]` HBM write+read barrier in both directions.
"""

import functools
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

# Pallas kernel bodies take their operands positionally (block refs + static dims), use local lambdas for
# BlockSpec index maps, and lazily import the model helpers to avoid a circular import at module load.
# pylint: disable=too-many-positional-arguments,unnecessary-lambda-assignment,unused-argument,unused-variable
# pylint: disable=import-outside-toplevel
LANES = 128
_F32 = jnp.float32


def _round_up(a: int, b: int) -> int:
  return (a + b - 1) // b * b


def layout(e: int, k: int, r: int) -> tuple[int, int, int]:
  """Returns (R, inj_off, ws): padded z width, first inject column, start of the 128-lane window holding them."""
  big = _round_up(r + k, LANES)
  ws = max(big - LANES, 0)
  inj_off = max(r, ws)
  assert inj_off + k <= big
  return big, inj_off, ws


def _dot(a, b, ca: int, cb: int, precision):
  return jax.lax.dot_general(a, b, (((ca,), (cb,)), ((), ())), precision=precision, preferred_element_type=_F32)


def _down(z: jax.Array, k: int, dt: Any) -> jax.Array:
  zk = z.astype(_F32) / k
  return (zk * jax.nn.sigmoid(zk)).astype(dt)


def _lane_step(w: int) -> int:
  return LANES if w % LANES == 0 else w


def _row_blocks(tb: int, rb: int):
  return [slice(r, r + rb) for r in range(0, tb, rb)]


def _rstd(x_ref, rows, col0: int, e: int, eps: float):
  """Per-row rsqrt(mean(x^2) + eps) over x_ref[rows, col0:col0 + e], accumulated in 128-lane pieces."""
  ps, step = None, _lane_step(e)
  for c in range(0, e, step):
    xc = x_ref[rows, col0 + c : col0 + c + step].astype(_F32)
    ps = xc * xc if ps is None else ps + xc * xc
  return jax.lax.rsqrt(jnp.sum(ps, axis=-1, keepdims=True) / e + eps)


def _tile_rstd(rstd_mat: jax.Array, width: int) -> jax.Array:
  """Expands `(rows, lane_width)` replicated rstd to `(rows, width)` without sub-lane slicing."""
  lw = rstd_mat.shape[1]
  if width == lw:
    return rstd_mat
  if width % lw == 0:
    return jnp.tile(rstd_mat, (1, width // lw))
  if lw > width:
    return rstd_mat[:, :width]
  return jnp.broadcast_to(rstd_mat[:, :1], (rstd_mat.shape[0], width))


def _norm_all_save_rstd(n_scr, x_ref, g_ref, rstd_ref, *, k, e, eps, cw, rb, dt, lane_width):
  tb = n_scr.shape[0]
  for rows in _row_blocks(tb, rb):
    for i in range(k):
      r = _rstd(x_ref, rows, i * e, e, eps)  # (rb, 1)
      rstd_ref[i, rows, :] = jnp.broadcast_to(r, (r.shape[0], lane_width))
      for c in range(0, e, cw):
        sl = slice(i * e + c, i * e + c + cw)
        n_scr[rows, sl] = (x_ref[rows, sl].astype(_F32) * r * g_ref[:, sl]).astype(dt)


def _norm_all_from_rstd(n_scr, x_ref, g_ref, rstd_ref, *, k, e, cw, rb, dt):
  tb = n_scr.shape[0]
  for rows in _row_blocks(tb, rb):
    for i in range(k):
      r_lanes = rstd_ref[i, rows, :]
      r_cw = _tile_rstd(r_lanes, cw)
      for c in range(0, e, cw):
        sl = slice(i * e + c, i * e + c + cw)
        n_scr[rows, sl] = (x_ref[rows, sl].astype(_F32) * r_cw * g_ref[:, sl]).astype(dt)


def _fwd_kernel(
    x_ref,
    g_ref,
    wc_ref,
    wu_ref,
    mixed_ref,
    z_ref,
    inj_ref,
    rstd_ref,
    n_scr,
    *,
    k,
    e,
    eps,
    dt,
    xdt,
    ws,
    prec,
    cw,
    rb,
    lane_width,
):
  _norm_all_save_rstd(n_scr, x_ref, g_ref, rstd_ref, k=k, e=e, eps=eps, cw=cw, rb=rb, dt=dt, lane_width=lane_width)
  z = _dot(n_scr[...], wc_ref[...], 1, 0, prec).astype(dt)
  z_ref[...] = z
  down = _down(z, k, dt)
  for rows in _row_blocks(n_scr.shape[0], rb):
    d_r = down[rows]
    for c in range(0, e, cw):
      acc = None
      for i in range(k):
        sl = slice(i * e + c, i * e + c + cw)
        up = jax.nn.sigmoid(_dot(d_r, wu_ref[:, sl], 1, 0, prec))
        prod = up * n_scr[rows, sl].astype(_F32)
        acc = prod if acc is None else acc + prod
      mixed_ref[rows, c : c + cw] = (acc / k).astype(xdt)
  zw = z[:, ws : ws + LANES].astype(_F32)
  inj_ref[...] = (2.0 * jax.nn.sigmoid(zw / k)).astype(xdt)


def _combine_fwd_kernel(
    x_in_ref,
    bout_ref,
    pinj_ref,
    g_ref,
    wc_ref,
    wu_ref,
    x_mid_ref,
    mixed_ref,
    z_ref,
    inj_ref,
    rstd_ref,
    n_scr,
    *,
    k,
    e,
    eps,
    dt,
    xdt,
    ws,
    prec,
    cw,
    rb,
    lane_width,
):
  """Fused prev.combine(x_in, bout, pinj) -> x_mid + next.before_block(x_mid) -> (mixed, z, inj, rstd)."""
  tb = n_scr.shape[0]
  step = _lane_step(e)
  # Pass 1: compute x_mid = x_in + bout * pinj, write x_mid_ref, and accumulate x_mid^2 for rstd in registers.
  for rows in _row_blocks(tb, rb):
    for i in range(k):
      pi_lanes = pinj_ref[i, rows, :]  # (rb, lane_width) f32
      pi_step = _tile_rstd(pi_lanes, step)
      ps = None
      for c in range(0, e, step):
        sl = slice(i * e + c, i * e + c + step)
        bo = bout_ref[rows, c : c + step].astype(_F32)
        xm = (x_in_ref[rows, sl].astype(_F32) + bo * pi_step).astype(xdt)
        x_mid_ref[rows, sl] = xm
        xmf = xm.astype(_F32)
        ps = xmf * xmf if ps is None else ps + xmf * xmf
      r = jax.lax.rsqrt(jnp.sum(ps, axis=-1, keepdims=True) / e + eps)
      rstd_ref[i, rows, :] = jnp.broadcast_to(r, (r.shape[0], lane_width))
      for c in range(0, e, cw):
        sl = slice(i * e + c, i * e + c + cw)
        n_scr[rows, sl] = (x_mid_ref[rows, sl].astype(_F32) * r * g_ref[:, sl]).astype(dt)

  z = _dot(n_scr[...], wc_ref[...], 1, 0, prec).astype(dt)
  z_ref[...] = z
  down = _down(z, k, dt)
  for rows in _row_blocks(tb, rb):
    d_r = down[rows]
    for c in range(0, e, cw):
      acc = None
      for i in range(k):
        sl = slice(i * e + c, i * e + c + cw)
        up = jax.nn.sigmoid(_dot(d_r, wu_ref[:, sl], 1, 0, prec))
        prod = up * n_scr[rows, sl].astype(_F32)
        acc = prod if acc is None else acc + prod
      mixed_ref[rows, c : c + cw] = (acc / k).astype(xdt)
  zw = z[:, ws : ws + LANES].astype(_F32)
  inj_ref[...] = (2.0 * jax.nn.sigmoid(zw / k)).astype(xdt)


def _bwd1_kernel(
    x_ref,
    dm_ref,
    z_ref,
    dinj_ref,
    rstd_ref,
    g_ref,
    wu_ref,
    dzc_ref,
    dwu_ref,
    *,
    k,
    e,
    dt,
    ws,
    inj,
    prec,
    cw,
    rb,
):
  """Pass 1: uses saved rstd (no rsqrt), computes dzc AND accumulates d(W_up) without loading wut."""
  @pl.when(pl.program_id(0) == 0)
  def _init_dwu():
    dwu_ref[...] = jnp.zeros_like(dwu_ref)

  tb = x_ref.shape[0]
  zq = z_ref[...]
  down = _down(zq, k, dt)
  down_t = down.T  # [R, tb]
  dd_acc = jnp.zeros((tb, zq.shape[1]), dtype=_F32)

  # Single pass over (stream, col_chunk): compute normed, up, dz_up in registers -> update dd and dW_up!
  # Eliminates n_scr [tb, H] VMEM spill AND duplicate wut [H, R] (7.5 MiB) AND duplicate dW_up in pass 2.
  blocks = _row_blocks(tb, rb)
  single_row_block = len(blocks) == 1
  for i in range(k):
    for c in range(0, e, cw):
      sl = slice(i * e + c, i * e + c + cw)
      wu_sl = wu_ref[:, sl]  # [R, cw]
      g_sl = g_ref[:, sl]    # [1, cw]
      if single_row_block:
        r_cw = _tile_rstd(rstd_ref[i], cw)
        n = (x_ref[:, sl].astype(_F32) * r_cw * g_sl).astype(dt)
        up = jax.nn.sigmoid(_dot(down, wu_sl, 1, 0, prec))
        dm = dm_ref[:, c : c + cw].astype(_F32) / k
        dz_up = (dm * n.astype(_F32) * up * (1.0 - up)).astype(dt)
        dd_acc = dd_acc + _dot(dz_up, wu_sl, 1, 1, prec)
        dwu_ref[:, sl] = dwu_ref[:, sl] + _dot(down_t, dz_up, 1, 0, prec)
      else:
        dz_chunks = []
        for rows in blocks:
          r_cw = _tile_rstd(rstd_ref[i, rows, :], cw)
          n = (x_ref[rows, sl].astype(_F32) * r_cw * g_sl).astype(dt)
          up = jax.nn.sigmoid(_dot(down[rows], wu_sl, 1, 0, prec))
          dm = dm_ref[rows, c : c + cw].astype(_F32) / k
          dz_up = (dm * n.astype(_F32) * up * (1.0 - up)).astype(dt)
          dz_chunks.append(dz_up)
        dz_full = jnp.concatenate(dz_chunks, axis=0)
        dd_acc = dd_acc + _dot(dz_full, wu_sl, 1, 1, prec)
        dwu_ref[:, sl] = dwu_ref[:, sl] + _dot(down_t, dz_full, 1, 0, prec)

  zf = zq.astype(_F32) / k
  sz = jax.nn.sigmoid(zf)
  dzd = dd_acc * sz * (1.0 + zf * (1.0 - sz)) / k
  if ws > 0:
    dzc_ref[:, :ws] = dzd[:, :ws].astype(dt)
  zw, dw = zf[:, ws:], dzd[:, ws:]
  si = jax.nn.sigmoid(zw)
  dzi = dinj_ref[...].astype(_F32) * 2.0 * si * (1.0 - si) / k
  col = jax.lax.broadcasted_iota(jnp.int32, dw.shape, 1) + ws
  dzc_ref[:, ws:] = jnp.where((col >= inj[0]) & (col < inj[1]), dzi, dw).astype(dt)


def _bwd2_kernel(
    x_ref,
    dm_ref,
    z_ref,
    dzc_ref,
    rstd_ref,
    g_ref,
    wct_ref,
    wu_ref,
    dx_ext_ref,
    bout_ref,
    pinj_ref,
    dx_ref,
    dwct_ref,
    dg_ref,
    dbout_part_ref,
    dpinj_ref,
    dxh_scr,
    xh_scr,
    *,
    k,
    e,
    dt,
    xdt,
    prec,
    cw,
    rb,
    lane_width,
    fuse_combine,
):
  """Pass 2 (stream-local): uses saved rstd, caches xh in VMEM, skips dz_up/dW_up, optionally fuses combine bwd."""
  @pl.when(pl.program_id(1) == 0)
  def _init_grads():
    dwct_ref[...] = jnp.zeros_like(dwct_ref)
    dg_ref[...] = jnp.zeros_like(dg_ref)

  tb = x_ref.shape[0]
  blocks = _row_blocks(tb, rb)
  single_row_block = len(blocks) == 1
  down = _down(z_ref[...], k, dt)
  dzc = dzc_ref[...]
  dzc_t = dzc.T  # [R, tb]
  rstd_all = rstd_ref[...]  # [tb, lane_width]
  rstd_cw = _tile_rstd(rstd_all, cw)
  step = _lane_step(cw)
  ps = [None] * len(blocks)

  for c in range(0, e, cw):
    sl = slice(c, c + cw)
    g = g_ref[:, sl]
    if single_row_block:
      xh = x_ref[:, sl].astype(_F32) * rstd_cw
      xh_scr[:, sl] = xh
      n = (xh * g).astype(dt)
      up = jax.nn.sigmoid(_dot(down, wu_ref[:, sl], 1, 0, prec))
      dm = dm_ref[:, sl].astype(_F32) / k
      dn = dm * up + _dot(dzc, wct_ref[:, sl], 1, 0, prec)
      dg_ref[:, sl] = dg_ref[:, sl] + jnp.sum(dn * xh, axis=0, keepdims=True)
      dwct_ref[:, sl] = dwct_ref[:, sl] + _dot(dzc_t, n, 1, 0, prec)
      dxh = dn * g
      dxh_scr[:, sl] = dxh
      for q in range(0, cw, step):
        t_ = dxh[:, q : q + step] * xh[:, q : q + step]
        ps[0] = t_ if ps[0] is None else ps[0] + t_
    else:
      dgp = None
      n_chunks = []
      for b_idx, rows in enumerate(blocks):
        r_blk = rstd_cw[rows]
        xh = x_ref[rows, sl].astype(_F32) * r_blk
        xh_scr[rows, sl] = xh
        n = (xh * g).astype(dt)
        n_chunks.append(n)
        up = jax.nn.sigmoid(_dot(down[rows], wu_ref[:, sl], 1, 0, prec))
        dm = dm_ref[rows, sl].astype(_F32) / k
        dn = dm * up + _dot(dzc[rows], wct_ref[:, sl], 1, 0, prec)
        part = jnp.sum(dn * xh, axis=0, keepdims=True)
        dgp = part if dgp is None else dgp + part
        dxh = dn * g
        dxh_scr[rows, sl] = dxh
        for q in range(0, cw, step):
          t_ = dxh[:, q : q + step] * xh[:, q : q + step]
          ps[b_idx] = t_ if ps[b_idx] is None else ps[b_idx] + t_
      dg_ref[:, sl] = dg_ref[:, sl] + dgp
      dwct_ref[:, sl] = dwct_ref[:, sl] + _dot(dzc_t, jnp.concatenate(n_chunks, axis=0), 1, 0, prec)

  # Final dx pass: uses cached xh_scr (zero 3rd read of x_ref, zero extra x * rstd!).
  # When fuse_combine=True, folds d_x_mid + computes per-stream d_block_out & d_prev_inject in registers.
  for b_idx, rows in enumerate(blocks):
    m = jnp.sum(ps[b_idx], axis=-1, keepdims=True) / e
    r_blk = rstd_cw[rows]
    dpinj_ps = None
    pi_cw = _tile_rstd(pinj_ref[rows, :], cw) if fuse_combine else None
    for c in range(0, e, cw):
      sl = slice(c, c + cw)
      dx_f32 = r_blk * (dxh_scr[rows, sl] - xh_scr[rows, sl] * m)
      if fuse_combine:
        dx_tot = dx_f32 + dx_ext_ref[rows, sl].astype(_F32)
        dx_ref[rows, sl] = dx_tot.astype(xdt)
        dbout_part_ref[rows, sl] = dx_tot * pi_cw
        bo_sl = bout_ref[rows, sl].astype(_F32)
        for q in range(0, cw, step):
          dp_ = dx_tot[:, q : q + step] * bo_sl[:, q : q + step]
          dpinj_ps = dp_ if dpinj_ps is None else dpinj_ps + dp_
      else:
        dx_ref[rows, sl] = dx_f32.astype(xdt)
    if fuse_combine:
      dpinj_col = jnp.sum(dpinj_ps, axis=-1, keepdims=True)
      dpinj_ref[rows, :] = jnp.broadcast_to(dpinj_col, (dpinj_col.shape[0], lane_width))


def _bwd2_combine_mosaic_kernel(
    x_ref,
    dm_ref,
    z_ref,
    dzc_ref,
    rstd_ref,
    g_ref,
    wct_ref,
    wu_ref,
    dx_ext_ref,
    bout_ref,
    pinj_ref,
    dx_ref,
    dwct_ref,
    dg_ref,
    dbout_ref,
    dpinj_ref,
    dxh_scr,
    dbout_acc,
    *,
    k,
    e,
    dt,
    xdt,
    prec,
    cw,
    lane_width,
):
  """Pure-Mosaic double-buffered grid=(n_t,) combine+pre pass 2 (`cw=256`, `tb2=128`).

  Eliminates 4x dm/bout re-reads and 640 MiB/call FP32 `dbout_parts` HBM roundtrip while
  relying 100% on hardware-pipelined Mosaic BlockSpec double-buffering (zero manual async_copy).
  """
  @pl.when(pl.program_id(0) == 0)
  def _init_grads():
    dwct_ref[...] = jnp.zeros_like(dwct_ref)
    dg_ref[...] = jnp.zeros_like(dg_ref)

  down = _down(z_ref[...], k, dt)
  dzc = dzc_ref[...]
  dzc_t = dzc.T
  step = _lane_step(cw)
  dbout_acc[...] = jnp.zeros_like(dbout_acc)

  for i in range(k):
    off = i * e
    rstd_cw = _tile_rstd(rstd_ref[i], cw)
    ps = None
    for c in range(0, e, cw):
      sl_e = slice(c, c + cw)
      sl_h = slice(off + c, off + c + cw)
      g = g_ref[:, sl_h]
      xh = x_ref[:, sl_h].astype(_F32) * rstd_cw
      n = (xh * g).astype(dt)
      up = jax.nn.sigmoid(_dot(down, wu_ref[:, sl_h], 1, 0, prec))
      dm = dm_ref[:, sl_e].astype(_F32) / k
      dn = dm * up + _dot(dzc, wct_ref[:, sl_h], 1, 0, prec)
      dg_ref[:, sl_h] = dg_ref[:, sl_h] + jnp.sum(dn * xh, axis=0, keepdims=True)
      dwct_ref[:, sl_h] = dwct_ref[:, sl_h] + _dot(dzc_t, n, 1, 0, prec)
      dxh = dn * g
      dxh_scr[:, sl_e] = dxh
      for q in range(0, cw, step):
        t_ = dxh[:, q : q + step] * xh[:, q : q + step]
        ps = t_ if ps is None else ps + t_

    m = jnp.sum(ps, axis=-1, keepdims=True) / e
    pi_cw = _tile_rstd(pinj_ref[i], cw)
    dpinj_ps = None
    for c in range(0, e, cw):
      sl_e = slice(c, c + cw)
      sl_h = slice(off + c, off + c + cw)
      xh = x_ref[:, sl_h].astype(_F32) * rstd_cw
      dx_f32 = rstd_cw * (dxh_scr[:, sl_e] - xh * m)
      dx_tot = dx_f32 + dx_ext_ref[:, sl_h].astype(_F32)
      dx_ref[:, sl_h] = dx_tot.astype(xdt)
      dbout_acc[:, sl_e] = dbout_acc[:, sl_e] + dx_tot * pi_cw
      bo_sl = bout_ref[:, sl_e].astype(_F32)
      for q in range(0, cw, step):
        dp_ = dx_tot[:, q : q + step] * bo_sl[:, q : q + step]
        dpinj_ps = dp_ if dpinj_ps is None else dpinj_ps + dp_
    dpinj_col = jnp.sum(dpinj_ps, axis=-1, keepdims=True)
    dpinj_ref[i, :, :] = jnp.broadcast_to(dpinj_col, (dpinj_col.shape[0], lane_width))

  dbout_ref[...] = dbout_acc[...].astype(bout_ref.dtype)


def _cp(sem, vmem_mb):
  return pltpu.CompilerParams(dimension_semantics=sem, vmem_limit_bytes=vmem_mb * 1024 * 1024)


def _resident(shape, interpret):
  idx = lambda *_: (0,) * len(shape)
  if interpret:
    return pl.BlockSpec(shape, idx)
  return pl.BlockSpec(shape, idx, pipeline_mode=pl.Buffered(1))


def _pick_tb(t: int, want: int) -> int:
  tb = want
  while tb > 8 and t % tb:
    tb //= 2
  return tb


def _cw(e: int, want: int) -> int:
  return want if e % want == 0 else e


FWD_CW, BWD1_CW, BWD2_CW = 256, 256, 512
FWD_RB, BWD1_RB, BWD2_RB = 256, 256, 512


def _lane_w(interpret: bool) -> int:
  return 8 if interpret else LANES


def fwd_local(x2, g, wc, wu, *, k, e, eps, dt, tb, interpret, cw=None):
  """x2 [T, k*e] -> mixed [T, e], z [T, R], inj window [T, 128], rstd [T, k] f32."""
  t, h = x2.shape
  big = wc.shape[1]
  ws = max(big - LANES, 0)
  xdt = x2.dtype
  cw = cw or _cw(e, FWD_CW)
  lw = _lane_w(interpret)
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) == jnp.float32 else None
  kern = functools.partial(
      _fwd_kernel, k=k, e=e, eps=eps, dt=dt, xdt=xdt, ws=ws, prec=prec, cw=cw, rb=min(tb, FWD_RB), lane_width=lw
  )
  tok = lambda w: pl.BlockSpec((tb, w), lambda i: (i, 0))
  mixed, z, injw, rstd_lanes = pl.pallas_call(
      kern,
      grid=(t // tb,),
      in_specs=[tok(h), _resident((1, h), interpret), _resident((h, big), interpret), _resident((big, h), interpret)],
      out_specs=[tok(e), tok(big), tok(LANES), pl.BlockSpec((k, tb, lw), lambda i: (0, i, 0))],
      out_shape=[
          jax.ShapeDtypeStruct((t, e), xdt),
          jax.ShapeDtypeStruct((t, big), dt),
          jax.ShapeDtypeStruct((t, LANES), xdt),
          jax.ShapeDtypeStruct((k, t, lw), _F32),
      ],
      scratch_shapes=[pltpu.VMEM((tb, h), dt)],
      compiler_params=_cp(("parallel",), 56),
      cost_estimate=pl.CostEstimate(
          flops=4 * t * h * big, transcendentals=t * (h + 2 * big), bytes_accessed=2 * t * (h + e + big + LANES)
      ),
      interpret=interpret,
  )(x2, g, wc, wu)
  # Compact rstd to [T, k] f32 (~458 KB at B=7, S=4096).
  return mixed, z, injw, rstd_lanes[:, :, 0].T


def combine_fwd_local(x_in2, bout2, pinj2, g, wc, wu, *, k, e, eps, dt, tb, interpret, cw=None):
  """Fused prev.combine + next.before_block -> (x_mid, mixed, z, injw, rstd [T, k])."""
  t, h = x_in2.shape
  big = wc.shape[1]
  ws = max(big - LANES, 0)
  xdt = x_in2.dtype
  cw = cw or _cw(e, FWD_CW)
  lw = _lane_w(interpret)
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) == jnp.float32 else None
  pinj_lanes = jnp.broadcast_to(pinj2.astype(_F32).T[:, :, None], (k, t, lw))
  kern = functools.partial(
      _combine_fwd_kernel,
      k=k,
      e=e,
      eps=eps,
      dt=dt,
      xdt=xdt,
      ws=ws,
      prec=prec,
      cw=cw,
      rb=min(tb, FWD_RB),
      lane_width=lw,
  )
  tok = lambda w: pl.BlockSpec((tb, w), lambda i: (i, 0))
  x_mid, mixed, z, injw, rstd_lanes = pl.pallas_call(
      kern,
      grid=(t // tb,),
      in_specs=[
          tok(h),
          tok(e),
          pl.BlockSpec((k, tb, lw), lambda i: (0, i, 0)),
          _resident((1, h), interpret),
          _resident((h, big), interpret),
          _resident((big, h), interpret),
      ],
      out_specs=[tok(h), tok(e), tok(big), tok(LANES), pl.BlockSpec((k, tb, lw), lambda i: (0, i, 0))],
      out_shape=[
          jax.ShapeDtypeStruct((t, h), xdt),
          jax.ShapeDtypeStruct((t, e), xdt),
          jax.ShapeDtypeStruct((t, big), dt),
          jax.ShapeDtypeStruct((t, LANES), xdt),
          jax.ShapeDtypeStruct((k, t, lw), _F32),
      ],
      scratch_shapes=[pltpu.VMEM((tb, h), dt)],
      compiler_params=_cp(("parallel",), 56),
      cost_estimate=pl.CostEstimate(
          flops=4 * t * h * big, transcendentals=t * (h + 2 * big), bytes_accessed=2 * t * (2 * h + 2 * e + big + LANES)
      ),
      interpret=interpret,
  )(x_in2, bout2, pinj_lanes, g, wc, wu)
  return x_mid, mixed, z, injw, rstd_lanes[:, :, 0].T


def bwd_local(
    x2,
    z,
    rstd2,
    dm,
    dinj,
    g,
    wc,
    wu,
    *,
    k,
    e,
    dt,
    inj,
    tb1,
    tb2,
    interpret,
    dx_ext=None,
    bout2=None,
    pinj2=None,
    cw1=None,
    cw2=None,
    bwd2_single_grid: bool = False,
):
  """Returns (dx, dwu, dwc, dg) or (dx, dwu, dwc, dg, dbout, dpinj) when fuse_combine inputs are given."""
  t, h = x2.shape
  big = wc.shape[1]
  ws = max(big - LANES, 0)
  xdt = x2.dtype
  cw1 = cw1 or _cw(e, BWD1_CW)
  cw2 = cw2 or _cw(e, BWD2_CW)
  lw = _lane_w(interpret)
  prec = jax.lax.Precision.HIGHEST if jnp.dtype(dt) == jnp.float32 else None
  wct = wc.T
  rstd_lanes = jnp.broadcast_to(rstd2.astype(_F32).T[:, :, None], (k, t, lw))
  fuse_combine = dx_ext is not None

  tok = lambda w: pl.BlockSpec((tb1, w), lambda i: (i, 0))
  dzc, dwu = pl.pallas_call(
      functools.partial(
          _bwd1_kernel, k=k, e=e, dt=dt, ws=ws, inj=inj, prec=prec, cw=cw1, rb=min(tb1, BWD1_RB)
      ),
      grid=(t // tb1,),
      in_specs=[
          tok(h),
          tok(e),
          tok(big),
          tok(LANES),
          pl.BlockSpec((k, tb1, lw), lambda i: (0, i, 0)),
          _resident((1, h), interpret),
          _resident((big, h), interpret),
      ],
      out_specs=[tok(big), _resident((big, h), interpret)],
      out_shape=[
          jax.ShapeDtypeStruct((t, big), dt),
          jax.ShapeDtypeStruct((big, h), _F32),
      ],
      compiler_params=_cp(("arbitrary",), 56),
      cost_estimate=pl.CostEstimate(
          flops=6 * t * h * big, transcendentals=t * (h + 2 * big), bytes_accessed=2 * t * (h + e + 2 * big + LANES)
      ),
      interpret=interpret,
  )(x2, dm, z, dinj, rstd_lanes, g, wu)

  if fuse_combine and bwd2_single_grid:
    # FP32 x doubles stream buffer VMEM (~68 MiB at tb2_c=128 > 58 MiB TPU v7x limit); clamp to 64.
    max_tb2_c = 64 if jnp.dtype(xdt) == jnp.float32 else 128
    tb2_c = _pick_tb(t, min(tb2, max_tb2_c))
    n_tc = t // tb2_c
    cw2_c = _cw(e, 256)
    pinj_lanes = jnp.broadcast_to(pinj2.astype(_F32).T[:, :, None], (k, t, lw))
    tok_c = lambda w: pl.BlockSpec((tb2_c, w), lambda i: (i, 0))
    dx, dwct, dg, dbout, dpinj_lanes = pl.pallas_call(
        functools.partial(
            _bwd2_combine_mosaic_kernel,
            k=k,
            e=e,
            dt=dt,
            xdt=xdt,
            prec=prec,
            cw=cw2_c,
            lane_width=lw,
        ),
        grid=(n_tc,),
        in_specs=[
            tok_c(h),
            tok_c(e),
            tok_c(big),
            tok_c(big),
            pl.BlockSpec((k, tb2_c, lw), lambda i: (0, i, 0)),
            _resident((1, h), interpret),
            _resident((big, h), interpret),
            _resident((big, h), interpret),
            tok_c(h),
            tok_c(e),
            pl.BlockSpec((k, tb2_c, lw), lambda i: (0, i, 0)),
        ],
        out_specs=[
            tok_c(h),
            _resident((big, h), interpret),
            _resident((1, h), interpret),
            tok_c(e),
            pl.BlockSpec((k, tb2_c, lw), lambda i: (0, i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t, h), xdt),
            jax.ShapeDtypeStruct((big, h), _F32),
            jax.ShapeDtypeStruct((1, h), _F32),
            jax.ShapeDtypeStruct((t, e), bout2.dtype),
            jax.ShapeDtypeStruct((k, t, lw), _F32),
        ],
        scratch_shapes=[
            pltpu.VMEM((tb2_c, e), _F32),
            pltpu.VMEM((tb2_c, e), _F32),
        ],
        compiler_params=_cp(("arbitrary",), 58),
        cost_estimate=pl.CostEstimate(
            flops=6 * t * h * big, transcendentals=t * h, bytes_accessed=2 * t * (3 * h + 3 * e + 2 * big)
        ),
        interpret=interpret,
    )(x2, dm, z, dzc, rstd_lanes, g, wct, wu, dx_ext, bout2, pinj_lanes)
    dpinj = dpinj_lanes[:, :, 0].T.astype(pinj2.dtype)
    return dx, dwu, dwct.T, dg, dbout, dpinj

  n_t = t // tb2
  pinj_lanes = jnp.broadcast_to(pinj2.astype(_F32).T[:, :, None], (k, t, lw)) if fuse_combine else None
  bwd2_in_specs: list[Any] = [
      pl.BlockSpec((tb2, e), lambda i, j: (j, i)),
      pl.BlockSpec((tb2, e), lambda i, j: (j, 0)),
      pl.BlockSpec((tb2, big), lambda i, j: (j, 0)),
      pl.BlockSpec((tb2, big), lambda i, j: (j, 0)),
      pl.BlockSpec((None, tb2, lw), lambda i, j: (i, j, 0)),
      pl.BlockSpec((1, e), lambda i, j: (0, i)),
      pl.BlockSpec((big, e), lambda i, j: (0, i)),
      pl.BlockSpec((big, e), lambda i, j: (0, i)),
  ]
  if fuse_combine:
    bwd2_in_specs.extend([
        pl.BlockSpec((tb2, e), lambda i, j: (j, i)),
        pl.BlockSpec((tb2, e), lambda i, j: (j, 0)),
        pl.BlockSpec((None, tb2, lw), lambda i, j: (i, j, 0)),
    ])
  else:
    bwd2_in_specs.extend([None, None, None])

  bwd2_out_specs: list[Any] = [
      pl.BlockSpec((tb2, e), lambda i, j: (j, i)),
      pl.BlockSpec((big, e), lambda i, j: (0, i)),
      pl.BlockSpec((1, e), lambda i, j: (0, i)),
      pl.BlockSpec((None, tb2, e), lambda i, j: (i, j, 0)) if fuse_combine else None,
      pl.BlockSpec((None, tb2, lw), lambda i, j: (i, j, 0)) if fuse_combine else None,
  ]
  bwd2_out_shape: list[Any] = [
      jax.ShapeDtypeStruct((t, h), xdt),
      jax.ShapeDtypeStruct((big, h), _F32),
      jax.ShapeDtypeStruct((1, h), _F32),
      jax.ShapeDtypeStruct((k, t, e), _F32) if fuse_combine else None,
      jax.ShapeDtypeStruct((k, t, lw), _F32) if fuse_combine else None,
  ]
  dx, dwct, dg, dbout_parts, dpinj_lanes = pl.pallas_call(
      functools.partial(
          _bwd2_kernel,
          k=k,
          e=e,
          dt=dt,
          xdt=xdt,
          prec=prec,
          cw=cw2,
          rb=min(tb2, BWD2_RB),
          lane_width=lw,
          fuse_combine=fuse_combine,
      ),
      grid=(k, n_t),
      in_specs=bwd2_in_specs,
      out_specs=bwd2_out_specs,
      out_shape=bwd2_out_shape,
      scratch_shapes=[pltpu.VMEM((tb2, e), _F32), pltpu.VMEM((tb2, e), _F32)],
      compiler_params=_cp(("arbitrary", "arbitrary"), 56),
      cost_estimate=pl.CostEstimate(
          flops=6 * t * h * big, transcendentals=t * h, bytes_accessed=2 * t * (2 * h + k * (e + 2 * big))
      ),
      interpret=interpret,
  )(x2, dm, z, dzc, rstd_lanes, g, wct, wu, dx_ext, bout2, pinj_lanes)

  if fuse_combine:
    dbout = jnp.sum(dbout_parts, axis=0).astype(bout2.dtype)
    dpinj = dpinj_lanes[:, :, 0].T.astype(pinj2.dtype)
    return dx, dwu, dwct.T, dg, dbout, dpinj
  return dx, dwu, dwct.T, dg


# ---- custom VJP over the global (GSPMD) arrays; kernels run per device under shard_map ----------------------------


def _token_axes(x, sharding):
  from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as bsa  # pylint: disable=g-import-not-at-top

  ctx = bsa.resolve_auto_mesh_context(sharding, probe=x)
  if not ctx.active:
    return None
  b_axes = tuple(ctx.batch_spec(x.shape[0]) or ())
  l_axes = tuple(bsa.get_length_mesh_axes(ctx.sharding)) if x.ndim >= 3 else ()
  if l_axes and x.shape[1] % math.prod(ctx.mesh.shape[a] for a in l_axes):
    l_axes = ()
  if not b_axes and not l_axes:
    return None
  P = jax.sharding.PartitionSpec
  spec = P(b_axes or None, *((l_axes or None,) if x.ndim >= 3 else ()), *([None] * (x.ndim - 2)))
  return ctx.shmap_mesh, spec, b_axes + l_axes


def _flat_pad(a, tb):
  a2 = a.reshape(-1, a.shape[-1])
  t = a2.shape[0]
  tp = _round_up(t, tb)
  return (jnp.pad(a2, ((0, tp - t), (0, 0))) if tp != t else a2), t


def _tbs(t: int) -> tuple[int, int, int]:
  tp = _round_up(t, 8)
  return _pick_tb(tp, 256), _pick_tb(tp, 256), _pick_tb(tp, 512)


def _pack_local(k, e, dt, inj, scale, w_down, w_up, w_inject):
  """Packs unpadded HC weights into 128-lane-aligned VMEM buffers INSIDE shard_map (zero padded AGs)."""
  r = w_down.shape[1]
  big = _round_up(r + k, LANES)
  h = k * e
  g = (1.0 + scale.astype(_F32)).reshape(1, h)
  parts = [w_down.astype(dt)]
  if inj[0] > r:
    parts.append(jnp.zeros((h, inj[0] - r), dt))
  parts.append(w_inject.astype(dt))
  if big > inj[1]:
    parts.append(jnp.zeros((h, big - inj[1]), dt))
  wc = jnp.concatenate(parts, axis=1)
  wu = jnp.concatenate([w_up.astype(dt), jnp.zeros((big - r, h), dt)], axis=0)
  return g, wc, wu


def _run_fwd(cfg, x, scale, w_down, w_up, w_inject):
  k, e, eps, dt, inj, sharding, interpret = cfg
  wd_c, wu_c, wi_c = w_down.astype(dt), w_up.astype(dt), w_inject.astype(dt)

  def local(xl, sl, wdl, wul, wil):
    gl, wcl, wul_p = _pack_local(k, e, dt, inj, sl, wdl, wul, wil)
    t = math.prod(xl.shape[:-1])
    tb = _tbs(t)[0]
    x2, t = _flat_pad(xl, tb)
    mixed, z, injw, rstd = fwd_local(x2, gl, wcl, wul_p, k=k, e=e, eps=eps, dt=dt, tb=tb, interpret=interpret)
    lead = xl.shape[:-1]
    return mixed[:t].reshape(*lead, e), z[:t].reshape(*lead, -1), injw[:t].reshape(*lead, -1), rstd[:t].reshape(*lead, k)

  ax = _token_axes(x, sharding)
  if ax is None:
    return local(x, scale, wd_c, wu_c, wi_c)
  mesh, spec, _ = ax
  P = jax.sharding.PartitionSpec
  return jax.shard_map(
      local, mesh=mesh, in_specs=(spec, P(), P(), P(), P()), out_specs=(spec, spec, spec, spec), check_vma=False
  )(x, scale, wd_c, wu_c, wi_c)


def _run_bwd(cfg, x, z, rstd, dm, dinj, scale, w_down, w_up, w_inject):
  k, e, _, dt, inj, sharding, interpret = cfg
  r = w_down.shape[1]
  wd_c, wu_c, wi_c = w_down.astype(dt), w_up.astype(dt), w_inject.astype(dt)
  ax = _token_axes(x, sharding)
  axes = ax[2] if ax is not None else None

  def local(xl, zl, rstdl, dml, dinjl, sl, wdl, wul, wil):
    gl, wcl, wul_p = _pack_local(k, e, dt, inj, sl, wdl, wul, wil)
    t = math.prod(xl.shape[:-1])
    _, tb1, tb2 = _tbs(t)
    tb2 = min(tb2, 256)
    tbm = max(tb1, tb2)
    x2, t = _flat_pad(xl, tbm)
    z2, _ = _flat_pad(zl, tbm)
    r2, _ = _flat_pad(rstdl, tbm)
    dm2, _ = _flat_pad(dml, tbm)
    di2, _ = _flat_pad(dinjl, tbm)
    tp = x2.shape[0]
    tb1, tb2 = _pick_tb(tp, tb1), _pick_tb(tp, tb2)
    dx, dwu, dwc, dg = bwd_local(
        x2, z2, r2, dm2, di2, gl, wcl, wul_p, k=k, e=e, dt=dt, inj=inj, tb1=tb1, tb2=tb2, interpret=interpret
    )
    d_wd = dwc[:, :r]
    d_wu = dwu[:r]
    d_wi = dwc[:, inj[0] : inj[1]]
    if axes is not None:
      d_wd, d_wu, d_wi, dg = jax.lax.psum((d_wd, d_wu, d_wi, dg), axes)
    return dx[:t].reshape(xl.shape), d_wd, d_wu, d_wi, dg

  if ax is None:
    return local(x, z, rstd, dm, dinj, scale, wd_c, wu_c, wi_c)
  mesh, spec, _ = ax
  P = jax.sharding.PartitionSpec
  return jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(spec, spec, spec, spec, spec, P(), P(), P(), P()),
      out_specs=(spec, P(), P(), P(), P()),
      check_vma=False,
  )(x, z, rstd, dm, dinj, scale, wd_c, wu_c, wi_c)


def _run_combine_fwd(cfg, x_in, bout, pinj, scale, w_down, w_up, w_inject):
  k, e, eps, dt, inj, sharding, interpret = cfg
  wd_c, wu_c, wi_c = w_down.astype(dt), w_up.astype(dt), w_inject.astype(dt)

  def local(xinl, boutl, pinjl, sl, wdl, wul, wil):
    gl, wcl, wul_p = _pack_local(k, e, dt, inj, sl, wdl, wul, wil)
    t = math.prod(xinl.shape[:-1])
    tb = _tbs(t)[0]
    x2, t = _flat_pad(xinl, tb)
    b2, _ = _flat_pad(boutl, tb)
    p2, _ = _flat_pad(pinjl, tb)
    x_mid, mixed, z, injw, rstd = combine_fwd_local(
        x2, b2, p2, gl, wcl, wul_p, k=k, e=e, eps=eps, dt=dt, tb=tb, interpret=interpret
    )
    lead = xinl.shape[:-1]
    return (
        x_mid[:t].reshape(*lead, k * e),
        mixed[:t].reshape(*lead, e),
        z[:t].reshape(*lead, -1),
        injw[:t].reshape(*lead, -1),
        rstd[:t].reshape(*lead, k),
    )

  ax = _token_axes(x_in, sharding)
  if ax is None:
    return local(x_in, bout, pinj, scale, wd_c, wu_c, wi_c)
  mesh, spec, _ = ax
  P = jax.sharding.PartitionSpec
  return jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(spec, spec, spec, P(), P(), P(), P()),
      out_specs=(spec, spec, spec, spec, spec),
      check_vma=False,
  )(x_in, bout, pinj, scale, wd_c, wu_c, wi_c)


def _run_combine_bwd(cfg, x_mid, bout, pinj, z, rstd, dx_mid, dm, dinj, scale, w_down, w_up, w_inject):
  k, e, _, dt, inj, sharding, interpret = cfg[:7]
  r = w_down.shape[1]
  wd_c, wu_c, wi_c = w_down.astype(dt), w_up.astype(dt), w_inject.astype(dt)
  ax = _token_axes(x_mid, sharding)
  axes = ax[2] if ax is not None else None

  def local(xm_l, bout_l, pinj_l, zl, rstdl, dxm_l, dml, dinjl, sl, wdl, wul, wil):
    gl, wcl, wul_p = _pack_local(k, e, dt, inj, sl, wdl, wul, wil)
    t = math.prod(xm_l.shape[:-1])
    _, tb1, tb2 = _tbs(t)
    # Fused combine backward carries dx_ext, bout, pinj, dbout, dpinj in VMEM; cap tb2 at 256
    # (still a full 256-row TPU7x MXU tile) so scoped VMEM stays ~40 MiB << 56 MiB limit.
    tb2 = min(tb2, 256)
    tbm = max(tb1, tb2)
    xm2, t = _flat_pad(xm_l, tbm)
    bo2, _ = _flat_pad(bout_l, tbm)
    pi2, _ = _flat_pad(pinj_l, tbm)
    z2, _ = _flat_pad(zl, tbm)
    r2, _ = _flat_pad(rstdl, tbm)
    dxm2, _ = _flat_pad(dxm_l, tbm)
    dm2, _ = _flat_pad(dml, tbm)
    di2, _ = _flat_pad(dinjl, tbm)
    tp = xm2.shape[0]
    tb1, tb2 = _pick_tb(tp, tb1), _pick_tb(tp, tb2)
    dx, dwu, dwc, dg, dbout, dpinj = bwd_local(
        xm2,
        z2,
        r2,
        dm2,
        di2,
        gl,
        wcl,
        wul_p,
        k=k,
        e=e,
        dt=dt,
        inj=inj,
        tb1=tb1,
        tb2=tb2,
        interpret=interpret,
        dx_ext=dxm2,
        bout2=bo2,
        pinj2=pi2,
        bwd2_single_grid=bool(cfg[7]) if len(cfg) > 7 else False,
    )
    d_wd = dwc[:, :r]
    d_wu = dwu[:r]
    d_wi = dwc[:, inj[0] : inj[1]]
    if axes is not None:
      d_wd, d_wu, d_wi, dg = jax.lax.psum((d_wd, d_wu, d_wi, dg), axes)
    lead = xm_l.shape[:-1]
    return (
        dx[:t].reshape(*lead, k * e),
        dbout[:t].reshape(*lead, e),
        dpinj[:t].reshape(*lead, k),
        d_wd,
        d_wu,
        d_wi,
        dg,
    )

  if ax is None:
    return local(x_mid, bout, pinj, z, rstd, dx_mid, dm, dinj, scale, wd_c, wu_c, wi_c)
  mesh, spec, _ = ax
  P = jax.sharding.PartitionSpec
  return jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(spec, spec, spec, spec, spec, spec, spec, spec, P(), P(), P(), P()),
      out_specs=(spec, spec, spec, P(), P(), P(), P()),
      check_vma=False,
  )(x_mid, bout, pinj, z, rstd, dx_mid, dm, dinj, scale, wd_c, wu_c, wi_c)


def _pack(cfg, scale, w_down, w_up, w_inject):
  k, e, _, dt, inj, _, _ = cfg[:7]
  return _pack_local(k, e, dt, inj, _replicated(scale), w_down, w_up, w_inject)


def _replicated(v):
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or mesh.size <= 1 or any(t == jax.sharding.AxisType.Explicit for t in mesh.axis_types):
    return v
  return jax.lax.with_sharding_constraint(v, jax.sharding.PartitionSpec())


def _fwd_impl(cfg, x, scale, w_down, w_up, w_inject):
  k = cfg[0]
  inj = cfg[4]
  big = _round_up(w_down.shape[1] + k, LANES)
  mixed, z, injw, rstd = _run_fwd(cfg, x, scale, w_down, w_up, w_inject)
  ws = max(big - LANES, 0)
  inject = injw[..., inj[0] - ws : inj[0] - ws + k]
  return (mixed, inject), (x, z, rstd, scale, w_down, w_up, w_inject)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _hc_pre_pallas(cfg, x, scale, w_down, w_up, w_inject):
  return _fwd_impl(cfg, x, scale, w_down, w_up, w_inject)[0]


def _bwd_impl(cfg, res, cts):
  k = cfg[0]
  inj = cfg[4]
  x, z, rstd, scale, w_down, w_up, w_inject = res
  d_mixed, d_inject = cts
  big = _round_up(w_down.shape[1] + k, LANES)
  ws = max(big - LANES, 0)
  lo = inj[0] - ws
  dinj = jnp.pad(d_inject.astype(_F32), [(0, 0)] * (x.ndim - 1) + [(lo, LANES - lo - k)])
  dx, d_wd, d_wu, d_wi, dg = _run_bwd(cfg, x, z, rstd, d_mixed.astype(x.dtype), dinj, scale, w_down, w_up, w_inject)
  d_scale = dg.reshape(scale.shape).astype(scale.dtype)
  return (
      dx,
      d_scale,
      d_wd.astype(w_down.dtype),
      d_wu.astype(w_up.dtype),
      d_wi.astype(w_inject.dtype),
  )


_hc_pre_pallas.defvjp(_fwd_impl, _bwd_impl)


def _combine_fwd_impl(cfg, x_in, block_out, prev_inject, scale, w_down, w_up, w_inject):
  k = cfg[0]
  inj = cfg[4]
  big = _round_up(w_down.shape[1] + k, LANES)
  x_mid, mixed, z, injw, rstd = _run_combine_fwd(cfg[:7], x_in, block_out, prev_inject, scale, w_down, w_up, w_inject)
  ws = max(big - LANES, 0)
  next_inject = injw[..., inj[0] - ws : inj[0] - ws + k]
  return (x_mid, mixed, next_inject), (x_mid, block_out, prev_inject, z, rstd, scale, w_down, w_up, w_inject)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _hc_combine_and_pre_pallas(cfg, x_in, block_out, prev_inject, scale, w_down, w_up, w_inject):
  return _combine_fwd_impl(cfg, x_in, block_out, prev_inject, scale, w_down, w_up, w_inject)[0]


def _combine_bwd_impl(cfg, res, cts):
  k = cfg[0]
  inj = cfg[4]
  x_mid, block_out, prev_inject, z, rstd, scale, w_down, w_up, w_inject = res
  d_x_mid, d_mixed, d_next_inject = cts
  big = _round_up(w_down.shape[1] + k, LANES)
  ws = max(big - LANES, 0)
  lo = inj[0] - ws
  dinj = jnp.pad(d_next_inject.astype(_F32), [(0, 0)] * (x_mid.ndim - 1) + [(lo, LANES - lo - k)])
  dx_in, d_bout, d_pinj, d_wd, d_wu, d_wi, dg = _run_combine_bwd(
      cfg,
      x_mid,
      block_out,
      prev_inject,
      z,
      rstd,
      d_x_mid.astype(x_mid.dtype),
      d_mixed.astype(x_mid.dtype),
      dinj,
      scale,
      w_down,
      w_up,
      w_inject,
  )
  d_scale = dg.reshape(scale.shape).astype(scale.dtype)
  return (
      dx_in,
      d_bout,
      d_pinj,
      d_scale,
      d_wd.astype(w_down.dtype),
      d_wu.astype(w_up.dtype),
      d_wi.astype(w_inject.dtype),
  )


_hc_combine_and_pre_pallas.defvjp(_combine_fwd_impl, _combine_bwd_impl)


def _resolve_interpret(interpret: bool | None) -> bool:
  if interpret is not None:
    return bool(interpret)
  from maxtext.m3.core import kernels as m3_kernels  # pylint: disable=g-import-not-at-top

  mesh = jax.sharding.get_abstract_mesh()
  return not m3_kernels.is_tpu_mesh(mesh) if not mesh.empty else jax.default_backend() != "tpu"


def hc_pre_pallas(
    x: jax.Array,
    scale: jax.Array,
    w_down: jax.Array,
    w_up: jax.Array,
    w_inject: jax.Array | None,
    *,
    hc_count: int,
    eps: float,
    dtype: Any,
    sharding: Any = None,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Pre-block mix of the gated residual: returns (mixed [..., e], inject [..., k] or None without w_inject)."""
  k = int(hc_count)
  h = x.shape[-1]
  e = h // k
  r = w_down.shape[1]
  interp = _resolve_interpret(interpret)
  if not interp and e % LANES:
    raise ValueError(f"hc_kernel=pallas needs emb_dim % {LANES} == 0 on TPU, got {e}.")
  big, inj_off, _ = layout(e, k, r)
  del big
  with_inject = w_inject is not None
  if not with_inject:
    w_inject = jnp.zeros((h, k), w_down.dtype)
  cfg = (k, e, float(eps), jnp.dtype(dtype), (inj_off, inj_off + k), sharding, interp)
  mixed, inject = _hc_pre_pallas(cfg, x, scale, w_down, w_up, w_inject)
  return mixed, (inject if with_inject else None)


def hc_combine_and_pre_pallas(
    x_in: jax.Array,
    block_out: jax.Array,
    prev_inject: jax.Array,
    scale: jax.Array,
    w_down: jax.Array,
    w_up: jax.Array,
    w_inject: jax.Array | None,
    *,
    hc_count: int,
    eps: float,
    dtype: Any,
    sharding: Any = None,
    interpret: bool | None = None,
    bwd2_single_grid: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Fuses `prev_hc.combine(x_in, block_out, prev_inject)` with `next_hc.before_block(x_mid)` (or `mix_input`).

  Returns `(x_mid [..., k*e], mixed [..., e], next_inject [..., k] or None when w_inject is None)` while
  eliminating the inter-kernel `[..., k*e]` HBM roundtrip in both forward and backward passes.
  """
  k = int(hc_count)
  h = x_in.shape[-1]
  e = h // k
  r = w_down.shape[1]
  interp = _resolve_interpret(interpret)
  if not interp and e % LANES:
    raise ValueError(f"hc_kernel=pallas needs emb_dim % {LANES} == 0 on TPU, got {e}.")
  big, inj_off, _ = layout(e, k, r)
  del big
  with_inject = w_inject is not None
  if not with_inject:
    w_inject = jnp.zeros((h, k), w_down.dtype)
  cfg = (k, e, float(eps), jnp.dtype(dtype), (inj_off, inj_off + k), sharding, interp, bool(bwd2_single_grid))
  x_mid, mixed, next_inject = _hc_combine_and_pre_pallas(
      cfg, x_in, block_out, prev_inject, scale, w_down, w_up, w_inject
  )
  return x_mid, mixed, (next_inject if with_inject else None)
