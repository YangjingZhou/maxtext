# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for fused GDN single-kernel forward (conv1d+silu+gate+packed+BT=128) and GQA=3 tuning.

Run with PALLAS_INTERPRET=1 on CPU. Verifies:
  1. `tokamax_gdn_fused_conv_gate_m3` with `single_kernel_fwd=True` (unpacked & packed with
     inner/tail padding, `chunk_size=64` and `128`, `float32`, `bfloat16`, `two_pass_bf16=True`).
  2. End-to-end `Qwen3_8GatedDeltaNet(..., kernel='tokamax_gdn', tokamax_fused_conv_gate=True)`
     output and ALL parameter + input gradients vs `kernel='jax'` reference.
  3. GQA=3 (`H_k=16, H_v=48`) autotune `mini_batch` candidate generation and TPU7x 64 MiB VMEM
     `get_max_mini_batch(chunk_size=128)` heuristic.
  4. Selective remat (`jax.checkpoint`) compatibility through the fused GDN custom VJP.
"""

import os

os.environ.setdefault("PALLAS_INTERPRET", "1")

from absl.testing import absltest  # pylint: disable=g-import-not-at-top,wrong-import-position
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top,wrong-import-position
from flax import nnx  # pylint: disable=g-import-not-at-top,wrong-import-position
import jax  # pylint: disable=g-import-not-at-top,wrong-import-position
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.kernels.attention.third_party_gdn.tokamax._src.ops.kda import common as kda_common  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.kernels.attention.third_party_gdn.tokamax._src.ops.kda import pallas_mosaic_tpu as kda_tpu  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.m3.models.qwen3_8_flash_next import gdn_boundary  # pylint: disable=g-import-not-at-top,wrong-import-position
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m  # pylint: disable=g-import-not-at-top,wrong-import-position
import numpy as np  # pylint: disable=g-import-not-at-top,wrong-import-position


def _rel_l2(a, r):
  a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
  return float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30))


def _segments(s):
  # Row 0: three docs with an inner padding run before doc 3;
  # Row 1: doc 5 continued across an inner padding run, then tail padding.
  r0 = np.concatenate([np.full(70, 1), np.full(50, 2), np.zeros(10), np.full(s - 130, 3)])
  r1 = np.concatenate([np.full(64, 5), np.zeros(5), np.full(s - 89, 5), np.zeros(20)])
  return jnp.asarray(np.stack([r0, r1]), jnp.int32)


def _reference_fused_gdn(qkv, conv_w, a_raw, beta_logits, a_log, dt_bias, *, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seg):
  b, s, _ = qkv.shape
  w_len = conv_w.shape[0]
  if seg is not None:
    conv_out = gdn_boundary.segmented_causal_depthwise_conv1d_shift(
        qkv, conv_w[:, None, :], seg, w_len, dtype=jnp.float32
    )
    mixed = jax.nn.silu(conv_out).astype(qkv.dtype)
  else:
    x_pad = jnp.pad(qkv.astype(jnp.float32), ((0, 0), (w_len - 1, 0), (0, 0)))
    w_f32 = conv_w.astype(jnp.float32)
    acc = qkv.astype(jnp.float32) * w_f32[w_len - 1 : w_len][None, :, :]
    for lag in range(1, w_len):
      start = w_len - 1 - lag
      acc = acc + x_pad[:, start : start + s, :] * w_f32[start : start + 1][None, :, :]
    mixed = jax.nn.silu(acc).astype(qkv.dtype)

  kd = num_k_heads * head_k_dim
  q = mixed[..., :kd].reshape(b, s, num_k_heads, head_k_dim)
  k = mixed[..., kd : kd * 2].reshape(b, s, num_k_heads, head_k_dim)
  v = mixed[..., kd * 2 :].reshape(b, s, num_v_heads, head_v_dim)
  g = -jnp.exp(a_log.astype(jnp.float32)) * jax.nn.softplus(
      a_raw.astype(jnp.float32) + dt_bias.astype(jnp.float32)
  )
  beta = jax.nn.sigmoid(beta_logits.astype(jnp.float32))
  out, _ = m.jax_chunk_gated_delta_rule(
      q, k, v, g, beta, chunk_size=64, use_qk_l2norm_in_kernel=True, segment_ids=seg
  )
  return out


class GdnFusedSingleKernelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(m3_sharding.allow_unsharded_construction())

  @parameterized.product(
      packed=(False, True),
      chunk_size=(64, 128),
      precision=("highest", "high"),
  )
  def test_single_kernel_fused_conv_gate_parity(self, packed, chunk_size, precision):
    b, s, h_k, h_v, d, w_len = 2, 256, 2, 6, 128, 4
    c_qkv = 2 * h_k * d + h_v * d
    ks = jax.random.split(jax.random.PRNGKey(100 + chunk_size + int(packed)), 7)
    dtype = jnp.float32 if precision == "highest" else jnp.bfloat16
    qkv = jax.random.normal(ks[0], (b, s, c_qkv), dtype=dtype) * 0.5
    conv_w = jax.random.normal(ks[1], (w_len, c_qkv), dtype=jnp.float32) * 0.3
    a_raw = jax.random.normal(ks[2], (b, s, h_v), dtype=jnp.float32) * 0.5
    beta_logits = jax.random.normal(ks[3], (b, s, h_v), dtype=jnp.float32) * 0.5
    a_log = jax.random.uniform(ks[4], (h_v,), minval=-2.5, maxval=0.5, dtype=jnp.float32)
    dt_bias = jax.random.normal(ks[5], (h_v,), dtype=jnp.float32) * 0.3
    cotangent = jax.random.normal(ks[6], (b, s, h_v, d), dtype=jnp.float32)
    seg = _segments(s) if packed else None

    def ref_fn(qkv_, cw_, a_, bl_, alog_, dtb_):
      return _reference_fused_gdn(
          qkv_.astype(jnp.float32),
          cw_,
          a_,
          bl_,
          alog_,
          dtb_,
          num_k_heads=h_k,
          num_v_heads=h_v,
          head_k_dim=d,
          head_v_dim=d,
          seg=seg,
      )

    def ker_fn(qkv_, cw_, a_, bl_, alog_, dtb_):
      return m.tokamax_gdn_fused_conv_gate_m3(
          qkv_,
          cw_,
          a_,
          bl_,
          alog_,
          dtb_,
          num_k_heads=h_k,
          num_v_heads=h_v,
          head_k_dim=d,
          head_v_dim=d,
          chunk_size=chunk_size,
          segment_ids=seg,
          matmul_precision=precision,
          implementation="mosaic",
          single_kernel_fwd=True,
      )

    def run(f, qkv_in):
      out, vjp = jax.vjp(f, qkv_in, conv_w, a_raw, beta_logits, a_log, dt_bias)
      return (out,) + vjp(cotangent.astype(out.dtype))

    ref_outs = jax.jit(lambda: run(ref_fn, qkv.astype(jnp.float32)))()
    ker_outs = jax.jit(lambda: run(ker_fn, qkv))()
    names = ("out", "dqkv", "dconv_w", "da_raw", "dbeta", "da_log", "ddt_bias")
    tol = 2e-4 if precision == "highest" else 4e-2
    for name, got, expected in zip(names, ker_outs, ref_outs):
      err = _rel_l2(got, expected)
      self.assertLess(err, tol, msg=f"{name} (packed={packed}, cs={chunk_size}, prec={precision}): rel_l2={err}")

  def test_single_kernel_two_pass_bf16_packed_bt128(self):
    b, s, h_k, h_v, d, w_len = 2, 256, 2, 6, 128, 4
    c_qkv = 2 * h_k * d + h_v * d
    ks = jax.random.split(jax.random.PRNGKey(42), 7)
    qkv = jax.random.normal(ks[0], (b, s, c_qkv), dtype=jnp.bfloat16) * 0.5
    conv_w = jax.random.normal(ks[1], (w_len, c_qkv), dtype=jnp.float32) * 0.3
    a_raw = jax.random.normal(ks[2], (b, s, h_v), dtype=jnp.float32) * 0.5
    beta_logits = jax.random.normal(ks[3], (b, s, h_v), dtype=jnp.float32) * 0.5
    a_log = jax.random.uniform(ks[4], (h_v,), minval=-2.5, maxval=0.5, dtype=jnp.float32)
    dt_bias = jax.random.normal(ks[5], (h_v,), dtype=jnp.float32) * 0.3
    cotangent = jax.random.normal(ks[6], (b, s, h_v, d), dtype=jnp.bfloat16)
    seg = _segments(s)

    def ref_fn(qkv_, cw_, a_, bl_, alog_, dtb_):
      return _reference_fused_gdn(
          qkv_.astype(jnp.float32), cw_, a_, bl_, alog_, dtb_,
          num_k_heads=h_k, num_v_heads=h_v, head_k_dim=d, head_v_dim=d, seg=seg,
      )

    def ker_fn(qkv_, cw_, a_, bl_, alog_, dtb_):
      return m.tokamax_gdn_fused_conv_gate_m3(
          qkv_, cw_, a_, bl_, alog_, dtb_,
          num_k_heads=h_k, num_v_heads=h_v, head_k_dim=d, head_v_dim=d,
          chunk_size=128, segment_ids=seg, matmul_precision="high",
          two_pass_bf16=True, implementation="mosaic", single_kernel_fwd=True,
      )

    ref_out, ref_vjp = jax.vjp(ref_fn, qkv.astype(jnp.float32), conv_w, a_raw, beta_logits, a_log, dt_bias)
    ref_grads = ref_vjp(cotangent.astype(jnp.float32))
    ker_out, ker_vjp = jax.vjp(ker_fn, qkv, conv_w, a_raw, beta_logits, a_log, dt_bias)
    ker_grads = ker_vjp(cotangent)
    self.assertLess(_rel_l2(ker_out, ref_out), 4e-2)
    for idx, (g, r) in enumerate(zip(ker_grads, ref_grads)):
      self.assertLess(_rel_l2(g, r), 4e-2, msg=f"grad[{idx}]")

  @parameterized.product(packing=("none", "segments", "decoder"), chunk_size=(64, 128))
  def test_module_end_to_end_fused_matches_jax(self, packing, chunk_size):
    b, s, emb, h_k, h_v, d = 2, 256, 256, 2, 6, 128
    seg = _segments(s) if packing != "none" else None
    mask = None
    if packing == "decoder":
      _, mask = m._positions_and_conv_mask(jnp.zeros_like(seg), segment_ids=seg)
    x = jax.random.normal(jax.random.PRNGKey(7), (b, s, emb), dtype=jnp.float32) * 0.5
    w_out = jax.random.normal(jax.random.PRNGKey(8), (b, s, emb), dtype=jnp.float32)

    common_kw = dict(
        emb_dim=emb,
        num_k_heads=h_k,
        num_v_heads=h_v,
        head_k_dim=d,
        head_v_dim=d,
        conv_kernel_size=4,
        chunk_size=64,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        output_gate_activation="silu",
        matmul_precision="highest",
    )
    mod_ref = m.Qwen3_8GatedDeltaNet(**common_kw, kernel="jax", rngs=nnx.Rngs(0))
    mod_fused = m.Qwen3_8GatedDeltaNet(
        **common_kw,
        kernel="tokamax_gdn",
        tokamax_chunk_size=chunk_size,
        tokamax_fused_conv_gate=True,
        rngs=nnx.Rngs(0),
    )

    graph_ref, state_ref = nnx.split(mod_ref)
    graph_fused, state_fused = nnx.split(mod_fused)
    # Use realistic decay rates (same range as gdn_tokamax_test) so chunked float32 g_cumsum
    # does not suffer catastrophic cancellation from exp(A_log) ~ 16 (-20/tok => g_cumsum ~ -2500).
    state_ref["A_log"][...] = jax.random.uniform(
        jax.random.PRNGKey(13), (h_v,), minval=-2.5, maxval=0.5, dtype=jnp.float32
    )
    # Copy exact weights to guarantee identical initialization.
    state_fused = jax.tree.map(lambda a: a, state_ref)

    orig_fused_fn = m.tokamax_gdn_fused_conv_gate_m3
    m.tokamax_gdn_fused_conv_gate_m3 = lambda *a, **kw: orig_fused_fn(
        *a, **{**kw, "implementation": "mosaic", "single_kernel_fwd": True}
    )
    try:
      def run(graph, state, x_in):
        def loss_and_out(st, xi):
          mod = nnx.merge(graph, st)
          y = mod(xi, attention_mask=mask, segment_ids=seg, mask_from_segments=packing == "decoder")
          return jnp.sum(y * w_out), y
        (_, y), (gst, gx) = jax.value_and_grad(loss_and_out, argnums=(0, 1), has_aux=True)(state, x_in)
        return y, gx, gst

      y_ref, gx_ref, gst_ref = jax.jit(lambda: run(graph_ref, state_ref, x))()
      y_got, gx_got, gst_got = jax.jit(lambda: run(graph_fused, state_fused, x))()
    finally:
      m.tokamax_gdn_fused_conv_gate_m3 = orig_fused_fn

    self.assertLess(_rel_l2(y_got, y_ref), 2e-4, msg="module out")
    self.assertLess(_rel_l2(gx_got, gx_ref), 2e-4, msg="module dx")
    ref_leaves = dict(jax.tree_util.tree_leaves_with_path(gst_ref))
    got_leaves = dict(jax.tree_util.tree_leaves_with_path(gst_got))
    for path, r_leaf in ref_leaves.items():
      g_leaf = got_leaves[path]
      err = _rel_l2(g_leaf, r_leaf)
      self.assertLess(err, 2e-4, msg=f"param grad {path}: rel_l2={err}")

  def test_custom_mask_preserves_unfused_semantics(self):
    module = m.Qwen3_8GatedDeltaNet(
        emb_dim=32, num_k_heads=1, num_v_heads=2, head_k_dim=8, head_v_dim=8,
        dtype=jnp.float32, weight_dtype=jnp.float32, output_gate_activation="silu",
        kernel="tokamax_gdn", tokamax_fused_conv_gate=True, rngs=nnx.Rngs(0),
    )
    x = jax.random.normal(jax.random.key(7), (1, 64, 32))
    # Hide a valid token independently of document and padding boundaries.
    seg = jnp.ones((1, 64), jnp.int32)
    mask = seg.at[0, 19].set(0)

    def run():
      graph, state = nnx.split(module)

      def loss(inputs):
        out = nnx.merge(graph, state)(inputs, attention_mask=mask, segment_ids=seg)
        return jnp.sum(out), out

      fn = jax.jit(jax.value_and_grad(loss, has_aux=True))
      lowered = fn.lower(x)
      self.assertNotIn("tokamax_gdn_fused_conv_gate_m3", lowered.as_text(debug_info=True))
      (_, y), dx = lowered.compile()(x)
      return y, dx

    actual, dx = run()
    module.tokamax_fused_conv_gate = False
    expected, dx_ref = run()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(dx, dx_ref)
    np.testing.assert_array_equal(dx[0, 19], 0)

  def test_remat_checkpoint_compatibility(self):
    b, s, h_k, h_v, d, w_len = 2, 128, 2, 6, 128, 4
    c_qkv = 2 * h_k * d + h_v * d
    ks = jax.random.split(jax.random.PRNGKey(99), 7)
    qkv = jax.random.normal(ks[0], (b, s, c_qkv), dtype=jnp.float32) * 0.5
    conv_w = jax.random.normal(ks[1], (w_len, c_qkv), dtype=jnp.float32) * 0.3
    a_raw = jax.random.normal(ks[2], (b, s, h_v), dtype=jnp.float32) * 0.5
    beta_logits = jax.random.normal(ks[3], (b, s, h_v), dtype=jnp.float32) * 0.5
    a_log = jax.random.uniform(ks[4], (h_v,), minval=-2.5, maxval=0.5, dtype=jnp.float32)
    dt_bias = jax.random.normal(ks[5], (h_v,), dtype=jnp.float32) * 0.3
    seg = jnp.concatenate([jnp.ones((b, 70), jnp.int32), jnp.full((b, 58), 2, jnp.int32)], axis=1)

    @jax.checkpoint
    def ckpt_fn(qkv_, cw_, a_, bl_, alog_, dtb_):
      return m.tokamax_gdn_fused_conv_gate_m3(
          qkv_, cw_, a_, bl_, alog_, dtb_,
          num_k_heads=h_k, num_v_heads=h_v, head_k_dim=d, head_v_dim=d,
          chunk_size=64, segment_ids=seg, matmul_precision="highest",
          implementation="mosaic", single_kernel_fwd=True,
      )

    grads = jax.jit(
        jax.grad(lambda *args: jnp.sum(ckpt_fn(*args)), argnums=(0, 1, 2, 3, 4, 5))
    )(qkv, conv_w, a_raw, beta_logits, a_log, dt_bias)
    for idx, g in enumerate(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))), msg=f"non-finite grad[{idx}]")

  def test_gqa3_autotune_configs_and_tpu7x_vmem_heuristics(self):
    # TPU7x 64 MiB VMEM (0.9 usable = 57.6 MiB) should allow mini_batch up to 12 at BT=128.
    tpu7x_usable = int(64 * 1024 * 1024 * 0.9)
    self.assertGreaterEqual(
        kda_common.get_max_mini_batch(chunk_size=128, vmem_limit_bytes=tpu7x_usable),
        6,
    )

    # Verify Qwen3.8 GQA=3 (H_k=16, H_v=48) generates GQA-compatible mini_batch candidates
    # instead of falling back to (None,) because (8, 16, 32) are not divisible by 3.
    op = kda_tpu.PallasMosaicTpuGatedDeltaNet()
    qkv_dummy = jax.ShapeDtypeStruct((2, 4096, 10240), jnp.bfloat16)
    g_dummy = jax.ShapeDtypeStruct((2, 4096, 48), jnp.float32)
    b_dummy = jax.ShapeDtypeStruct((2, 4096, 48), jnp.bfloat16)
    ba = op.bind(
        query=None,
        key=None,
        value=None,
        qkv=qkv_dummy,
        gate=g_dummy,
        beta=b_dummy,
        a_log=jax.ShapeDtypeStruct((48,), jnp.float32),
        delta_time_bias=jax.ShapeDtypeStruct((48,), jnp.float32),
        num_k_heads=16,
        num_v_heads=48,
        head_k_dim=128,
        head_v_dim=128,
        chunk_size=128,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    cfgs = op._get_autotuning_configs(ba)  # pylint: disable=protected-access
    mbs = {c.mini_batch for c in cfgs if c.mini_batch is not None}
    self.assertTrue(mbs, msg=f"Expected GQA=3 mini_batch candidates, got {cfgs}")
    for mb in mbs:
      self.assertEqual(48 % mb, 0)
      self.assertEqual(mb % 3, 0)
    self.assertIn(3, mbs)


if __name__ == "__main__":
  absltest.main()
