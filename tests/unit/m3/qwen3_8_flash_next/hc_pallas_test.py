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

"""CPU-interpret parity tests for hc_kernel='pallas' and the HC Pallas v2 fused kernels."""

import os

os.environ.setdefault("PALLAS_INTERPRET", "1")

from absl.testing import absltest  # pylint: disable=g-import-not-at-top,wrong-import-position
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top,wrong-import-position
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.qwen3_8_flash_next import hc_pallas
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as modeling

EMB_DIM, HC_COUNT, HC_LOWRANK, B, S = 128, 4, 64, 2, 128


@pytest.fixture(autouse=True)
def _unsharded_construction():
  """Opts standalone submodule tests into the m3 unsharded single-device construction contract."""
  with m3_sharding.allow_unsharded_construction():
    yield


def _module(kernel, dtype):
  return modeling.Qwen3_8GatedResidual(
      emb_dim=EMB_DIM,
      hc_count=HC_COUNT,
      hc_lowrank=HC_LOWRANK,
      use_combine=True,
      fused=(kernel == "jax"),
      kernel=kernel,
      dtype=dtype,
      weight_dtype=dtype,
      rngs=nnx.Rngs(0),
  )


def _params(mod):
  return (
      mod.hc_norm.scale[...],
      mod.input_mix_weight_down.kernel[...],
      mod.input_mix_weight_up.kernel[...],
      mod.block_inject_weight.kernel[...],
  )


def _forward(x, p, mod, kernel):
  if kernel == "pallas":
    return hc_pallas.hc_pre_pallas(
        x,
        p[0],
        p[1],
        p[2],
        p[3],
        hc_count=mod.hc_count,
        eps=float(mod.eps),
        dtype=jnp.dtype(p[1].dtype),
        interpret=True,
    )
  cfg = (mod.hc_count, mod.emb_dim, float(mod.eps), jnp.dtype(p[1].dtype), mod.input_mix_weight_down.precision, True)
  return modeling._hc_pre(cfg, x, p[0], p[1], p[2], p[3])  # pylint: disable=protected-access


def _loss(x, p, mod, *, kernel, cot_mixed, cot_inject):
  mixed, inject = _forward(x, p, mod, kernel)
  return jnp.sum(mixed.astype(jnp.float32) * cot_mixed) + jnp.sum(inject.astype(jnp.float32) * cot_inject)


def _rel_l2(new, ref):
  a, b = np.asarray(new, np.float32), np.asarray(ref, np.float32)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 1e-5), (jnp.bfloat16, 1e-2)])
def test_hc_pre_pallas_matches_fused_jax(dtype, tol):
  """Forward, inject gate and all parameter/input gradients match (bf16 differs by rounding only)."""
  mod = _module("jax", dtype)
  p = _params(mod)
  key = jax.random.key(7)
  x = (jax.random.normal(key, (B, S, HC_COUNT * EMB_DIM), jnp.float32) * 0.1).astype(dtype)
  cot_mixed = jax.random.normal(jax.random.fold_in(key, 1), (B, S, EMB_DIM), jnp.float32)
  cot_inject = jax.random.normal(jax.random.fold_in(key, 2), (B, S, HC_COUNT), jnp.float32)
  ref_out, new_out = _forward(x, p, mod, "jax"), _forward(x, p, mod, "pallas")
  assert _rel_l2(new_out[0], ref_out[0]) < tol
  assert _rel_l2(new_out[1], ref_out[1]) < tol
  ref_grad = jax.grad(_loss, argnums=(0, 1))(x, p, mod, kernel="jax", cot_mixed=cot_mixed, cot_inject=cot_inject)
  new_grad = jax.grad(_loss, argnums=(0, 1))(x, p, mod, kernel="pallas", cot_mixed=cot_mixed, cot_inject=cot_inject)
  assert _rel_l2(new_grad[0], ref_grad[0]) < tol
  for new, ref in zip(new_grad[1], ref_grad[1]):
    assert _rel_l2(new, ref) < tol


@pytest.mark.cpu_only
def test_default_hc_kernel_does_not_use_pallas():
  """hc_kernel='jax' is the default and its jaxpr contains no Pallas call."""
  mod = _module("jax", jnp.float32)
  p = _params(mod)
  x = jnp.ones((B, S, HC_COUNT * EMB_DIM), jnp.float32)
  cfg = (mod.hc_count, mod.emb_dim, float(mod.eps), jnp.dtype(p[1].dtype), mod.input_mix_weight_down.precision, True)
  jaxpr = jax.make_jaxpr(lambda x_: modeling._hc_pre(cfg, x_, p[0], p[1], p[2], p[3]))(x)  # pylint: disable=protected-access
  assert "pallas_call" not in str(jaxpr)


def _rel_l2_f64(a, b):
  af, bf = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
  return float(np.linalg.norm(af - bf) / max(np.linalg.norm(bf), 1e-30))


class HcPallasV2Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(m3_sharding.allow_unsharded_construction())

  @parameterized.product(dtype=(jnp.float32, jnp.bfloat16), use_combine=(True, False))
  def test_hc_pre_v2_matches_reference(self, dtype, use_combine):
    emb, k, rank = 32, 4, 8

    def build(kernel):
      mod = m.Qwen3_8GatedResidual(
          emb, k, rank, use_combine=use_combine, dtype=dtype, weight_dtype=jnp.float32, kernel=kernel, rngs=nnx.Rngs(3)
      )
      mod.hc_norm.scale[...] = 0.25 * jax.random.normal(jax.random.key(4), mod.hc_norm.scale.shape, jnp.float32)
      return mod

    keys = jax.random.split(jax.random.key(5), 3)
    x = (1.5 * jax.random.normal(keys[0], (2, 19, k * emb), jnp.float32)).astype(dtype)
    cm = jax.random.normal(keys[1], (2, 19, emb), jnp.float32)
    ci = jax.random.normal(keys[2], (2, 19, k), jnp.float32)

    def run(kernel):
      mod = build(kernel)

      def loss(md, xi):
        if use_combine:
          mixed, inj = md.before_block(xi)
          return jnp.sum(mixed.astype(jnp.float32) * cm) + jnp.sum(inj.astype(jnp.float32) * ci), (mixed, inj)
        mixed = md.mix_input(xi)
        return jnp.sum(mixed.astype(jnp.float32) * cm), (mixed,)

      (_, outs), (gm, gx) = nnx.value_and_grad(loss, argnums=(0, 1), has_aux=True)(mod, x)
      return outs, gx, jax.tree_util.tree_leaves(nnx.state(gm, nnx.Param))

    ref_outs, ref_gx, ref_gs = run("jax")
    pal_outs, pal_gx, pal_gs = run("pallas")
    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    for a, b in zip(pal_outs, ref_outs):
      self.assertLess(_rel_l2_f64(a, b), tol)
    self.assertLess(_rel_l2_f64(pal_gx, ref_gx), tol)
    for a, b in zip(pal_gs, ref_gs):
      self.assertLess(_rel_l2_f64(a, b), tol)

  @parameterized.product(dtype=(jnp.float32, jnp.bfloat16))
  def test_hc_combine_and_before_block_matches_separate_reference(self, dtype):
    emb, k, rank = 32, 4, 8

    def build(kernel):
      mod = m.Qwen3_8GatedResidual(
          emb, k, rank, use_combine=True, dtype=dtype, weight_dtype=jnp.float32, kernel=kernel, rngs=nnx.Rngs(11)
      )
      mod.hc_norm.scale[...] = 0.2 * jax.random.normal(jax.random.key(12), mod.hc_norm.scale.shape, jnp.float32)
      return mod

    keys = jax.random.split(jax.random.key(13), 6)
    x_in = (1.5 * jax.random.normal(keys[0], (2, 21, k * emb), jnp.float32)).astype(dtype)
    bout = (1.2 * jax.random.normal(keys[1], (2, 21, emb), jnp.float32)).astype(dtype)
    pinj = (0.8 * jax.random.normal(keys[2], (2, 21, k), jnp.float32)).astype(dtype)
    cx = jax.random.normal(keys[3], (2, 21, k * emb), jnp.float32)
    cm = jax.random.normal(keys[4], (2, 21, emb), jnp.float32)
    ci = jax.random.normal(keys[5], (2, 21, k), jnp.float32)

    def run(kernel):
      mod = build(kernel)

      def loss(md, xi, bo, pi):
        if kernel == "pallas":
          x_mid, mixed, next_inj = md.combine_and_before_block(xi, bo, pi)
        else:
          x_mid = md.combine(xi, bo, pi)
          mixed, next_inj = md.before_block(x_mid)
        val = (
            jnp.sum(x_mid.astype(jnp.float32) * cx)
            + jnp.sum(mixed.astype(jnp.float32) * cm)
            + jnp.sum(next_inj.astype(jnp.float32) * ci)
        )
        return val, (x_mid, mixed, next_inj)

      (_, outs), (gm, gxi, gbo, gpi) = nnx.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(
          mod, x_in, bout, pinj
      )
      return outs, (gxi, gbo, gpi), jax.tree_util.tree_leaves(nnx.state(gm, nnx.Param))

    ref_outs, ref_in_gs, ref_p_gs = run("jax")
    pal_outs, pal_in_gs, pal_p_gs = run("pallas")
    tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
    for name, a, b in zip(("x_mid", "mixed", "next_inj"), pal_outs, ref_outs):
      self.assertLess(_rel_l2_f64(a, b), tol, msg=f"{dtype} {name}")
    for name, a, b in zip(("dx_in", "d_bout", "d_pinj"), pal_in_gs, ref_in_gs):
      self.assertLess(_rel_l2_f64(a, b), tol, msg=f"{dtype} {name}")
    for idx, (a, b) in enumerate(zip(pal_p_gs, ref_p_gs)):
      self.assertLess(_rel_l2_f64(a, b), tol, msg=f"{dtype} param_{idx}")

  def test_combine_and_pre_bwd2_single_grid_parity(self):
    from maxtext.m3.models.qwen3_8_flash_next import hc_pallas

    emb, k, rank = 128, 4, 16
    keys = jax.random.split(jax.random.key(77), 10)
    x_in = jax.random.normal(keys[0], (2, 16, k * emb), jnp.bfloat16)
    bout = jax.random.normal(keys[1], (2, 16, emb), jnp.bfloat16)
    pinj = jax.random.normal(keys[2], (2, 16, k), jnp.bfloat16)
    sc = 0.2 * jax.random.normal(keys[3], (k * emb,), jnp.float32)
    wd = jax.random.normal(keys[4], (k * emb, rank), jnp.bfloat16) * (k * emb) ** -0.5
    wu = jax.random.normal(keys[5], (rank, k * emb), jnp.bfloat16) * rank ** -0.5
    wi = jax.random.normal(keys[6], (k * emb, k), jnp.bfloat16) * (k * emb) ** -0.5
    cx = jax.random.normal(keys[7], (2, 16, k * emb), jnp.float32)
    cm = jax.random.normal(keys[8], (2, 16, emb), jnp.float32)
    ci = jax.random.normal(keys[9], (2, 16, k), jnp.float32)

    def run_sg(single_grid):
      def loss(xi, bo, pi, s, w_d, w_u, w_i):
        xm, mx, nj = hc_pallas.hc_combine_and_pre_pallas(
            xi, bo, pi, s, w_d, w_u, w_i,
            hc_count=k, eps=1e-6, dtype=jnp.bfloat16, interpret=True, bwd2_single_grid=single_grid,
        )
        return (
            jnp.sum(xm.astype(jnp.float32) * cx)
            + jnp.sum(mx.astype(jnp.float32) * cm)
            + jnp.sum(nj.astype(jnp.float32) * ci)
        ), (xm, mx, nj)

      return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True)(x_in, bout, pinj, sc, wd, wu, wi)

    (_, o0), g0 = run_sg(False)
    (_, o1), g1 = run_sg(True)
    for a, b in zip(o0, o1):
      self.assertLess(_rel_l2_f64(a, b), 1e-6)
    for idx, (a, b) in enumerate(zip(g0, g1)):
      self.assertLess(_rel_l2_f64(a, b), 5e-4, msg=f"grad_{idx}")


if __name__ == "__main__":
  absltest.main()
