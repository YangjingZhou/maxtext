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

"""Unit tests for Qwen3.8-Flash-Next framework <-> custom Pallas kernel adaptations.

Covers:
  1. `prevent_cse=False` inside scanned `apply_scanned_cycles` (opt-barrier removal + grad parity)
     and missing `checkpoint_name(..., "out_proj")` on the fused-GDN fast path.
  2. `EP=1` in-`shard_map` FSDP expert weight AG/RS overlap (both `moe_fsdp_on_experts=True` and
     standard FSDP, 3D & 4D weights, lean & standard dispatch): exact gradient parity + HLO check.
  3. `scan_cycle_unroll` + `hc_combine_and_pre_pallas` cross-layer fusion parity + hoisting frozen
     `ple_embedding` outside `gdn_1`'s `jax.checkpoint`.
  4. Explicit `param_metadata` for non-MoE parameters (1D norms replicated even when scanned,
     `lm_head` sharded on vocab, `shared_expert.down_proj` sharded on emb_dim) + indivisible
     `moe_fsdp_on_experts` guard (`E < FSDP` no crash).
  5. `vocab_tiling_ag_once` untied `lm_head` fix (no dead `token_embedder` all-gather) + parity.
  6. `EP > 1` packed stable sort + precomputed inverse-perm dispatch parity (with & without overflow).
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from types import SimpleNamespace
from typing import Any

from absl.testing import absltest, parameterized
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax import checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import ShardMode
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core.sharding import DefaultSharding, allow_unsharded_construction
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as q38
from maxtext.m3.train import pre_train_tiled_ce
from maxtext.utils import sharding as mt_sharding


def _mini_cfg(**overrides: Any) -> SimpleNamespace:
  """Small Qwen3.8-Flash-Next config suitable for fast CPU & 8-device virtual mesh tests."""
  defaults: dict[str, Any] = {
      "emb_dim": 32,
      "vocab_size": 64,
      "num_decoder_layers": 12,  # 3 cycles of 4
      "num_query_heads": 2,
      "num_kv_heads": 1,
      "head_dim": 16,
      "normalization_layer_epsilon": 1e-6,
      "hc_count": 4,
      "hc_lowrank": 8,
      "mlp_dim": 16,
      "moe_mlp_dim": 16,
      "num_experts": 16,
      "num_experts_per_tok": 2,
      "routed_scaling_factor": 1.0,
      "norm_topk_prob": True,
      "load_balance_loss_weight": 0.001,
      "inhomogeneous_layer_cycle_interval": 4,
      "gdn_conv_kernel_dim": 4,
      "gdn_key_head_dim": 8,
      "gdn_value_head_dim": 8,
      "gdn_num_key_heads": 2,
      "gdn_num_value_heads": 4,
      "gdn_chunk_size": 4,
      "gdn_output_gate_activation": "sigmoid",
      "gdn_chunk_inverse": "solve",
      "gdn_two_phase": False,
      "gdn_tokamax_fused_conv_gate": False,
      "rope_max_timescale": 10000.0,
      "partial_rotary_factor": 0.5,
      "mrope_section": (2, 1, 1),
      "index_n_heads": 2,
      "index_kv_heads": 1,
      "index_head_dim": 8,
      "index_select_block_size": 4,
      "index_select_budget": 8,
      "qsa_indexer_mask": "gather",
      "qsa_indexer_local_idx": "gather",
      "qsa_attention_kernel": "dense",
      "qsa_block_sparse_kernel": "jax",
      "use_ple_layer": False,
      "ple_layer_id": 1,
      "ple_embed_dim": 32,
      "ple_conv_kernel_size": 4,
      "ngram_size": 3,
      "heads_per_ngram": 2,
      "ngram_vocab_size_base": 64,
      "make_ngram_vocab_size_divisible_by": 8,
      "split_ngram_parts": 128,
      "ple_seed": 1234,
      "ple_eos_token_id": 0,
      "ple_freeze_table": True,
      "ple_routed_lookup": False,
      "ple_table_gather_layout": False,
      "ple_peel_first_cycle": False,
      "mtp_num_layers": 0,
      "mtp_loss_scaling_factor": 0.1,
      "tie_word_embeddings": False,
      "logits_via_embedding": False,
      "dtype": "float32",
      "weight_dtype": "float32",
      "scan_layers": True,
      "scan_cycle_unroll": 1,
      "qwen38_scan_remat_prevent_cse": True,
      "hc_fused": False,
      "hc_kernel": "jax",
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_gmm_v2": False,
      "moe_gate_up_3d": False,
      "moe_fsdp_on_experts": False,
      "moe_gather_weights_in_shard_map": False,
      "moe_fsdp_all_gather_sparse_core_id": 0,
      "moe_unsharded_expert_weight_limit_gib": 8.0,
      "moe_lean_dispatch": False,
      "moe_lean_bf16_expert_out": False,
  }
  defaults.update(overrides)
  return SimpleNamespace(**defaults)


def _mesh_8(fsdp: int = 8, expert: int = 1, tensor: int = 1, data: int = 1) -> Mesh:
  devs = np.array(jax.devices()[: fsdp * expert * tensor * data]).reshape(data, fsdp, tensor, expert)
  return Mesh(devs, ("data", "fsdp", "tensor", "expert"))


def _assert_trees_close(got: Any, ref: Any, *, atol: float = 1e-4, rtol: float = 1e-4) -> None:
  got_leaves = jax.tree.leaves(got)
  ref_leaves = jax.tree.leaves(ref)
  assert len(got_leaves) == len(ref_leaves), f"Tree size mismatch: {len(got_leaves)} vs {len(ref_leaves)}"
  for idx, (g, r) in enumerate(zip(got_leaves, ref_leaves)):
    np.testing.assert_allclose(
        np.asarray(g, dtype=np.float32),
        np.asarray(r, dtype=np.float32),
        atol=atol,
        rtol=rtol,
        err_msg=f"Mismatch at leaf {idx} (shape {getattr(g, 'shape', None)})",
    )


class FrameworkKernelAdaptTest(parameterized.TestCase):
  """Tests MaxText framework <-> custom Pallas kernel co-design adaptations."""

  # ---------------------------------------------------------------------------
  # 1. prevent_cse=False inside jax.lax.scan + fused-GDN out_proj checkpoint_name
  # ---------------------------------------------------------------------------

  def test_scanned_cycles_prevent_cse_false_eliminates_opt_barrier_and_grad_parity(self):
    cfg_default = _mini_cfg(scan_layers=True)  # defaults to qwen38_scan_remat_prevent_cse=True
    cfg_cse_false = _mini_cfg(scan_layers=True, qwen38_scan_remat_prevent_cse=False)
    cfg_unscanned = _mini_cfg(scan_layers=False)

    with allow_unsharded_construction():
      m_default = q38.Qwen3_8FlashNextModel(cfg_default, rngs=nnx.Rngs(0))
      m_cse_false = q38.Qwen3_8FlashNextModel(cfg_cse_false, rngs=nnx.Rngs(1))
      nnx.update(m_cse_false, nnx.state(m_default, nnx.Param))

      m_no_remat = q38.Qwen3_8FlashNextModel(cfg_default, rngs=nnx.Rngs(2))
      nnx.update(m_no_remat, nnx.state(m_default, nnx.Param))

    m_default.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
    m_cse_false.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))

    toks = jax.random.randint(jax.random.key(0), (1, 8), 0, cfg_default.vocab_size)

    def _lower_grad_hlo(model):
      gdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss_fn(p, r):
        out = nnx.merge(gdef, p, r)(toks)
        return jnp.mean(out.astype(jnp.float32) ** 2)

      lowered = jax.jit(jax.grad(loss_fn)).lower(params, rest)
      return lowered.as_text(), lowered.as_text("hlo")

    shlo_default, hlo_default = _lower_grad_hlo(m_default)
    shlo_cse_false, hlo_cse_false = _lower_grad_hlo(m_cse_false)

    # Default preserves upstream prevent_cse=True (4 opt-barriers, zero peak-HBM regression on remat_policy=full).
    self.assertGreaterEqual(shlo_default.count("optimization_barrier"), 4)
    self.assertGreaterEqual(hlo_default.count("opt-barrier"), 4)

    # Opt-in qwen38_scan_remat_prevent_cse=False emits ZERO optimization barriers around scanned weights.
    self.assertEqual(shlo_cse_false.count("optimization_barrier"), 0)
    self.assertEqual(hlo_cse_false.count("opt-barrier"), 0)

    # Unscanned decoder still uses prevent_cse=True so XLA cannot CSE forward and backward.
    with allow_unsharded_construction():
      m_unsc = q38.Qwen3_8FlashNextModel(cfg_unscanned, rngs=nnx.Rngs(0))
    m_unsc.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
    gdef_u, st_u = nnx.split(m_unsc.decoder)
    jaxpr_u = str(jax.make_jaxpr(lambda s, t: nnx.merge(gdef_u, s)(t))(st_u, toks))
    self.assertIn("prevent_cse=True", jaxpr_u)

    # Exact forward and gradient parity across prevent_cse=True (default), prevent_cse=False (opt-in), and no-remat.
    def _val_and_grad(model):
      return nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks).astype(jnp.float32) ** 2)))(model)

    l_def, g_def = _val_and_grad(m_default)
    l_cse_f, g_cse_f = _val_and_grad(m_cse_false)
    l_no, g_no = _val_and_grad(m_no_remat)

    np.testing.assert_allclose(float(l_def), float(l_cse_f), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(float(l_def), float(l_no), atol=1e-6, rtol=1e-6)
    _assert_trees_close(nnx.state(g_def, nnx.Param), nnx.state(g_cse_f, nnx.Param), atol=1e-5, rtol=1e-5)
    _assert_trees_close(nnx.state(g_def, nnx.Param), nnx.state(g_no, nnx.Param), atol=1e-5, rtol=1e-5)

  def test_fused_gdn_emits_out_proj_checkpoint_name(self):
    with allow_unsharded_construction():
      gdn = q38.Qwen3_8GatedDeltaNet(
          emb_dim=32,
          num_k_heads=2,
          num_v_heads=4,
          head_k_dim=8,
          head_v_dim=8,
          conv_kernel_size=4,
          chunk_size=16,
          output_gate_activation="sigmoid",
          kernel="tokamax_gdn",
          tokamax_fused_conv_gate=True,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(0),
      )
    x = jax.random.normal(jax.random.key(1), (1, 16, 32), dtype=jnp.float32)
    gd, st = nnx.split(gdn)
    closed = jax.make_jaxpr(lambda s, inp: nnx.merge(gd, s)(inp))(st, x)
    names = [eqn.params.get("name") for eqn in closed.jaxpr.eqns if eqn.primitive.name == "name"]
    self.assertIn("qkv_proj", names)
    self.assertIn("out_proj", names)

  # ---------------------------------------------------------------------------
  # 2. EP=1 in-shard_map FSDP expert weight AG/RS overlap + HLO ordering
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("fsdp_on_experts_3d_lean", True, True, True),
      ("fsdp_on_experts_3d_std", True, True, False),
      ("fsdp_on_experts_4d_lean", True, False, True),
      ("fsdp_hidden_3d_lean", False, True, True),
      ("fsdp_hidden_4d_std", False, False, False),
  )
  def test_ep1_in_shmap_fsdp_weight_collectives_parity_and_hlo(
      self, fsdp_on_experts: bool, gate_up_3d: bool, lean_dispatch: bool
  ):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
    e_num, emb_dim, mlp_dim, batch, seq_len, top_k = 16, 32, 16, 8, 4, 2
    k0, k1, k2, k3 = jax.random.split(jax.random.key(17), 4)
    x = jax.random.normal(k0, (batch, seq_len, emb_dim), dtype=jnp.bfloat16)
    logits = jax.random.normal(k1, (batch, seq_len, e_num), dtype=jnp.float32)
    vals, idx = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), top_k)
    weights = (vals / jnp.sum(vals, axis=-1, keepdims=True)).astype(jnp.bfloat16)
    gu_shape = (e_num, emb_dim, 2 * mlp_dim) if gate_up_3d else (e_num, emb_dim, 2, mlp_dim)
    w_gu = jax.random.normal(k2, gu_shape, dtype=jnp.bfloat16) * 0.1
    w_dn = jax.random.normal(k3, (e_num, mlp_dim, emb_dim), dtype=jnp.bfloat16) * 0.1

    if fsdp_on_experts:
      gu_spec = P("fsdp", None, None) if gate_up_3d else P("fsdp", None, None, None)
      dn_spec = P("fsdp", None, None)
      expected_gu_shard = (e_num // 8, *gu_shape[1:])
      expected_dn_shard = (e_num // 8, mlp_dim, emb_dim)
    else:
      gu_spec = P(None, "fsdp", None) if gate_up_3d else P(None, "fsdp", None, None)
      dn_spec = P(None, None, "fsdp")
      expected_gu_shard = (e_num, emb_dim // 8, *gu_shape[2:])
      expected_dn_shard = (e_num, mlp_dim, emb_dim // 8)

    with jax.set_mesh(mesh):
      x_sh = jax.device_put(x, NamedSharding(mesh, P("fsdp", None, None)))
      w_sh = jax.device_put(weights, NamedSharding(mesh, P("fsdp", None, None)))
      idx_sh = jax.device_put(idx, NamedSharding(mesh, P("fsdp", None, None)))
      gu_sh = jax.device_put(w_gu, NamedSharding(mesh, gu_spec))
      dn_sh = jax.device_put(w_dn, NamedSharding(mesh, dn_spec))

      exec_pre = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch="fsdp",
          experts="expert",
          mlp="tensor",
          lean_dispatch=lean_dispatch,
      )
      exec_in = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch="fsdp",
          experts="expert",
          mlp="tensor",
          lean_dispatch=lean_dispatch,
          weight_fsdp="fsdp",
          weight_fsdp_on_experts=fsdp_on_experts,
      )

      def _loss(ex, x_i, w_i, idx_i, gu_i, dn_i):
        y = ex.fused(x_i, w_i, idx_i, gu_i, dn_i)
        return jnp.sum(y.astype(jnp.float32) ** 2)

      l_pre, g_pre = jax.jit(jax.value_and_grad(lambda *a: _loss(exec_pre, *a), argnums=(0, 3, 4)))(
          x_sh, w_sh, idx_sh, gu_sh, dn_sh
      )
      l_in, g_in = jax.jit(jax.value_and_grad(lambda *a: _loss(exec_in, *a), argnums=(0, 3, 4)))(
          x_sh, w_sh, idx_sh, gu_sh, dn_sh
      )

      np.testing.assert_allclose(float(l_in), float(l_pre), atol=1e-4, rtol=1e-4)
      _assert_trees_close(g_in, g_pre, atol=1e-4, rtol=1e-4)

      # Verify lowered HLO: weights enter shard_map sharded; 2 all-gathers in fwd + 2 reduce-scatters in bwd.
      hlo = (
          jax.jit(jax.value_and_grad(lambda *a: _loss(exec_in, *a), argnums=(0, 3, 4)))
          .lower(x_sh, w_sh, idx_sh, gu_sh, dn_sh)
          .as_text("hlo")
      )
      self.assertEqual(hlo.count("all-gather("), 2)
      self.assertEqual(hlo.count("reduce-scatter("), 2)
      gu_sh_str = f"bf16[{','.join(str(d) for d in expected_gu_shard)}]"
      dn_sh_str = f"bf16[{','.join(str(d) for d in expected_dn_shard)}]"
      self.assertIn(f"{gu_sh_str}", hlo)
      self.assertIn(f"{dn_sh_str}", hlo)

  def test_ep1_in_shmap_sparse_moe_block_with_remat_and_indivisible_fallback(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
    shd = DefaultSharding()

    # 1. Full Qwen3_8SparseMoeBlock under jax.checkpoint (remat_policy=full) parity: in-shmap vs pre-AG.
    cfg_pre = _mini_cfg(
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_gate_up_3d=True,
        moe_fsdp_on_experts=True,
        moe_gather_weights_in_shard_map=False,
        moe_lean_dispatch=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
    )
    cfg_in = _mini_cfg(
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_gate_up_3d=True,
        moe_fsdp_on_experts=True,
        moe_gather_weights_in_shard_map=True,
        moe_lean_dispatch=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
    )
    with jax.set_mesh(mesh):
      ex_pre = dataclasses_replace_lean(m3_moe.moe_from_config(cfg_pre, shd), lean=True)
      ex_in = dataclasses_replace_lean(m3_moe.moe_from_config(cfg_in, shd), lean=True)
      self.assertIsNone(ex_pre.weight_fsdp)
      self.assertIsNotNone(ex_in.weight_fsdp)
      self.assertTrue(ex_in.weight_fsdp_on_experts)

      blk_pre = q38.Qwen3_8SparseMoeBlock(
          emb_dim=32,
          moe_mlp_dim=16,
          num_experts=16,
          num_experts_per_tok=2,
          shared_expert_intermediate_size=16,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.bfloat16,
          sharding=shd,
          executor=ex_pre,
          gate_up_3d=True,
          fsdp_on_experts=True,
          rngs=nnx.Rngs(params=5),
      )
      blk_in = q38.Qwen3_8SparseMoeBlock(
          emb_dim=32,
          moe_mlp_dim=16,
          num_experts=16,
          num_experts_per_tok=2,
          shared_expert_intermediate_size=16,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.bfloat16,
          sharding=shd,
          executor=ex_in,
          gate_up_3d=True,
          fsdp_on_experts=True,
          rngs=nnx.Rngs(params=6),
      )
      nnx.update(blk_in, nnx.state(blk_pre, nnx.Param))
      x = jax.device_put(
          jax.random.normal(jax.random.key(9), (8, 4, 32), dtype=jnp.bfloat16),
          NamedSharding(mesh, P("fsdp", None, None)),
      )

      def _run_remat(blk, inp):
        gd, p, r = nnx.split(blk, nnx.Param, ...)

        @jax.jit
        def _step(params_in, x_in):
          def _loss(pp, xx):
            out = jax.checkpoint(
                lambda p_, x_: nnx.merge(gd, p_, r)(x_), policy=cp.nothing_saveable, prevent_cse=False
            )(pp, xx)
            return jnp.sum(out.astype(jnp.float32) ** 2)

          return jax.value_and_grad(_loss, argnums=(0, 1))(params_in, x_in)

        return _step(p, inp)

      l_pre, (gp_pre, gx_pre) = _run_remat(blk_pre, x)
      l_in, (gp_in, gx_in) = _run_remat(blk_in, x)
      np.testing.assert_allclose(float(l_in), float(l_pre), atol=1e-4, rtol=1e-4)
      _assert_trees_close(gx_in, gx_pre, atol=1e-4, rtol=1e-4)
      _assert_trees_close(gp_in, gp_pre, atol=1e-4, rtol=1e-4)

      # 2. Indivisible num_experts=4 < fsdp=8 with weight_fsdp_on_experts=True falls back cleanly without crashing.
      ex_indiv = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch="fsdp",
          experts="expert",
          mlp="tensor",
          lean_dispatch=True,
          weight_fsdp="fsdp",
          weight_fsdp_on_experts=True,
      )
      k0, k1, k2 = jax.random.split(jax.random.key(33), 3)
      w_gu_4 = jax.device_put(jax.random.normal(k0, (4, 32, 32), dtype=jnp.bfloat16) * 0.1, NamedSharding(mesh, P()))
      w_dn_4 = jax.device_put(jax.random.normal(k1, (4, 16, 32), dtype=jnp.bfloat16) * 0.1, NamedSharding(mesh, P()))
      idx_4 = jax.device_put(
          jax.random.randint(k2, (8, 4, 2), 0, 4, dtype=jnp.int32),
          NamedSharding(mesh, P("fsdp", None, None)),
      )
      w_4 = jax.device_put(jnp.full((8, 4, 2), 0.5, dtype=jnp.bfloat16), NamedSharding(mesh, P("fsdp", None, None)))
      out_4 = jax.jit(lambda: ex_indiv.fused(x, w_4, idx_4, w_gu_4, w_dn_4))()
      self.assertEqual(out_4.shape, x.shape)
      self.assertTrue(np.all(np.isfinite(np.asarray(out_4, dtype=np.float32))))

  # ---------------------------------------------------------------------------
  # 3. scan_cycle_unroll + hc_combine_and_pre_pallas + hoisted frozen PLE
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(
      ("unroll2_no_peel", 2, False),
      ("unroll3_no_peel", 3, False),
      ("unroll2_peel", 2, True),
  )
  def test_scan_cycle_unroll_with_hc_pallas_and_ple_parity(self, unroll: int, peel: bool):
    common = dict(
        num_decoder_layers=16,  # 4 cycles
        scan_layers=True,
        hc_kernel="pallas",
        use_ple_layer=True,
        ple_freeze_table=True,
        ple_peel_first_cycle=peel,
        dtype="float32",
        weight_dtype="float32",
    )
    with allow_unsharded_construction():
      m_u1 = q38.Qwen3_8FlashNextModel(_mini_cfg(scan_cycle_unroll=1, **common), rngs=nnx.Rngs(0))
      m_uk = q38.Qwen3_8FlashNextModel(_mini_cfg(scan_cycle_unroll=unroll, **common), rngs=nnx.Rngs(1))
    nnx.update(m_uk, nnx.state(m_u1))

    m_u1.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
    m_uk.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))

    toks = jax.random.randint(jax.random.key(42), (1, 8), 0, 64)
    seg = jnp.ones((1, 8), dtype=jnp.int32)

    def _run(model):
      return nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks, decoder_segment_ids=seg) ** 2)))(model)

    l1, g1 = _run(m_u1)
    lk, gk = _run(m_uk)
    np.testing.assert_allclose(float(lk), float(l1), atol=1e-5, rtol=1e-5)
    _assert_trees_close(nnx.state(gk, nnx.Param), nnx.state(g1, nnx.Param), atol=1e-4, rtol=1e-4)

  def test_ple_embedding_hoisted_outside_gdn1_checkpoint_parity_and_jaxpr(self):
    cfg_scan = _mini_cfg(num_decoder_layers=8, scan_layers=True, use_ple_layer=True, ple_freeze_table=True)
    cfg_unsc = _mini_cfg(num_decoder_layers=8, scan_layers=False, use_ple_layer=True, ple_freeze_table=True)

    with allow_unsharded_construction():
      m_unsc = q38.Qwen3_8FlashNextModel(cfg_unsc, rngs=nnx.Rngs(0))
      m_scan = q38.Qwen3_8FlashNextModel(cfg_scan, rngs=nnx.Rngs(1))
    q38.copy_unscanned_to_scanned(m_unsc, m_scan)

    m_unsc.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
    m_scan.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))

    toks = jax.random.randint(jax.random.key(11), (1, 8), 0, cfg_scan.vocab_size)
    seg = jnp.ones((1, 8), dtype=jnp.int32)

    # Check jaxpr: `gather` on frozen `ngram_embedding` happens at top level BEFORE `scan` (not inside `remat2`).
    gd_s, st_s = nnx.split(m_scan.decoder)
    dec_jaxpr = jax.make_jaxpr(lambda s, t, sg: nnx.merge(gd_s, s)(t, decoder_segment_ids=sg))(st_s, toks, seg).jaxpr
    scan_eqns = [e for e in dec_jaxpr.eqns if e.primitive.name == "scan"]
    self.assertLen(scan_eqns, 1)
    ple_vocab = m_scan.decoder.ple.ple_embedding.padded_vocab_size
    ple_head_dim = cfg_scan.ple_embed_dim // ((cfg_scan.ngram_size - 1) * cfg_scan.heads_per_ngram)
    ple_table_sig = f"f32[{ple_vocab},{ple_head_dim}]"
    # The frozen PLE table must not appear inside the scanned body's jaxpr at all!
    self.assertNotIn(ple_table_sig, str(scan_eqns[0].params["jaxpr"]))

    # Verify exact forward & grad parity between scanned (hoisted PLE) and unscanned (reference) + no-remat.
    with allow_unsharded_construction():
      m_ref = q38.Qwen3_8FlashNextModel(cfg_unsc, rngs=nnx.Rngs(2))
    nnx.update(m_ref, nnx.state(m_unsc))

    def _eval(model):
      return nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks, decoder_segment_ids=seg) ** 2)))(model)

    l_ref, g_ref = _eval(m_ref)
    l_unsc, g_unsc = _eval(m_unsc)
    l_scan, _ = _eval(m_scan)
    np.testing.assert_allclose(float(l_scan), float(l_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(float(l_unsc), float(l_ref), atol=1e-5, rtol=1e-5)
    _assert_trees_close(nnx.state(g_unsc, nnx.Param), nnx.state(g_ref, nnx.Param), atol=1e-5, rtol=1e-5)

  # ---------------------------------------------------------------------------
  # 4. Explicit param_metadata for non-MoE params + indivisible moe_fsdp_on_experts guard
  # ---------------------------------------------------------------------------

  def test_explicit_param_metadata_sharding_and_indivisible_moe_fsdp_guard(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)

    cfg = _mini_cfg(
        emb_dim=32,
        mlp_dim=16,
        moe_mlp_dim=16,
        vocab_size=64,
        num_decoder_layers=8,
        num_experts=16,
        scan_layers=True,
        use_ple_layer=True,
        mtp_num_layers=1,
        moe_gate_up_3d=True,
        moe_fsdp_on_experts=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
    )
    with jax.set_mesh(mesh):
      abs_model = nnx.eval_shape(lambda: q38.Qwen3_8FlashNextModel(cfg, mesh=mesh, rngs=nnx.Rngs(0)))
      abs_state = nnx.state(abs_model, nnx.Param)
      named_shd = mt_sharding.nnx_construct_named_sharding(abs_state, mesh)
      final_shd = mt_sharding.apply_m3_default_named_sharding(abs_state, named_shd, mesh)

    def _spec_by_suffix(suffix: str) -> list[tuple[str, P]]:
      out = []
      for path, leaf in jax.tree_util.tree_leaves_with_path(final_shd, is_leaf=lambda x: isinstance(x, nnx.Variable)):
        key = ".".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
        if key.endswith(suffix):
          spec = mt_sharding.remove_size_one_mesh_axis(leaf.get_value().spec, mesh)
          out.append((key, spec))
      return out

    # 1. All 1D norm scales, A_log, and dt_bias (including scanned cycles!) must be replicated (all-None).
    for suffix in ("scale", "A_log", "dt_bias"):
      matches = _spec_by_suffix(suffix)
      self.assertNotEmpty(matches, f"Expected parameters ending in {suffix!r}")
      for key, spec in matches:
        self.assertTrue(
            all(ax is None for ax in spec),
            f"Expected {key} to be replicated, got {spec}",
        )

    # 2. lm_head shards on embed under DefaultSharding (vocab -> tensor=1, embed -> fsdp).
    lm_matches = _spec_by_suffix("lm_head.kernel")
    self.assertLen(lm_matches, 1)
    self.assertEqual(lm_matches[0][1], P("fsdp", None))

    # 3. token_embedder shards on embed under DefaultSharding (vocab -> tensor=1, embed -> fsdp).
    tok_matches = _spec_by_suffix("token_embedder.embedding")
    self.assertLen(tok_matches, 1)
    self.assertEqual(tok_matches[0][1], P(None, "fsdp"))

    # 4. shared_expert.down_proj shards on emb_dim (last dim), NOT mlp_dim (second-to-last dim).
    down_matches = _spec_by_suffix("shared_expert.down_proj.kernel")
    self.assertNotEmpty(down_matches)
    for key, spec in down_matches:
      self.assertEqual(spec[-1], "fsdp", f"Expected {key} sharded on emb_dim (last axis), got {spec}")
      self.assertIsNone(spec[-2], f"Expected {key} unsharded on mlp_dim, got {spec}")

    # 5. Expert weights with moe_fsdp_on_experts=True shard on the expert axis (axis 1 when scanned).
    gu_matches = _spec_by_suffix("experts.gate_up_proj")
    self.assertNotEmpty(gu_matches)
    for key, spec in gu_matches:
      if "cycles" in key:
        self.assertEqual(spec, P(None, "fsdp", None, None))
      else:
        self.assertEqual(spec, P("fsdp", None, None))

    # 6. Indivisible moe_fsdp_on_experts guard: E=4 < FSDP=8 must NOT crash either at construction or sharding.
    indiv_var = nnx.Param(
        jax.ShapeDtypeStruct((4, 32, 32), jnp.bfloat16),
        out_sharding=P("fsdp", None, None),
        eager_sharding=False,
    )
    sharded_indiv = mt_sharding.get_nnx_var_named_sharding_with_scan_axis(indiv_var, mesh)
    self.assertEqual(sharded_indiv.get_value().spec, P(None, None, None))

    cfg_indiv = _mini_cfg(
        emb_dim=32,
        mlp_dim=16,
        moe_mlp_dim=16,
        vocab_size=64,
        num_decoder_layers=4,
        num_experts=4,
        num_experts_per_tok=2,
        scan_layers=True,
        moe_gate_up_3d=True,
        moe_fsdp_on_experts=True,
        moe_gather_weights_in_shard_map=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
    )
    with jax.set_mesh(mesh):
      m_indiv = q38.Qwen3_8FlashNextModel(cfg_indiv, mesh=mesh, rngs=nnx.Rngs(0))
      toks = jax.device_put(jnp.ones((8, 4), dtype=jnp.int32), NamedSharding(mesh, P("fsdp", None)))
      logits = nnx.jit(lambda m, t: m(t))(m_indiv, toks)
      self.assertEqual(logits.shape, (8, 4, 64))
      self.assertTrue(np.all(np.isfinite(np.asarray(logits))))

  # ---------------------------------------------------------------------------
  # 5. vocab_tiling_ag_once dead token_embedder AG fix
  # ---------------------------------------------------------------------------

  def test_vocab_tiling_ag_once_omits_token_embedder_for_untied_lm_head(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)

    cfg = _mini_cfg(
        num_decoder_layers=4,
        scan_layers=False,
        mtp_num_layers=1,
        tie_word_embeddings=False,
        logits_via_embedding=False,
        vocab_size=64,
        emb_dim=32,
    )
    with jax.set_mesh(mesh):
      model = q38.Qwen3_8FlashNextModel(cfg, mesh=mesh, rngs=nnx.Rngs(0))

    # Unit check on path-key filter: untied omits token_embedder/shared_embedding; tied keeps them.
    untied_keys = pre_train_tiled_ce._output_head_path_keys(model)
    self.assertIn("lm_head", untied_keys)
    self.assertNotIn("token_embedder", untied_keys)
    self.assertNotIn("shared_embedding", untied_keys)

    tied_dummy = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True), lm_head=None)
    tied_keys = pre_train_tiled_ce._output_head_path_keys(tied_dummy)
    self.assertIn("token_embedder", tied_keys)

    # Full numerical parity + HLO verification under vocab_tiling_ag_once=True on 8-device FSDP mesh.
    vt_cfg = SimpleNamespace(
        enable_dropout=False,
        shard_mode=ShardMode.AUTO,
        debug_sharding=False,
        vocab_tiling_ag_once=True,
        num_vocab_tiling=2,
        z_loss_multiplier=0.0,
        mtp_vocab_tiling=True,
        load_balance_loss_weight=0.001,
        mtp_loss_scaling_factor=0.1,
    )
    toks = jax.device_put(
        jax.random.randint(jax.random.key(5), (8, 4), 0, cfg.vocab_size, dtype=jnp.int32),
        NamedSharding(mesh, P("fsdp", None)),
    )
    targets = jax.device_put(
        jax.random.randint(jax.random.key(6), (8, 4), 0, cfg.vocab_size, dtype=jnp.int32),
        NamedSharding(mesh, P("fsdp", None)),
    )
    with jax.set_mesh(mesh), logical_axis_rules(
        (
            ("activation_embed_and_logits_batch", "fsdp"),
            ("activation_embed_and_logits_batch_sequence", "fsdp"),
            ("activation_length", None),
            ("activation_embed", None),
            ("activation_vocab", None),
            ("num_tile", None),
        )
    ):
      ref_loss, ref_grads = nnx.jit(
          nnx.value_and_grad(lambda m: q38.compute_total_loss(m, toks, targets, use_mtp=True)[0])
      )(model)
      vt_loss, vt_grads = nnx.jit(
          nnx.value_and_grad(
              lambda m: pre_train_tiled_ce.tiled_cross_entropy(
                  m, toks, targets, config=vt_cfg, loss_module=q38, use_mtp=True, z_loss_multiplier=0.0
              ).total_loss
          )
      )(model)

      np.testing.assert_allclose(float(vt_loss), float(ref_loss), atol=1e-4, rtol=1e-4)
      _assert_trees_close(nnx.state(vt_grads, nnx.Param), nnx.state(ref_grads, nnx.Param), atol=1e-4, rtol=1e-4)

      # Verify nnx.split inside vocab_tiling_nnx_loss with untied keys contains ONLY lm_head (never token_embedder).
      from maxtext.utils import vocabulary_tiling  # pylint: disable=import-outside-toplevel
      import functools  # pylint: disable=import-outside-toplevel

      _, head_params, _, _ = nnx.split(
          model,
          functools.partial(vocabulary_tiling._is_output_head_param_path, path_keys=untied_keys),
          nnx.Param,
          ...,
      )
      head_paths = [
          ".".join(str(getattr(k, "key", getattr(k, "name", k))) for k in path)
          for path, _ in jax.tree_util.tree_leaves_with_path(head_params, is_leaf=lambda x: isinstance(x, nnx.Variable))
      ]
      self.assertEqual(head_paths, ["lm_head.kernel"])

  # ---------------------------------------------------------------------------
  # 6. EP > 1 packed stable sort + precomputed inv_perm dispatch parity
  # ---------------------------------------------------------------------------

  @parameterized.named_parameters(("unbounded", 0.0), ("bounded_overflow", 1.25))
  def test_ep_gt1_packed_sort_and_inv_perm_parity(self, dbf: float):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=4, expert=2, tensor=1, data=1)
    e_num, emb_dim, mlp_dim, batch, seq_len, top_k = 8, 16, 12, 8, 4, 2
    k0, k1, k2, k3 = jax.random.split(jax.random.key(21), 4)
    x = jax.random.normal(k0, (batch, seq_len, emb_dim), dtype=jnp.float32)
    # Skew routing logits so bounded_overflow triggers overflow rounds.
    logits = jax.random.normal(k1, (batch, seq_len, e_num), dtype=jnp.float32)
    logits = logits.at[..., :2].add(3.0)
    vals, idx = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), top_k)
    weights = vals / jnp.sum(vals, axis=-1, keepdims=True)
    w_gu = jax.random.normal(k2, (e_num, emb_dim, 2 * mlp_dim), dtype=jnp.float32) * 0.1
    w_dn = jax.random.normal(k3, (e_num, mlp_dim, emb_dim), dtype=jnp.float32) * 0.1

    ref_exec = m3_moe.RAGGED_DOT
    l_ref, g_ref = jax.jit(
        jax.value_and_grad(lambda x_, gu_, dn_: jnp.sum(ref_exec.fused(x_, weights, idx, gu_, dn_) ** 2), argnums=(0, 1, 2))
    )(x, w_gu, w_dn)

    ep_exec = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=dbf,
    )
    with jax.set_mesh(mesh):
      x_sh = jax.device_put(x, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      w_sh = jax.device_put(weights, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      idx_sh = jax.device_put(idx, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      gu_sh = jax.device_put(w_gu, NamedSharding(mesh, P("expert", None, None)))
      dn_sh = jax.device_put(w_dn, NamedSharding(mesh, P("expert", None, None)))
      l_ep, g_ep = jax.jit(
          jax.value_and_grad(
              lambda x_, gu_, dn_: jnp.sum(ep_exec.fused(x_, w_sh, idx_sh, gu_, dn_) ** 2), argnums=(0, 1, 2)
          )
      )(x_sh, gu_sh, dn_sh)

    np.testing.assert_allclose(float(l_ep), float(l_ref), atol=1e-4, rtol=1e-4)
    _assert_trees_close(g_ep, g_ref, atol=1e-4, rtol=1e-4)

  # ---------------------------------------------------------------------------
  # 7. Lossless 4D -> 3D gate_up_proj checkpoint restore (moe_gate_up_3d=true)
  # ---------------------------------------------------------------------------

  def test_checkpoint_restore_4d_gate_up_to_3d_scanned_and_unscanned(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    import sys  # pylint: disable=import-outside-toplevel
    import tempfile  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel

    stubbed = []
    for mod_name in (
        "drjax",
        "maxtext.common.grain_utility",
        "maxtext.common.snapshotting",
        "maxtext.input_pipeline.multihost_dataloading",
        "maxtext.input_pipeline.synthetic_data_processing",
        "maxtext.checkpoint_conversion.utils.load_dynamic",
        "maxtext.checkpoint_conversion.utils",
    ):
      if mod_name not in sys.modules:
        try:
          __import__(mod_name)
        except ImportError:
          stub = types.ModuleType(mod_name)
          if mod_name.endswith("load_dynamic"):
            stub.load_safetensors_dynamic_state = None
          elif mod_name.endswith(".utils"):
            ld = types.ModuleType("maxtext.checkpoint_conversion.utils.load_dynamic")
            ld.load_safetensors_dynamic_state = None
            stub.load_dynamic = ld
          elif mod_name.endswith("multihost_dataloading"):
            stub.MultiHostDataLoadIterator = object
          elif mod_name.endswith("synthetic_data_processing"):
            stub.PlaceHolderDataIterator = object
          sys.modules[mod_name] = stub
          stubbed.append(mod_name)
    try:
      from maxtext.common import checkpointing  # pylint: disable=import-outside-toplevel

      mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
      k0, k1, k2 = jax.random.split(jax.random.key(77), 3)
      gu_unscanned_4d = jax.random.normal(k0, (16, 16, 2, 8), dtype=jnp.bfloat16)
      gu_scanned_5d = jax.random.normal(k1, (2, 16, 16, 2, 8), dtype=jnp.bfloat16)
      dn_3d = jax.random.normal(k2, (16, 8, 16), dtype=jnp.bfloat16)

      with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = f"{tmpdir}/ckpt/0"
        params_4d = {
            "params": {
                "cycle_0": {"experts": {"gate_up_proj": gu_unscanned_4d, "down_proj": dn_3d}},
                "cycles": {"experts": {"gate_up_proj": gu_scanned_5d}},
            }
        }
        checkpointing.save_params_to_path(ckpt_dir, params_4d, use_ocdbt=True, use_zarr3=True)

        want_3d = {
            "params": {
                "cycle_0": {
                    "experts": {
                        "gate_up_proj": jax.ShapeDtypeStruct(
                            (16, 16, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("fsdp", None, None))
                        ),
                        "down_proj": jax.ShapeDtypeStruct(
                            (16, 8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("fsdp", None, None))
                        ),
                    }
                },
                "cycles": {
                    "experts": {
                        "gate_up_proj": jax.ShapeDtypeStruct(
                            (2, 16, 16, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "fsdp", None, None))
                        ),
                    }
                },
            }
        }
        restored = checkpointing.load_params_from_path(
            f"{ckpt_dir}/items", want_3d, checkpoint_storage_concurrent_gb=4, use_ocdbt=True, use_zarr3=True
        )
        got_unscanned = restored["params"]["cycle_0"]["experts"]["gate_up_proj"]
        got_scanned = restored["params"]["cycles"]["experts"]["gate_up_proj"]
        self.assertEqual(got_unscanned.shape, (16, 16, 16))
        self.assertEqual(got_scanned.shape, (2, 16, 16, 16))
        self.assertEqual(got_unscanned.sharding, NamedSharding(mesh, P("fsdp", None, None)))
        self.assertEqual(got_scanned.sharding, NamedSharding(mesh, P(None, "fsdp", None, None)))
        np.testing.assert_array_equal(
            np.asarray(got_unscanned, dtype=np.float32),
            np.asarray(gu_unscanned_4d.reshape(16, 16, 16), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(got_scanned, dtype=np.float32),
            np.asarray(gu_scanned_5d.reshape(2, 16, 16, 16), dtype=np.float32),
        )

        # Also verify the NNX `nnx.State` restore path used by Qwen3.8 `train.py`.
        nnx_want = nnx.State({
            "cycle_0": {
                "experts": {
                    "gate_up_proj": nnx.VariableState(
                        type=nnx.Param,
                        value=jax.ShapeDtypeStruct(
                            (16, 16, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("fsdp", None, None))
                        ),
                    ),
                    "down_proj": nnx.VariableState(
                        type=nnx.Param,
                        value=jax.ShapeDtypeStruct(
                            (16, 8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("fsdp", None, None))
                        ),
                    ),
                }
            },
            "cycles": {
                "experts": {
                    "gate_up_proj": nnx.VariableState(
                        type=nnx.Param,
                        value=jax.ShapeDtypeStruct(
                            (2, 16, 16, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "fsdp", None, None))
                        ),
                    ),
                }
            },
        })
        restored_nnx = checkpointing.load_params_from_path(
            f"{ckpt_dir}/items", nnx_want, checkpoint_storage_concurrent_gb=4, use_ocdbt=True, use_zarr3=True
        )
        np.testing.assert_array_equal(
            np.asarray(restored_nnx["cycle_0"]["experts"]["gate_up_proj"].value, dtype=np.float32),
            np.asarray(gu_unscanned_4d.reshape(16, 16, 16), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(restored_nnx["cycles"]["experts"]["gate_up_proj"].value, dtype=np.float32),
            np.asarray(gu_scanned_5d.reshape(2, 16, 16, 16), dtype=np.float32),
        )
    finally:
      for mod_name in stubbed:
        sys.modules.pop(mod_name, None)

  # ---------------------------------------------------------------------------
  # 8. QSA Pallas TPU default b_q=64 (g_chunk=12) & CLI override
  # ---------------------------------------------------------------------------

  def test_qsa_pallas_default_bq64_and_override(self):
    from maxtext.m3.models.qwen3_8_flash_next import qsa_pallas  # pylint: disable=import-outside-toplevel

    self.assertEqual(qsa_pallas._default_block_sizes(4096, 256, interpret=False), (64, 256))
    self.assertEqual(qsa_pallas._pick_g_chunk(12, 64, target_m=768), 12)

    # End-to-end Qwen3_8SparseAttention with explicit pallas_block_q=32 matches JAX reference.
    b, s, emb = 2, 128, 128
    attn_kw = dict(
        emb_dim=emb,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        mrope_section=(4, 2, 2),
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=128,
        token_budget=64,
        compress_ratio=4,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        attention_kernel="flash",
    )
    with allow_unsharded_construction():
      ref_mod = q38.Qwen3_8SparseAttention(**attn_kw, block_sparse_kernel="jax", rngs=nnx.Rngs(0))
      pal_mod = q38.Qwen3_8SparseAttention(
          **attn_kw, block_sparse_kernel="pallas", pallas_block_q=32, rngs=nnx.Rngs(0)
      )
    k0, _ = jax.random.split(jax.random.key(91))
    x = jax.random.normal(k0, (b, s, emb), dtype=jnp.float32) * 0.2
    pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
    seg = jnp.concatenate([jnp.ones((b, 64), dtype=jnp.int32), jnp.full((b, 64), 2, dtype=jnp.int32)], axis=1)

    def _loss(mod, x_):
      return jnp.mean(mod(x_, pos, segment_ids=seg) ** 2)

    l_ref, g_ref = jax.value_and_grad(_loss, argnums=1)(ref_mod, x)
    l_pal, g_pal = jax.value_and_grad(_loss, argnums=1)(pal_mod, x)
    np.testing.assert_allclose(float(l_pal), float(l_ref), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(g_pal), np.asarray(g_ref), atol=2e-3, rtol=2e-3)

  # ---------------------------------------------------------------------------
  # 9. Custom device-save remat policy for 16c 8L B=7 (zero opt-barrier + grad parity)
  # ---------------------------------------------------------------------------

  def test_custom_remat_device_save_8l_parity(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    from maxtext.m3.infra import remat as m3_remat  # pylint: disable=import-outside-toplevel

    remat_cfg = SimpleNamespace(
        remat_policy="custom",
        tensors_on_device=("gdn_states", "context", "out_proj", "qkv_proj", "query_proj", "key_proj", "value_proj"),
        tensors_to_offload=(),
    )
    pol = m3_remat.resolve_policy(remat_cfg)
    self.assertIsNotNone(pol)
    self.assertIn("gdn_states", pol.saved_names)
    self.assertIn("context", pol.saved_names)
    self.assertIn("out_proj", pol.saved_names)

    cfg = _mini_cfg(
        num_decoder_layers=8,
        scan_layers=True,
        qwen38_scan_remat_prevent_cse=False,
        moe_gate_up_3d=True,
    )
    with allow_unsharded_construction():
      model_full = q38.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(0))
      model_cust = q38.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(1))
    nnx.update(model_cust, nnx.state(model_full, nnx.Param))
    model_full.decoder.set_remat(m3_remat.resolve_policy(SimpleNamespace(remat_policy="full")))
    model_cust.decoder.set_remat(pol)

    toks = jax.random.randint(jax.random.key(17), (2, 16), 0, cfg.vocab_size, dtype=jnp.int32)
    lf, gf = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks).astype(jnp.float32) ** 2)))(model_full)
    lc, gc = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(toks).astype(jnp.float32) ** 2)))(model_cust)
    np.testing.assert_allclose(float(lc), float(lf), atol=1e-4, rtol=1e-4)
    _assert_trees_close(gc, gf, atol=2e-3, rtol=2e-3)

  # ---------------------------------------------------------------------------
  # 10. Review regressions: P0 grad clipping, P1 sharding, P2 EP+FSDP, P3 items
  # ---------------------------------------------------------------------------

  def test_apply_gradient_clipping_with_norm_all_cases(self):
    import sys  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel

    stubbed = []
    for mod_name in (
        "drjax",
        "grain",
        "huggingface_hub",
        "transformers",
        "PIL",
        "maxtext.common.grain_utility",
        "maxtext.common.snapshotting",
        "maxtext.input_pipeline.multihost_dataloading",
        "maxtext.input_pipeline.synthetic_data_processing",
        "maxtext.checkpoint_conversion.utils.load_dynamic",
        "maxtext.checkpoint_conversion.utils",
    ):
      if mod_name not in sys.modules:
        try:
          __import__(mod_name)
        except ImportError:
          stub = types.ModuleType(mod_name)
          if mod_name == "transformers":
            stub.__version__ = "4.49.0"
          elif mod_name == "PIL":
            stub.Image = types.ModuleType("PIL.Image")
          elif mod_name.endswith("load_dynamic"):
            stub.load_safetensors_dynamic_state = None
          elif mod_name.endswith(".utils"):
            ld = types.ModuleType("maxtext.checkpoint_conversion.utils.load_dynamic")
            ld.load_safetensors_dynamic_state = None
            stub.load_dynamic = ld
          elif mod_name.endswith("multihost_dataloading"):
            stub.MultiHostDataLoadIterator = object
          elif mod_name.endswith("synthetic_data_processing"):
            stub.PlaceHolderDataIterator = object
          sys.modules[mod_name] = stub
          stubbed.append(mod_name)
    try:
      from maxtext.utils import max_utils, maxtext_utils  # pylint: disable=import-outside-toplevel

      OVERWRITE_WITH_GRADIENT = maxtext_utils.OVERWRITE_WITH_GRADIENT

      thr = 1.0
      # 1. Normal clipped (> threshold)
      g_clip = {"a": jnp.array([3.0, 4.0], dtype=jnp.float32)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_clip, None, thr)
      ref = maxtext_utils.apply_gradient_clipping(g_clip, None, thr)
      _assert_trees_close(out, ref, atol=1e-6, rtol=1e-6)
      np.testing.assert_allclose(float(raw_n), 5.0, atol=1e-6)
      np.testing.assert_allclose(float(clip_n), float(max_utils.l2norm_pytree(ref)), atol=1e-6)

      # 2. Unclipped (< threshold)
      g_unclip = {"a": jnp.array([0.3, 0.4], dtype=jnp.float32)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_unclip, None, thr)
      ref = maxtext_utils.apply_gradient_clipping(g_unclip, None, thr)
      _assert_trees_close(out, ref, atol=1e-6, rtol=1e-6)
      np.testing.assert_allclose(float(raw_n), 0.5, atol=1e-6)
      np.testing.assert_allclose(float(clip_n), 0.5, atol=1e-6)

      # 3. Zero gradients
      g_zero = {"a": jnp.zeros((4,), dtype=jnp.float32)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_zero, None, thr)
      np.testing.assert_array_equal(np.asarray(out["a"]), np.zeros((4,), dtype=np.float32))
      self.assertEqual(float(raw_n), 0.0)
      self.assertEqual(float(clip_n), 0.0)

      # 4. Inf overflow: clipped_norm MUST be NaN (never finite threshold) so skip_step_on_spikes catches it.
      g_inf = {"a": jnp.array([jnp.inf, 1.0], dtype=jnp.float32)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_inf, None, thr)
      self.assertTrue(bool(jnp.isinf(raw_n)))
      self.assertTrue(bool(jnp.isnan(clip_n)))
      self.assertFalse(bool(jnp.isfinite(clip_n)))
      self.assertTrue(bool(jnp.isnan(out["a"][0])))

      # 5. NaN gradients
      g_nan = {"a": jnp.array([jnp.nan, 1.0], dtype=jnp.float32)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_nan, None, thr)
      self.assertTrue(bool(jnp.isnan(raw_n)))
      self.assertTrue(bool(jnp.isnan(clip_n)))

      # 6. BF16 gradients
      g_bf16 = {"a": jnp.array([3.0, 4.0], dtype=jnp.bfloat16)}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_bf16, None, thr)
      ref = maxtext_utils.apply_gradient_clipping(g_bf16, None, thr)
      self.assertEqual(out["a"].dtype, jnp.bfloat16)
      _assert_trees_close(out, ref, atol=1e-2, rtol=1e-2)
      np.testing.assert_allclose(float(clip_n), 1.0, atol=1e-2)

      # 7. OVERWRITE_WITH_GRADIENT present -> returns (grads, None, None) and preserves raw_grads key.
      fp8_stats = {"amax": jnp.array([2.0], dtype=jnp.float32)}
      g_owg = {"a": jnp.array([3.0, 4.0], dtype=jnp.float32), OVERWRITE_WITH_GRADIENT: fp8_stats}
      out, raw_n, clip_n = maxtext_utils.apply_gradient_clipping_with_norm(g_owg, None, thr)
      self.assertIsNone(raw_n)
      self.assertIsNone(clip_n)
      self.assertIn(OVERWRITE_WITH_GRADIENT, g_owg)
      self.assertIn(OVERWRITE_WITH_GRADIENT, out)
      np.testing.assert_allclose(np.asarray(out["a"]), np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)
    finally:
      for mod_name in stubbed:
        sys.modules.pop(mod_name, None)

  def test_apply_m3_default_named_sharding_unscanned_2d_and_scanned_1d(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
    rep = NamedSharding(mesh, P(None, None))

    def _var(shape, out_spec):
      v = nnx.VariableState(
          type=nnx.Param,
          value=jax.ShapeDtypeStruct(shape, jnp.float32),
      )
      v.set_metadata("out_sharding", out_spec)
      return v

    abs_state = nnx.State({
        "glm5_tp1_kernel": _var((32, 32), P(None, None)),
        "indivisible_2d": _var((32, 6), P(None, "fsdp")),
        "vmap_1d_norm": _var((3, 32), P(None)),
        "cycles": {"norm_scale": _var((3, 32), P(None, None))},
    })
    ns_state = nnx.State({
        "glm5_tp1_kernel": nnx.VariableState(type=nnx.Param, value=rep),
        "indivisible_2d": nnx.VariableState(type=nnx.Param, value=rep),
        "vmap_1d_norm": nnx.VariableState(type=nnx.Param, value=rep),
        "cycles": {"norm_scale": nnx.VariableState(type=nnx.Param, value=rep)},
    })
    out = mt_sharding.apply_m3_default_named_sharding(abs_state, ns_state, mesh)
    self.assertEqual(out["glm5_tp1_kernel"].value.spec, P("fsdp", None))
    self.assertEqual(out["indivisible_2d"].value.spec, P("fsdp", None))
    self.assertEqual(out["vmap_1d_norm"].value.spec, P(None, None))
    self.assertEqual(out["cycles"]["norm_scale"].value.spec, P(None, None))

  def test_ep_gt1_fsdp_on_experts_in_shmap_spec_parity(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=4, expert=2, tensor=1, data=1)
    rules = (
        ("batch", ("data", "fsdp", "expert")),
        ("embed", ("fsdp", "expert")),
        ("experts", "expert"),
        ("expert_embed", "fsdp"),
        ("expert_mlp", "tensor"),
        ("mlp", "tensor"),
    )
    cfg = _mini_cfg(
        num_experts=16,
        emb_dim=32,
        moe_mlp_dim=16,
        moe_gate_up_3d=True,
        moe_fsdp_on_experts=True,
        moe_gather_weights_in_shard_map=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
    )
    with jax.set_mesh(mesh), logical_axis_rules(rules):
      exec_ep = m3_moe.moe_from_config(cfg, DefaultSharding())
      self.assertFalse(exec_ep.weight_fsdp_on_experts)
      self.assertEqual(exec_ep.weight_fsdp, "fsdp")
      self.assertEqual(exec_ep.experts, "expert")

      experts = q38.Qwen3_8Experts(
          num_experts=16,
          emb_dim=32,
          moe_mlp_dim=16,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          sharding=DefaultSharding(),
          executor=exec_ep,
          gate_up_3d=True,
          fsdp_on_experts=True,
          gather_weights_in_shard_map=True,
          rngs=nnx.Rngs(0),
      )
      self.assertEqual(experts.gate_up_proj.get_metadata()["out_sharding"], P("expert", "fsdp", None))
      self.assertEqual(experts.down_proj.get_metadata()["out_sharding"], P("expert", "tensor", "fsdp"))

      # Forward + backward parity vs RAGGED_DOT without resharding expert weights.
      k0, k1, k2 = jax.random.split(jax.random.key(55), 3)
      x = jax.random.normal(k0, (8, 4, 32), dtype=jnp.float32) * 0.2
      idx = jax.random.randint(k1, (8, 4, 2), 0, 16, dtype=jnp.int32)
      w = jax.nn.softmax(jax.random.normal(k2, (8, 4, 2), dtype=jnp.float32), axis=-1)
      gu = jax.device_put(experts.gate_up_proj.value, NamedSharding(mesh, P("expert", "fsdp", None)))
      dn = jax.device_put(experts.down_proj.value, NamedSharding(mesh, P("expert", None, "fsdp")))
      x_sh = jax.device_put(x, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      w_sh = jax.device_put(w, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      idx_sh = jax.device_put(idx, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))

      l_ep, g_ep = jax.jit(
          jax.value_and_grad(lambda x_, gu_, dn_: jnp.sum(exec_ep.fused(x_, w_sh, idx_sh, gu_, dn_) ** 2), argnums=(0, 1, 2))
      )(x_sh, gu, dn)
      l_ref, g_ref = jax.jit(
          jax.value_and_grad(
              lambda x_, gu_, dn_: jnp.sum(m3_moe.RAGGED_DOT.fused(x_, w, idx, gu_, dn_) ** 2), argnums=(0, 1, 2)
          )
      )(x, experts.gate_up_proj.value, experts.down_proj.value)
      np.testing.assert_allclose(float(l_ep), float(l_ref), atol=1e-4, rtol=1e-4)
      _assert_trees_close(g_ep, g_ref, atol=1e-4, rtol=1e-4)

  def test_hc_bwd2_single_grid_fp32_clamps_tb2_c(self):
    from maxtext.m3.models.qwen3_8_flash_next import hc_pallas  # pylint: disable=import-outside-toplevel

    b, s, k, e, r = 1, 128, 4, 256, 32
    keys = jax.random.split(jax.random.key(88), 6)
    x = jax.random.normal(keys[0], (b, s, k * e), dtype=jnp.float32) * 0.2
    bout = jax.random.normal(keys[1], (b, s, e), dtype=jnp.float32) * 0.2
    pinj = jax.nn.sigmoid(jax.random.normal(keys[2], (b, s, k), dtype=jnp.float32))
    g = jnp.ones((k * e,), dtype=jnp.float32)
    w_down = jax.random.normal(keys[3], (k * e, r), dtype=jnp.float32) * 0.05
    w_up = jax.random.normal(keys[4], (r, k * e), dtype=jnp.float32) * 0.05
    w_inject = jax.random.normal(keys[5], (k * e, k), dtype=jnp.float32) * 0.05

    def _run(single_grid, x_, bout_, pinj_, g_, wd_, wu_, wi_):
      x_mid, mixed, injw = hc_pallas.hc_combine_and_pre_pallas(
          x_,
          bout_,
          pinj_,
          g_,
          wd_,
          wu_,
          wi_,
          hc_count=k,
          eps=1e-6,
          dtype=jnp.float32,
          interpret=True,
          bwd2_single_grid=single_grid,
      )
      return jnp.mean(x_mid**2) + jnp.mean(mixed**2) + jnp.mean(injw**2)

    l_ref, g_ref = jax.value_and_grad(lambda *a: _run(False, *a), argnums=(0, 1, 2, 3, 4, 5, 6))(
        x, bout, pinj, g, w_down, w_up, w_inject
    )
    l_sg, g_sg = jax.value_and_grad(lambda *a: _run(True, *a), argnums=(0, 1, 2, 3, 4, 5, 6))(
        x, bout, pinj, g, w_down, w_up, w_inject
    )
    np.testing.assert_allclose(float(l_sg), float(l_ref), atol=1e-5, rtol=1e-5)
    _assert_trees_close(g_sg, g_ref, atol=1e-4, rtol=1e-4)

  def test_checkpoint_restore_4d_gate_up_memory_kind_and_dequant_order(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    import sys  # pylint: disable=import-outside-toplevel
    import tempfile  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel

    stubbed = []
    for mod_name in (
        "drjax",
        "maxtext.common.grain_utility",
        "maxtext.common.snapshotting",
        "maxtext.input_pipeline.multihost_dataloading",
        "maxtext.input_pipeline.synthetic_data_processing",
        "maxtext.checkpoint_conversion.utils.load_dynamic",
        "maxtext.checkpoint_conversion.utils",
    ):
      if mod_name not in sys.modules:
        try:
          __import__(mod_name)
        except ImportError:
          stub = types.ModuleType(mod_name)
          if mod_name.endswith("load_dynamic"):
            stub.load_safetensors_dynamic_state = None
          elif mod_name.endswith(".utils"):
            ld = types.ModuleType("maxtext.checkpoint_conversion.utils.load_dynamic")
            ld.load_safetensors_dynamic_state = None
            stub.load_dynamic = ld
          elif mod_name.endswith("multihost_dataloading"):
            stub.MultiHostDataLoadIterator = object
          elif mod_name.endswith("synthetic_data_processing"):
            stub.PlaceHolderDataIterator = object
          sys.modules[mod_name] = stub
          stubbed.append(mod_name)
    try:
      from maxtext.common import checkpointing  # pylint: disable=import-outside-toplevel

      mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
      # 1. memory_kind is preserved in _gate_up_4d_to_3d_restore_plan.
      target_sh = NamedSharding(mesh, P("fsdp", None, None), memory_kind="device")
      want_mk = {"gate_up_proj": jax.ShapeDtypeStruct((16, 16, 16), jnp.bfloat16, sharding=target_sh)}
      stored_mk = {"gate_up_proj": jax.ShapeDtypeStruct((16, 16, 2, 8), jnp.bfloat16)}
      plan = checkpointing._gate_up_4d_to_3d_restore_plan(want_mk, stored_mk)
      self.assertIn(("gate_up_proj",), plan)
      self.assertEqual(plan[("gate_up_proj",)][1].sharding.memory_kind, "device")

      # 2. 4D quantized weight + 4D scale dequantizes cleanly BEFORE 4D->3D reshape.
      k0, k1 = jax.random.split(jax.random.key(101))
      gu_q_4d = jax.random.normal(k0, (16, 16, 2, 8), dtype=jnp.bfloat16).astype(jnp.float8_e4m3fn)
      gu_scale_4d = jnp.abs(jax.random.normal(k1, (16, 1, 2, 1), dtype=jnp.float32)) + 0.1
      expected_bf16_3d = (gu_q_4d.astype(jnp.float32) * gu_scale_4d).astype(jnp.bfloat16).reshape(16, 16, 16)

      with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = f"{tmpdir}/ckpt_fp8/0"
        checkpointing.save_params_to_path(
            ckpt_dir,
            {"params": {"experts": {"gate_up_proj": gu_q_4d, "gate_up_proj_scale": gu_scale_4d}}},
            use_ocdbt=True,
            use_zarr3=True,
        )
        want_bf16_3d = {
            "params": {
                "experts": {
                    "gate_up_proj": jax.ShapeDtypeStruct(
                        (16, 16, 16), jnp.bfloat16, sharding=NamedSharding(mesh, P("fsdp", None, None))
                    )
                }
            }
        }
        restored = checkpointing.load_params_from_path(
            f"{ckpt_dir}/items", want_bf16_3d, checkpoint_storage_concurrent_gb=4, use_ocdbt=True, use_zarr3=True
        )
        got = restored["params"]["experts"]["gate_up_proj"]
        self.assertNotIn("gate_up_proj_scale", restored["params"]["experts"])
        self.assertEqual(got.shape, (16, 16, 16))
        self.assertEqual(got.dtype, jnp.bfloat16)
        np.testing.assert_allclose(
            np.asarray(got, dtype=np.float32), np.asarray(expected_bf16_3d, dtype=np.float32), atol=1e-2, rtol=1e-2
        )
    finally:
      for mod_name in stubbed:
        sys.modules.pop(mod_name, None)

  def test_moe_swiglu_hidden_cli_config_wired(self):
    from maxtext.configs import types as mt_types  # pylint: disable=import-outside-toplevel

    self.assertIn("moe_swiglu_hidden", mt_types.RematAndOffload.model_fields)
    self.assertIn("qwen38_scan_remat_prevent_cse", mt_types.Qwen3_8FlashNext.model_fields)
    self.assertTrue(mt_types.Qwen3_8FlashNext.model_fields["qwen38_scan_remat_prevent_cse"].default)

  def test_qsa_pallas_pre_tile_ne_tagged_skips_bwd_indexer_recompute(self):
    with allow_unsharded_construction():
      attn = q38.Qwen3_8SparseAttention(
          emb_dim=128,
          num_query_heads=4,
          num_kv_heads=2,
          head_dim=32,
          partial_rotary_factor=0.5,
          mrope_section=(4, 2, 2),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=128,
          token_budget=64,
          compress_ratio=4,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          attention_kernel="flash",
          block_sparse_kernel="pallas",
          pallas_block_q=32,
          rngs=nnx.Rngs(0),
      )
    x = jax.random.normal(jax.random.key(12), (2, 128, 128), dtype=jnp.float32) * 0.2
    pos = jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (2, 128))
    seg = jnp.ones((2, 128), dtype=jnp.int32)
    gdef, params, rest = nnx.split(attn, nnx.Param, ...)
    pol = cp.save_only_these_names("context", "qsa_packed_mask")

    def _loss(p, r, x_):
      y = jax.checkpoint(lambda p_, x__: nnx.merge(gdef, p_, r)(x__, pos, segment_ids=seg), policy=pol)(p, x_)
      return jnp.mean(y**2)

    jaxpr_txt = str(jax.make_jaxpr(jax.grad(_loss, argnums=2))(params, rest, x))
    self.assertEqual(jaxpr_txt.count("name=qsa_indexer_radix_bitmap"), 1)
    self.assertEqual(jaxpr_txt.count("name=qsa_block_sparse_fwd_resident"), 1)
    self.assertEqual(jaxpr_txt.count("name=qsa_block_sparse_bwd_fused"), 1)

  def test_ep1_in_shmap_bypasses_unsharded_expert_weight_limit_guard(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8(fsdp=8, expert=1, tensor=1, data=1)
    # Full Qwen3.8 8L scale (~225 GiB unsharded stack > 8 GiB limit).
    big_common = dict(
        emb_dim=5120,
        moe_mlp_dim=1536,
        num_experts=512,
        num_decoder_layers=8,
        weight_dtype="bfloat16",
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_unsharded_expert_weight_limit_gib=8.0,
    )
    cfg_no_in_shmap = _mini_cfg(moe_gather_weights_in_shard_map=False, **big_common)
    cfg_in_shmap = _mini_cfg(moe_gather_weights_in_shard_map=True, **big_common)
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "moe_unsharded_expert_weight_limit_gib"):
        m3_moe.validate_moe_config(cfg_no_in_shmap, check_executor_backend=True, mesh=mesh)
      # With moe_gather_weights_in_shard_map=True, weights remain FSDP-sharded outside shard_map.
      m3_moe.validate_moe_config(cfg_in_shmap, check_executor_backend=True, mesh=mesh)


def dataclasses_replace_lean(executor: m3_moe.MoEExecutor, *, lean: bool) -> m3_moe.MoEExecutor:
  import dataclasses  # pylint: disable=import-outside-toplevel

  return dataclasses.replace(executor, lean_dispatch=lean)


if __name__ == "__main__":
  absltest.main()
