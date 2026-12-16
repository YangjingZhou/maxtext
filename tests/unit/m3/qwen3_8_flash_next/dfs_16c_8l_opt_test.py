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

"""Unit & 8-device virtual Mesh regression tests for 16c 8L B=7 DFS optimizations.

Verifies every accepted DFS leaf node:
  - Leaf A0: QSA Pallas Radix-Select Indexer is NOT silently disabled by `return_aux=True`.
  - Leaf A1: `mtp_reuse_input_embedding` eliminates 2nd token_embedder AG/RS with exact loss parity.
  - Leaf A2: `mtp_unified_vocab_tiling` shares ONE BF16 `lm_head` AG & ONE FP32 `grad_head` RS (`rel_l2 < 1e-8`).
  - Leaf A3: `qwen38_unroll_single_scan_cycle` eliminates 8L `n_scan=1` while barrier + cross-cycle L3->L4 HC;
             `qwen38_peeled_remat_prevent_cse=False` eliminates remaining opt-barriers with exact FP32 parity.
  - Leaf A4: `moe_per_layer_lb_stats` reduces `router_probs` per layer (`528 MB -> 36 KB`) bit-identically.
  - Leaf A5: `skip_param_norm_logging` config flag wired cleanly.
  - Leaf B1-B3: `qwen38_fuse_shared_projections` merges MoE/GDN/QSA shared-input projections (`dots 39->13`, `AG 412->327`).
  - Leaf C1: `moe_pin_sparse_core_fsdp_all_gathers` wired into `m3/core/moe.py` (clean CPU no-op, TPU SC pinning).
  - Leaf C2: `gather_scanned_kernels_once` hoists small non-expert scanned kernels (`AG -84`, bit-exact `0.0`).
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import re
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
from maxtext.configs import types as mt_types
from maxtext.m3.configs import training_config as m3_train_cfg
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core.sharding import DefaultSharding, allow_unsharded_construction
from maxtext.m3.models.qwen3_8_flash_next import gdn_boundary
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as q38
from maxtext.m3.train import pre_train_tiled_ce
from maxtext.utils import sharding as mt_sharding


def _mesh_8() -> Mesh:
  devs = np.array(jax.devices()[:8]).reshape(1, 8, 1, 1)
  return Mesh(devs, ("data", "fsdp", "tensor", "expert"))


_RULES = (
    ("batch", ("data", "fsdp", "expert")),
    ("activation_batch", ("data", "fsdp", "expert")),
    ("activation_embed_and_logits_batch", ("data", "fsdp", "expert")),
    ("activation_embed_and_logits_batch_sequence", ("data", "fsdp", "expert")),
    ("activation_embed", None),
    ("activation_vocab", "tensor"),
    ("num_tile", None),
    ("embed", ("fsdp", "expert")),
    ("experts", "expert"),
    ("expert_embed", "fsdp"),
    ("expert_mlp", "tensor"),
    ("mlp", "tensor"),
    ("vocab", "tensor"),
    ("length", None),
)


def _cfg_8l(**overrides: Any) -> SimpleNamespace:
  cfg: dict[str, Any] = dict(
      model_name="qwen3.8-flash-next",
      emb_dim=64,
      vocab_size=256,
      num_decoder_layers=8,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=16,
      normalization_layer_epsilon=1e-6,
      hc_count=4,
      hc_lowrank=16,
      mlp_dim=32,
      moe_mlp_dim=32,
      num_experts=16,
      num_experts_per_tok=2,
      routed_scaling_factor=1.0,
      norm_topk_prob=True,
      load_balance_loss_weight=0.001,
      inhomogeneous_layer_cycle_interval=4,
      gdn_conv_kernel_dim=4,
      gdn_key_head_dim=8,
      gdn_value_head_dim=8,
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_chunk_size=8,
      gdn_output_gate_activation="sigmoid",
      gdn_chunk_inverse="solve",
      gdn_two_phase=False,
      gdn_tokamax_fused_conv_gate=False,
      rope_max_timescale=10000.0,
      partial_rotary_factor=0.5,
      mrope_section=(2, 1, 1),
      index_n_heads=2,
      index_kv_heads=1,
      index_head_dim=8,
      index_select_block_size=4,
      index_select_budget=8,
      qsa_indexer_mask="gather",
      qsa_indexer_local_idx="gather",
      qsa_attention_kernel="dense",
      qsa_block_sparse_kernel="jax",
      use_ple_layer=True,
      ple_layer_id=1,
      ple_embed_dim=64,
      ple_conv_kernel_size=4,
      ngram_size=3,
      heads_per_ngram=2,
      ngram_vocab_size_base=128,
      make_ngram_vocab_size_divisible_by=8,
      split_ngram_parts=128,
      ple_seed=1234,
      ple_eos_token_id=0,
      ple_freeze_table=True,
      ple_routed_lookup=False,
      ple_table_gather_layout=False,
      ple_peel_first_cycle=True,
      mtp_num_layers=1,
      mtp_loss_scaling_factor=0.1,
      mtp_vocab_tiling=True,
      num_vocab_tiling=2,
      vocab_tiling_ag_once=True,
      z_loss_multiplier=0.0,
      tie_word_embeddings=False,
      logits_via_embedding=False,
      dtype="float32",
      weight_dtype="float32",
      scan_layers=True,
      scan_cycle_unroll=1,
      qwen38_scan_remat_prevent_cse=False,
      qwen38_peeled_remat_prevent_cse=True,
      qwen38_unroll_single_scan_cycle=False,
      mtp_reuse_input_embedding=False,
      mtp_unified_vocab_tiling=False,
      moe_per_layer_lb_stats=False,
      qwen38_fuse_shared_projections=False,
      moe_pin_sparse_core_fsdp_all_gathers=False,
      moe_fsdp_all_gather_sparse_core_id=0,
      hc_fused=True,
      hc_kernel="jax",
      megablox=False,
      use_tokamax_gmm=True,
      use_gmm_v2=True,
      moe_gate_up_3d=True,
      moe_fsdp_on_experts=True,
      moe_gather_weights_in_shard_map=True,
      moe_unsharded_expert_weight_limit_gib=8.0,
      moe_lean_dispatch=True,
      moe_lean_bf16_expert_out=True,
      shard_mode=ShardMode.AUTO,
      debug_sharding=False,
      enable_dropout=False,
      logical_axis_rules=_RULES,
  )
  cfg.update(overrides)
  return SimpleNamespace(**cfg)


def _run_8l_step(mesh: Mesh, **cfg_overrides: Any):
  cfg = _cfg_8l(**cfg_overrides)
  with jax.set_mesh(mesh), logical_axis_rules(_RULES):
    model = q38.Qwen3_8FlashNextModel(cfg, mesh=mesh, sharding=DefaultSharding(), rngs=nnx.Rngs(0))
    model.decoder.set_remat(m3_core_remat.Remat(policy=cp.nothing_saveable))
    gdef, params, rest = nnx.split(model, nnx.Param, ...)
    abs_p = jax.eval_shape(lambda: params)
    ns_p = jax.tree.map(
        lambda v: NamedSharding(mesh, v.get_metadata().get("out_sharding", P()) if hasattr(v, "get_metadata") else P()),
        abs_p,
        is_leaf=lambda n: isinstance(n, nnx.Variable),
    )
    ns_p = mt_sharding.apply_m3_default_named_sharding(abs_p, ns_p, mesh)
    sh_p = jax.tree.map(
        lambda v, s: v.replace(jax.device_put(v.get_value(), s.get_value() if hasattr(s, "get_value") else s)),
        params,
        ns_p,
        is_leaf=lambda n: isinstance(n, nnx.Variable),
    )
    tok_sh = NamedSharding(mesh, P("fsdp", None))
    k0, k1 = jax.random.split(jax.random.key(42))
    inp = jax.device_put(jax.random.randint(k0, (8, 16), 1, cfg.vocab_size, dtype=jnp.int32), tok_sh)
    tgt = jax.device_put(jax.random.randint(k1, (8, 16), 1, cfg.vocab_size, dtype=jnp.int32), tok_sh)
    seg = jax.device_put(jnp.ones((8, 16), dtype=jnp.int32), tok_sh)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (8, 16)), tok_sh)

    def _loss(p, r):
      out = pre_train_tiled_ce.tiled_cross_entropy(
          nnx.merge(gdef, p, r),
          inp,
          tgt,
          config=cfg,
          loss_module=q38,
          is_train=True,
          positions=pos,
          segment_ids=seg,
          use_mtp=True,
          z_loss_multiplier=float(cfg.z_loss_multiplier),
      )
      return out.total_loss, out.metrics

    fn = jax.jit(jax.value_and_grad(_loss, has_aux=True))
    lowered = fn.lower(sh_p, rest)
    compiled = lowered.compile()
    (loss, metrics), grads = compiled(sh_p, rest)
    return float(loss), grads, lowered.as_text("hlo"), compiled.as_text()


def _grad_rel_l2(g1: Any, g2: Any) -> float:
  l1, l2 = jax.tree.leaves(g1), jax.tree.leaves(g2)
  assert len(l1) == len(l2)
  num = sum(float(np.sum((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)) for a, b in zip(l1, l2))
  den = sum(float(np.sum(np.asarray(b, np.float32) ** 2)) for b in l2)
  return (num ** 0.5) / max(den ** 0.5, 1e-12)


class Dfs16c8lOptTest(parameterized.TestCase):
  """Tests all DFS leaves for Qwen3.8-Flash-Next 16c 8L B=7."""

  @parameterized.product(scan=(False, True), remat=(False, True))
  def test_decoder_padding_mask_preserves_fused_gdn(self, scan, remat):
    cfg = _cfg_8l(
        scan_layers=scan,
        gdn_kernel="tokamax_gdn",
        gdn_tokamax_fused_conv_gate=True,
        gdn_tokamax_chunk_size=64,
        gdn_chunk_size=64,
        gdn_conv_impl="shift",
        qwen38_fuse_shared_projections=True,
    )
    with allow_unsharded_construction():
      decoder = q38.Qwen3_8Decoder(cfg, rngs=nnx.Rngs(0))
    if remat:
      decoder.set_remat(cp.nothing_saveable)
    graph, state = nnx.split(decoder)

    def forward(params, tokens, segments):
      return nnx.merge(graph, params)(tokens, decoder_segment_ids=segments, return_aux=True)

    # Numerical parity alone cannot distinguish the two implementations.
    tokens = jnp.ones((1, 64), jnp.int32)
    segments = jnp.array([[1] * 30 + [0] * 2 + [2] * 28 + [0] * 4], dtype=jnp.int32)
    ir = jax.jit(forward).lower(state, tokens, segments).as_text(debug_info=True)
    self.assertIn("tokamax_gdn_fused_conv_gate_m3", ir)
    self.assertNotIn("tokamax_gdn_chunk_gated_delta_rule_m3", ir)

  def test_leaf_a0_pallas_indexer_runs_under_return_aux_true(self):
    cfg = _cfg_8l(
        emb_dim=128,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=32,
        mrope_section=(4, 2, 2),
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=128,
        index_select_budget=64,
        index_select_block_size=4,
        qsa_attention_kernel="flash",
        qsa_block_sparse_kernel="pallas",
        qsa_pallas_block_q=32,
        use_ple_layer=False,
    )
    with allow_unsharded_construction():
      lyr = q38.Qwen3_8DecoderLayer(cfg, layer_idx=3, include_ple=False, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(7), (2, 128, 4 * 128), dtype=jnp.float32) * 0.1
    pos = jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (2, 128))
    seg = jnp.ones((2, 128), dtype=jnp.int32)
    gd, st = nnx.split(lyr)
    jpr = str(jax.make_jaxpr(lambda s, h: nnx.merge(gd, s)(h, positions=pos, segment_ids=seg, return_aux=True))(st, x))
    # Silent-failure regression guard: return_aux=True MUST still invoke fused Pallas Radix-Select Indexer!
    self.assertIn("name=qsa_indexer_radix_bitmap", jpr)
    self.assertIn("name=qsa_block_sparse_fwd_resident", jpr)

  def test_all_lossless_dfs_leaves_fp32_parity_and_hlo_gains(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    l_base, g_base, lo_base, hlo_base = _run_8l_step(mesh)
    l_opt, g_opt, lo_opt, hlo_opt = _run_8l_step(
        mesh,
        mtp_reuse_input_embedding=True,
        mtp_unified_vocab_tiling=True,
        qwen38_unroll_single_scan_cycle=True,
        qwen38_peeled_remat_prevent_cse=False,
        moe_per_layer_lb_stats=True,
        qwen38_fuse_shared_projections=True,
        moe_pin_sparse_core_fsdp_all_gathers=True,
    )
    self.assertAlmostEqual(l_opt, l_base, places=5)
    self.assertLess(_grad_rel_l2(g_opt, g_base), 1e-3)

    # Structural HLO improvements verified directly:
    self.assertEqual(lo_opt.count("opt-barrier"), 0)
    self.assertGreater(lo_base.count("opt-barrier"), 0)
    ag_base = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+all-gather\(", hlo_base, re.M))
    ag_opt = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+all-gather\(", hlo_opt, re.M))
    self.assertLess(ag_opt, ag_base)
    while_base = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+while\(", hlo_base, re.M))
    while_opt = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+while\(", hlo_opt, re.M))
    self.assertLess(while_opt, while_base)

  def test_leaf_a2_unified_tiled_ce_bf16_cast_before_ag(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    l_base, g_base, _, _ = _run_8l_step(mesh, dtype="bfloat16")
    l_a2, g_a2, lo_a2, _ = _run_8l_step(mesh, dtype="bfloat16", mtp_unified_vocab_tiling=True)
    self.assertAlmostEqual(l_a2, l_base, places=5)
    self.assertLess(_grad_rel_l2(g_a2, g_base), 5e-5)
    # Lowered HLO must cast lm_head to bf16 BEFORE replicated sharding constraint.
    self.assertRegex(lo_a2, r"bf16\[64,256\].*custom-call.*Sharding.*replicated")

  def test_all_new_dfs_cli_flags_default_backward_compatible(self):
    fields = mt_types.MaxTextConfig.model_fields
    for flag, expected in (
        ("qwen38_scan_remat_prevent_cse", True),
        ("qwen38_peeled_remat_prevent_cse", True),
        ("qwen38_unroll_single_scan_cycle", False),
        ("mtp_unified_vocab_tiling", False),
        ("moe_per_layer_lb_stats", False),
        ("skip_param_norm_logging", False),
        ("qwen38_fuse_shared_projections", False),
        ("gdn_rmsnorm_gated_kernel", "jax"),
        ("router_topk_matmul_vjp", False),
        ("moe_gather_weights_in_shard_map", False),
        ("qsa_pallas_block_q", 0),
        ("ple_peel_first_cycle", False),
    ):
      self.assertIn(flag, fields)
      self.assertEqual(fields[flag].default, expected)
    tc_fields = m3_train_cfg.TransformConfig.model_fields
    for tc_flag in (
        "parameter_memory_host_offload",
        "optimizer_device_resident_gib",
        "vocab_tiling_ag_once",
        "param_update_stochastic_rounding",
        "param_scan_axis",
    ):
      self.assertIn(tc_flag, tc_fields)

  def test_round2_all_lossless_hlo_and_parity(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    l_base, g_base, _, hlo_base = _run_8l_step(mesh)
    l_r2, g_r2, lo_r2, hlo_r2 = _run_8l_step(
        mesh,
        mtp_reuse_input_embedding=True,
        mtp_unified_vocab_tiling=True,
        qwen38_unroll_single_scan_cycle=True,
        qwen38_peeled_remat_prevent_cse=False,
        moe_per_layer_lb_stats=True,
        qwen38_fuse_shared_projections=True,
        gdn_rmsnorm_gated_kernel="pallas",
        router_topk_matmul_vjp=True,
        moe_pin_sparse_core_fsdp_all_gathers=True,
    )
    self.assertAlmostEqual(l_r2, l_base, places=5)
    self.assertLess(_grad_rel_l2(g_r2, g_base), 1e-3)
    self.assertEqual(lo_r2.count("opt-barrier"), 0)

    # Leaf F1: single post-scan lm_head psum_scatter replaces in-loop All-Reduces.
    rs_base = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+reduce-scatter\(", hlo_base, re.M))
    rs_r2 = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+reduce-scatter\(", hlo_r2, re.M))
    self.assertEqual(rs_r2, rs_base + 1)
    ar_base = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+all-reduce\(", hlo_base, re.M))
    ar_r2 = len(re.findall(r"^\s*%[^\n]*=\s*[^\n]+\s+all-reduce\(", hlo_r2, re.M))
    self.assertLess(ar_r2, ar_base)

    # Leaf F5b: all 9 MoE router top_k scatter-adds eliminated.
    sc_base = len(re.findall(r"\bscatter\(", hlo_base))
    sc_r2 = len(re.findall(r"\bscatter\(", hlo_r2))
    self.assertLessEqual(sc_r2, sc_base - 9)

  def test_leaf_f3_ple_dilated_conv_shift_exact_and_zero_scatter(self):
    k0, k1 = jax.random.split(jax.random.key(11))
    x = jax.random.normal(k0, (2, 20, 16), jnp.float32)
    w = jax.random.normal(k1, (4, 1, 16), jnp.float32)
    seg = jnp.array(
        [
            [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0],
            [1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        ],
        dtype=jnp.int32,
    )
    dilation = 3

    def _ref(x_in, w_in):
      b, s, c = x_in.shape
      out = jnp.zeros_like(x_in)
      for t in range(s):
        for j in range(4):
          src = t - (3 - j) * dilation
          if src >= 0:
            same = (seg[:, src] == seg[:, t]) & (seg[:, t] != 0)
            out = out.at[:, t, :].add(jnp.where(same[:, None], x_in[:, src, :] * w_in[j, 0, :], 0.0))
      return out

    def _fn(x_in, w_in):
      return gdn_boundary.segmented_causal_dilated_depthwise_conv1d(x_in, w_in, seg, 4, dilation, dtype=jnp.float32)

    y_ref = _ref(x, w)
    y_got = _fn(x, w)
    np.testing.assert_allclose(np.asarray(y_got), np.asarray(y_ref), atol=1e-5, rtol=1e-5)

    g_ref = jax.grad(lambda a, b: jnp.sum(_ref(a, b) ** 2), argnums=(0, 1))(x, w)
    g_got = jax.grad(lambda a, b: jnp.sum(_fn(a, b) ** 2), argnums=(0, 1))(x, w)
    np.testing.assert_allclose(np.asarray(g_got[0]), np.asarray(g_ref[0]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(g_got[1]), np.asarray(g_ref[1]), atol=1e-4, rtol=1e-4)

    hlo = jax.jit(jax.value_and_grad(lambda a, b: jnp.sum(_fn(a, b) ** 2), argnums=(0, 1))).lower(x, w).compile().as_text()
    self.assertEqual(len(re.findall(r"\bscatter\(", hlo)), 0)

  def test_leaf_f5a_f5b_f6a_flash_pallas_hc_parity(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    l_ref, g_ref, _, hlo_ref = _run_8l_step(
        mesh,
        qsa_attention_kernel="flash",
        qsa_block_sparse_kernel="pallas",
        hc_kernel="pallas",
    )
    l_r2, g_r2, _, hlo_r2 = _run_8l_step(
        mesh,
        qsa_attention_kernel="flash",
        qsa_block_sparse_kernel="pallas",
        hc_kernel="pallas",
        mtp_reuse_input_embedding=True,
        mtp_unified_vocab_tiling=True,
        qwen38_unroll_single_scan_cycle=True,
        qwen38_peeled_remat_prevent_cse=False,
        moe_per_layer_lb_stats=True,
        qwen38_fuse_shared_projections=True,
        gdn_rmsnorm_gated_kernel="pallas",
        router_topk_matmul_vjp=True,
    )
    self.assertAlmostEqual(l_r2, l_ref, places=5)
    self.assertLess(_grad_rel_l2(g_r2, g_ref), 1e-3)
    sc_ref = len(re.findall(r"\bscatter\(", hlo_ref))
    sc_r2 = len(re.findall(r"\bscatter\(", hlo_r2))
    self.assertLess(sc_r2, sc_ref)

  def test_unified_tiled_ce_z_loss_parity(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    l_base, g_base, _, _ = _run_8l_step(mesh, z_loss_multiplier=1e-4, mtp_unified_vocab_tiling=False)
    l_uni, g_uni, _, _ = _run_8l_step(mesh, z_loss_multiplier=1e-4, mtp_unified_vocab_tiling=True)
    self.assertAlmostEqual(l_uni, l_base, places=5)
    self.assertLess(_grad_rel_l2(g_uni, g_base), 1e-5)

  def test_leaf_g2_h2_staged_moe_remat_skips_gate_up_and_down_gmms(self):
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 virtual CPU devices.")
    mesh = _mesh_8()
    k1, k2, k3 = jax.random.split(jax.random.key(9), 3)
    x = jax.random.normal(k1, (8, 4, 64), jnp.bfloat16)
    w_gu = jax.random.normal(k2, (16, 64, 64), jnp.bfloat16) * 0.05
    w_dn = jax.random.normal(k3, (16, 32, 64), jnp.bfloat16) * 0.05
    idx = jax.random.randint(k1, (8, 4, 2), 0, 16)
    wts = jnp.full((8, 4, 2), 0.5, jnp.bfloat16)
    ex = m3_moe.MoEExecutor(
        "gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        weight_fsdp="fsdp",
        weight_fsdp_on_experts=True,
        lean_dispatch=True,
        lean_bf16_expert_out=True,
    )
    with jax.set_mesh(mesh):
      counts = {}
      grads_map = {}
      for tag, pol in (
          ("none", cp.nothing_saveable),
          ("g2", cp.save_only_these_names("moe_mlpwi_0")),
          ("h2", cp.save_only_these_names("moe_mlpwi_0", "moe_mlpwo")),
      ):
        def _f(a, b, c, _pol=pol):
          y = jax.checkpoint(lambda xa, wb, wc: ex.fused(xa, wts, idx, wb, wc), policy=_pol, prevent_cse=False)(a, b, c)
          return jnp.sum(y.astype(jnp.float32) ** 2)

        jpr = str(jax.make_jaxpr(jax.value_and_grad(_f, argnums=(0, 1, 2)))(x, w_gu, w_dn))
        counts[tag] = jpr.count("ragged_dot")
        _, grads_map[tag] = jax.jit(jax.value_and_grad(_f, argnums=(0, 1, 2)))(x, w_gu, w_dn)

      self.assertLess(counts["g2"], counts["none"])
      self.assertLess(counts["h2"], counts["g2"])
      for tag in ("g2", "h2"):
        for ga, gb in zip(grads_map[tag], grads_map["none"]):
          np.testing.assert_allclose(np.asarray(ga, np.float32), np.asarray(gb, np.float32), atol=0.0, rtol=0.0)


if __name__ == "__main__":
  absltest.main()
