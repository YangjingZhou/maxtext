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

"""Vocabulary-tiled pre-training loss of the qwen3.8 m3 bridge: MTP CE tiling and the z-loss contract.

Every check goes through `pre_train_bridge.m3_loss_and_aux` on the mini twin of
`qwen3.8-flash-next` (4 devices, fsdp=2 x expert=2, MTP on), comparing the tiled objective, its
aux values and the gradient of every `nnx.Param` against the dense `compute_total_loss` path.
The vocab size is overridden to 1152 so that no other dimension of the mini model shares a size
with it, which keeps the static shape checks on the compiled program unambiguous.
"""

import re
from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.configs import pyconfig  # pylint: disable=no-name-in-module
from maxtext.m3 import models as m3_models  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module
from maxtext.m3.train import pre_train_bridge, pre_train_tiled_ce  # pylint: disable=no-name-in-module
from maxtext.utils import globals as maxtext_globals  # pylint: disable=no-name-in-module
from maxtext.utils import maxtext_utils, vocabulary_tiling  # pylint: disable=no-name-in-module
from tests.unit.m3.qwen3_8_flash_next import tiled_ce_no_logits_family

_VOCAB = 1152
_BATCH, _SEQ = 2, 32
_FSDP, _EXPERT = 2, 2
# Tile rows are split over the fsdp and expert axes of the mini mesh.
_TILE_SHARD = _FSDP * _EXPERT  # mesh axes that split a tile's rows
_Z = 1e-4


def _mini_config(*, fsdp=_FSDP, expert=_EXPERT, **overrides):
  """The mini twin of qwen3.8-flash-next on an (fsdp, expert) mesh, by default 2x2, with a distinct vocab."""
  return pyconfig.initialize(
      [None, f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"],
      model_name="qwen3.8-flash-next-mini",
      override_model_config=True,
      scan_layers=False,
      packing=False,
      dtype="float32",
      weight_dtype="float32",
      run_name="tiled_ce_test",
      skip_jax_distributed_system=True,
      ici_fsdp_parallelism=fsdp,
      ici_expert_parallelism=expert,
      vocab_size=_VOCAB,
      **overrides,
  )


def _data(segmentation=None, batch=_BATCH, seq=_SEQ, seed=0):
  """Synthetic batch; `segmentation` gives document ids (0 = padded / masked out of the loss)."""
  rng_inputs, rng_targets = jax.random.split(jax.random.PRNGKey(seed), 2)
  inputs = jax.random.randint(rng_inputs, (batch, seq), 0, _VOCAB)
  targets = jax.random.randint(rng_targets, (batch, seq), 0, _VOCAB)
  segmentation = np.ones((batch, seq), dtype=np.int32) if segmentation is None else np.asarray(segmentation)
  return {
      "inputs": inputs,
      "targets": targets,
      "targets_segmentation": jnp.asarray(segmentation),
      "inputs_position": jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq)),
      "inputs_segmentation": jnp.asarray(segmentation),
  }


def _build_model(config, mesh):
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    return m3_models.create_model(config, mesh=mesh)


def _value_and_grads(graphdef, params, rest, config, mesh, data, is_train=True):
  """jitted `(loss, aux), grads` of `m3_loss_and_aux` w.r.t. every `nnx.Param`, as `train.py` runs it."""

  def loss_fn(p):
    model = nnx.merge(graphdef, p, rest)
    return pre_train_bridge.m3_loss_and_aux(model, config, data, is_train=is_train)

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)


def _paths(tree):
  return {jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _assert_close(actual, expected, msg, *, rtol=1e-5, atol=1e-6):
  if not jnp.allclose(jnp.asarray(actual), jnp.asarray(expected), rtol=rtol, atol=atol):
    raise AssertionError(f"{msg}: {actual} vs {expected}")


def _assert_grads_close(ref, actual):
  ref_paths, actual_paths = _paths(ref), _paths(actual)
  assert ref_paths == actual_paths, "gradient trees have different leaves"
  assert any("lm_head" in p for p in ref_paths), "lm_head.kernel is not differentiated"
  assert any("mtp" in p for p in ref_paths), "MTP block params are not differentiated"
  for path, leaf in jax.tree_util.tree_flatten_with_path(actual)[0]:
    ref_leaf = dict(jax.tree_util.tree_flatten_with_path(ref)[0])[path]
    _assert_close(leaf, ref_leaf, f"gradient of {jax.tree_util.keystr(path)}", rtol=1e-4)


def _vocab_shapes(program):
  """Static shapes of the compiled program that have a vocab-sized dimension."""
  shapes = set()
  for m in re.finditer(r"tensor<([\dx]+?)(?:xi32|xi64|xf32|xi1)>", program):
    dims = tuple(int(d) for d in m.group(1).split("x"))
    if _VOCAB in dims:
      shapes.add(m.group(1))
  return shapes


class _LegacyForwardModel:
  """Delegates to a real model but only advertises `*args, **kwargs` in its `__call__`."""

  def __init__(self, model):
    self._model = model
    self.calls = 0

  def __call__(self, *args, **kwargs):
    self.calls += 1
    return self._model(*args, **kwargs)

  def __getattr__(self, name):
    return getattr(self._model, name)


class TiledCrossEntropyTest(absltest.TestCase):
  """Tiled main and MTP cross-entropy match the dense path in value and gradient."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = _mini_config()
    cls.mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cls.config), cls.config.mesh_axes)
    model = _build_model(cls.config, cls.mesh)
    cls.graphdef, cls.params, cls.rest = nnx.split(model, nnx.Param, ...)
    cls.data = _data()
    # Dense references, one per z-loss setting, shared by every test of the class.
    cls.dense = {
        z: _value_and_grads(
            cls.graphdef,
            cls.params,
            cls.rest,
            _mini_config(num_vocab_tiling=1, z_loss_multiplier=z),
            cls.mesh,
            cls.data,
        )
        for z in (_Z, 0.0)
    }

  def _tiled(self, num_vocab_tiling, *, z=_Z, data=None):
    config = _mini_config(num_vocab_tiling=num_vocab_tiling, z_loss_multiplier=z)
    return _value_and_grads(self.graphdef, self.params, self.rest, config, self.mesh, data or self.data)

  # Explicit per-case methods rather than `parameterized`: absltest.TestCase is not parameterized here.
  def test_tiled_2_objective_matches_dense_with_z_loss(self):
    self._assert_tiled_matches_dense(2)

  def test_tiled_4_objective_matches_dense_with_z_loss(self):
    self._assert_tiled_matches_dense(4)

  def _assert_tiled_matches_dense(self, num_vocab_tiling):
    """AC-B1 / AC-C3: loss, aux and every parameter gradient agree with the dense path."""
    vocabulary_tiling._LOW_ROWS_WARNED.clear()  # pylint: disable=protected-access
    with self.assertLogs(level="WARNING") as logs:
      (loss, aux), grads = self._tiled(num_vocab_tiling)
    (ref_loss, ref_aux), ref_grads = self.dense[_Z]
    _assert_close(loss, ref_loss, "loss")
    _assert_close(aux["mtp_loss"], ref_aux["mtp_loss"], "mtp_loss")
    _assert_close(aux["xent_sum"], ref_aux["xent_sum"], "xent_sum", rtol=1e-6, atol=1e-4)
    _assert_close(aux["z_loss"], ref_aux["z_loss"], "z_loss")
    self.assertGreater(float(aux["z_loss"]), 0.0)
    _assert_grads_close(ref_grads, grads)
    # 8 rows per device per tile for 2 tiles and 4 for 4 tiles: both below the efficiency threshold.
    rows = _BATCH * _SEQ // num_vocab_tiling // _TILE_SHARD
    tiling_warnings = [line for line in logs.output if "row(s) per device per tile" in line]
    self.assertEqual(len(tiling_warnings), 1, "main and MTP CE share one geometry: one warning per trace")
    self.assertRegex(tiling_warnings[0], f"num_vocab_tiling={num_vocab_tiling} leaves only {rows} row")

  def test_tiled_objective_matches_dense_without_z_loss(self):
    """AC-C5: the default `z_loss_multiplier=0.0` keeps today's objective."""
    vocabulary_tiling._LOW_ROWS_WARNED.clear()  # pylint: disable=protected-access
    (loss, aux), grads = self._tiled(2, z=0.0)
    (ref_loss, ref_aux), ref_grads = self.dense[0.0]
    _assert_close(loss, ref_loss, "loss")
    self.assertEqual(float(aux["z_loss"]), 0.0)
    _assert_close(aux["mtp_loss"], ref_aux["mtp_loss"], "mtp_loss")
    _assert_grads_close(ref_grads, grads)

  def test_z_loss_moves_the_objective_by_its_reported_value(self):
    """Toggling z-loss moves the loss by exactly the reported z-loss, on the tiled and the dense path."""
    runs = {
        "tiled": lambda z: self._tiled(2, z=z),
        "dense": lambda z: self.dense[z],
    }
    for name, run in runs.items():
      (loss_z, aux_z), _ = run(_Z)
      (loss_0, _), _ = run(0.0)
      _assert_close(float(loss_z) - float(loss_0), float(aux_z["z_loss"]), f"{name}: loss(z) - loss(0)", atol=1e-5)

  def test_mtp_ce_carries_no_z_loss(self):
    """AC-C4: the MTP CE is z-loss free like the dense one: its value is independent of z_loss_multiplier."""
    z_on, z_off = float(self._tiled(2)[0][1]["mtp_loss"]), float(self._tiled(2, z=0.0)[0][1]["mtp_loss"])
    _assert_close(z_on, z_off, "mtp_loss with and without z-loss")
    _assert_close(z_on, float(self.dense[_Z][0][1]["mtp_loss"]), "dense mtp_loss with z-loss")

  def test_mtp_targets_align_to_next_position(self):
    """AC-B3: an independent dense projection of the MTP hidden states reproduces the tiled MTP loss."""
    data = _data()
    model = nnx.merge(self.graphdef, self.params, self.rest)
    inputs, targets, positions = data["inputs"], data["targets"], data["inputs_position"]

    def dense_mtp_loss(m):
      # Without return_aux the forward hands back `(mtp_hidden_states, hidden_states)`.
      mtp_hidden, _ = m(
          inputs,
          positions,
          data["inputs_segmentation"],
          return_hidden_states=True,
          return_mtp=True,
          return_mtp_hidden_states=True,
      )
      return modeling_qwen3_8_flash_next.cross_entropy_loss(m.lm_head(mtp_hidden[:, :-1]), targets[:, 1:])

    # `aux["mtp_loss"]` is the reported value: `calculate_mtp_loss` scales it by mtp_loss_scaling_factor.
    reference = float(jax.jit(dense_mtp_loss)(model)) * self.config.mtp_loss_scaling_factor
    _assert_close(self._tiled(2)[0][1]["mtp_loss"], reference, "tiled MTP loss vs dense t+1 projection")
    rolled = dict(data, targets=np.roll(data["targets"], 1, axis=1))
    self.assertNotAlmostEqual(float(self._tiled(2, data=rolled)[0][1]["mtp_loss"]), reference, places=3)

  def test_mtp_mask_follows_documents_and_pads(self):
    """AC-B3: target mask, cross-document masking and all-masked batches match the dense path."""
    # Row 0: two documents of 16 tokens; row 1: 8 padded positions then one document.
    segmentation = np.array([[1] * 16 + [2] * 16, [0] * 8 + [3] * 24], dtype=np.int32)
    data = _data(segmentation)
    (loss, aux), grads = self._tiled(2, data=data)
    (ref_loss, ref_aux), ref_grads = self.dense_with(data)
    _assert_close(loss, ref_loss, "loss with documents")
    _assert_close(aux["mtp_loss"], ref_aux["mtp_loss"], "mtp_loss with documents")
    self.assertEqual(float(aux["total_weights"]), 56.0)
    _assert_grads_close(ref_grads, grads)

    all_masked = _data(np.zeros((_BATCH, _SEQ), dtype=np.int32))
    for results in (self._tiled(2, data=all_masked), self.dense_with(all_masked)):
      (loss, aux), grads = results
      self.assertEqual((float(loss), float(aux["mtp_loss"]), float(aux["total_weights"])), (0.0, 0.0, 0.0))
      assert all(jnp.all(g == 0) for g in jax.tree.leaves(grads)), "masked-out batch must not produce gradients"

  def dense_with(self, data):
    return _value_and_grads(
        self.graphdef, self.params, self.rest, _mini_config(num_vocab_tiling=1, z_loss_multiplier=_Z), self.mesh, data
    )

  def test_seq_len_one_gives_zero_mtp_loss(self):
    """AC-B3: with `seq <= 1` there is no t+1 target, so MTP contributes 0 on both paths (single device)."""

    # A one-device mesh over the config's axes keeps the model sharding annotations valid.
    def one_device_mesh(config):
      devices = np.array([jax.devices()[0]], dtype=object).reshape((1,) * len(config.mesh_axes))
      return jax.sharding.Mesh(devices, config.mesh_axes)

    single_device = {"fsdp": 1, "expert": 1, "per_device_batch_size": _BATCH, "max_target_length": 1}
    dense_config = _mini_config(**single_device)
    model = m3_models.create_model(dense_config, mesh=None)
    model.mesh = one_device_mesh(dense_config)
    data = _data(batch=_BATCH, seq=1)
    dense_loss, dense_aux = pre_train_bridge.m3_loss_and_aux(model, dense_config, data, is_train=True)
    tiled_config = _mini_config(num_vocab_tiling=2, **single_device)
    tiled_loss, tiled_aux = pre_train_bridge.m3_loss_and_aux(model, tiled_config, data, is_train=True)
    self.assertEqual((float(dense_aux["mtp_loss"]), float(tiled_aux["mtp_loss"])), (0.0, 0.0))
    _assert_close(tiled_loss, dense_loss, "seq=1 loss")

  def test_tiled_program_has_no_dense_logits(self):
    """AC-B2: every vocab-sized tensor of the tiled step is one tile; the dense step has [batch, seq, vocab].

    Static evidence from the unoptimized program: a dense `[batch, seq, vocab]` logits tensor
    cannot hide behind XLA's fusion or the tile loop.
    """
    config = _mini_config(num_vocab_tiling=2)
    allowed = {f"{_BATCH * _SEQ // 2}x{_VOCAB}", f"256x{_VOCAB}", f"{_VOCAB}x256"}  # tile logits, kernel, its grad
    tiled_shapes = _vocab_shapes(self._stablehlo(config, self.data))
    self.assertEqual(tiled_shapes, allowed)
    dense_shapes = _vocab_shapes(self._stablehlo(_mini_config(num_vocab_tiling=1), self.data))
    self.assertIn(f"{_BATCH}x{_SEQ}x{_VOCAB}", dense_shapes, "the detector must see dense logits when they exist")
    self.assertNotIn(f"{_BATCH}x{_SEQ}x{_VOCAB}", tiled_shapes)

  def _stablehlo(self, config, data):
    """Unoptimized StableHLO of the jitted train step, which keeps every intermediate's exact shape."""

    def loss_fn(p):
      return pre_train_bridge.m3_loss_and_aux(nnx.merge(self.graphdef, p, self.rest), config, data, is_train=True)

    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      lowered = jax.jit(jax.value_and_grad(loss_fn, has_aux=True)).lower(self.params)
    program = str(lowered.compiler_ir(dialect="stablehlo"))
    self.assertNotIn("callback", program)  # the tiling warning is host-side, never in the device program
    return program

  def test_default_forward_and_eval_acceptance_are_unchanged(self):
    """AC-B4: default `return_mtp` outputs and the dense eval-acceptance path keep their structure."""
    model = nnx.merge(self.graphdef, self.params, self.rest)
    data = self.data
    args = (data["inputs"], data["inputs_position"], data["inputs_segmentation"])
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
      logits, mtp_logits = jax.jit(lambda m, *a: m(*a, return_mtp=True))(model, *args)
      self.assertEqual((logits.shape, mtp_logits.shape), ((_BATCH, _SEQ, _VOCAB), (_BATCH, _SEQ, _VOCAB)))
      logits, aux = jax.jit(lambda m, *a: m(*a, return_mtp=True, return_aux=True))(model, *args)
      hidden = jax.jit(lambda m, *a: m(*a, return_hidden_states=True))(model, *args)
      self.assertEqual(aux["mtp_logits"].shape, (_BATCH, _SEQ, _VOCAB))
      self.assertEqual(hidden.shape, (_BATCH, _SEQ, 256))
      _assert_close(logits, model.lm_head(hidden), "returned logits are lm_head(hidden)")
      with self.assertRaisesRegex(ValueError, "requires return_mtp=True and return_hidden_states=True"):
        model(*args, return_mtp=True, return_mtp_hidden_states=True)
    # Eval acceptance needs dense logits, so it leaves the tiled path even with num_vocab_tiling > 1.
    config = _mini_config(num_vocab_tiling=2, mtp_eval_target_module=1)
    _, aux = pre_train_bridge.m3_loss_and_aux(model, config, data, is_train=False)
    outputs = aux["intermediate_outputs"]
    self.assertEqual(outputs["logits"].shape, (_BATCH, _SEQ, _VOCAB))
    self.assertEqual(outputs["mtp_acceptance"]["mtp_block"]["mtp_preds"][0].shape, (_BATCH, _SEQ))

  def test_mtp_tiling_requires_hidden_states_capability(self):
    """AC-B5: a model whose forward cannot return MTP hidden states fails fast instead of tiling nothing."""
    model = _LegacyForwardModel(nnx.merge(self.graphdef, self.params, self.rest))
    with self.assertRaisesRegex(ValueError, "return_mtp_hidden_states"):
      pre_train_bridge.m3_loss_and_aux(model, _mini_config(num_vocab_tiling=2), self.data, is_train=True)
    self.assertEqual(model.calls, 0, "the forward must not run before the capability is established")


class ZLossContractTest(absltest.TestCase):
  """z-loss is passed explicitly, carried by `M3LossOutput.z_loss_sum` alone, and never silently dropped."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = _mini_config(z_loss_multiplier=_Z)
    cls.mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cls.config), cls.config.mesh_axes)
    cls.graphdef, cls.params, cls.rest = nnx.split(_build_model(cls.config, cls.mesh), nnx.Param, ...)
    cls.data = _data()

  def test_dense_z_loss_is_differentiated_exactly_once(self):
    """The dense objective's gradient equals the z-free gradient plus the analytic z term's gradient."""

    def z_term(p):
      model = nnx.merge(self.graphdef, p, self.rest)
      logits = model(self.data["inputs"], self.data["inputs_position"], self.data["inputs_segmentation"])[0]
      valid = (self.data["targets_segmentation"] != 0).astype(jnp.float32)
      lse = jax.scipy.special.logsumexp(logits, axis=-1)
      return jnp.sum(_Z * jnp.square(lse) * valid) / jnp.sum(valid)

    def loss(config):
      def fn(p):
        return pre_train_bridge.m3_loss_and_aux(nnx.merge(self.graphdef, p, self.rest), config, self.data)[0]

      return fn

    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
      grads_z = jax.jit(jax.grad(loss(_mini_config(z_loss_multiplier=_Z))))(self.params)
      grads_0 = jax.jit(jax.grad(loss(_mini_config(z_loss_multiplier=0.0))))(self.params)
      grads_z_term = jax.jit(jax.grad(z_term))(self.params)
      _, aux = jax.jit(
          lambda p: pre_train_bridge.m3_loss_and_aux(nnx.merge(self.graphdef, p, self.rest), self.config, self.data)
      )(self.params)
    self.assertGreater(float(aux["z_loss"]), 0.0)
    _assert_close(aux["z_loss"], jax.jit(z_term)(self.params), "reported z_loss vs analytic term", rtol=1e-5, atol=1e-7)
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads_z)[0]:
      key = dict(jax.tree_util.tree_flatten_with_path(grads_0)[0])[path]
      term = dict(jax.tree_util.tree_flatten_with_path(grads_z_term)[0])[path]
      # Three separately compiled programs: z term grads are ~1e-3, so allow 1e-5 of rounding noise.
      np.testing.assert_allclose(leaf, key + term, rtol=1e-3, atol=1e-5, err_msg=str(jax.tree_util.keystr(path)))

  def test_z_loss_unavailable_fails_fast(self):
    """AC-C2: a family whose forward never hands the bridge `[batch, seq, vocab]` logits fails fast."""
    model = _HiddenStatesModel(nnx.merge(self.graphdef, self.params, self.rest))
    # `tiled_ce_no_logits_family` is a real module: patching `sys.modules` to fake one would drop modules
    # imported during the test and re-run their import-time registrations later.
    with mock.patch.dict(m3_models.MODEL_REGISTRY, {self.config.model_name: tiled_ce_no_logits_family.create_model}):
      with self.assertRaisesRegex(ValueError, "z_loss_multiplier=0.0001 .* produced no z-loss.*num_vocab_tiling > 1"):
        pre_train_bridge.m3_loss_and_aux(model, self.config, self.data, is_train=True)


class _StrictForwardFamily(nnx.Module):
  """A family with the loss contract whose forward predates `return_mtp_hidden_states`.

  `__call__` names every keyword it accepts (no `**kwargs`) and the family has no MTP block, like a
  non-MTP family written before the tiled MTP CE existed.
  """

  def __init__(self, model):
    self.model = model
    self.config, self.mesh, self.mtp = model.config, model.mesh, None

  def __call__(  # pylint: disable=arguments-differ
      self,
      decoder_input_tokens,
      decoder_positions=None,
      decoder_segment_ids=None,
      *,
      return_hidden_states: bool = False,
      return_aux: bool = False,
      return_mtp: bool = False,
  ):
    if return_mtp:  # there is no MTP block to run
      raise TypeError("this family has no MTP")
    return self.model(
        decoder_input_tokens,
        decoder_positions,
        decoder_segment_ids,
        return_hidden_states=return_hidden_states,
        return_aux=return_aux,
    )

  def logits_from_hidden_states_for_vocab_tiling(self, hidden_states, deterministic, model_mode=None):
    return self.model.logits_from_hidden_states_for_vocab_tiling(hidden_states, deterministic, model_mode)


class StrictForwardFamilyTest(absltest.TestCase):
  """The tiled path only passes `return_mtp_hidden_states` to a family that runs the tiled MTP CE."""

  def test_family_without_the_keyword_and_without_mtp_runs_the_tiled_path(self):
    """No `return_mtp_hidden_states` parameter, no `**kwargs`, no MTP: the main CE is still tiled."""
    config = _mini_config(num_vocab_tiling=2, mtp_num_layers=0)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    family = _StrictForwardFamily(_build_model(config, mesh))
    self.assertIsNone(family.mtp)
    self.assertFalse(pre_train_tiled_ce._supports_mtp_hidden_states(family))  # pylint: disable=protected-access
    vocabulary_tiling._LOW_ROWS_WARNED.clear()  # pylint: disable=protected-access
    with self.assertLogs(level="WARNING"):  # 32 rows per tile over 4 devices: below the row threshold
      tiled_loss, tiled_aux = pre_train_bridge.m3_loss_and_aux(family, config, _data(), is_train=True)
    dense_loss, dense_aux = pre_train_bridge.m3_loss_and_aux(
        family, _mini_config(num_vocab_tiling=1, mtp_num_layers=0), _data(), is_train=True
    )
    _assert_close(tiled_loss, dense_loss, "tiled vs dense loss of a family without MTP")
    _assert_close(tiled_aux["xent_sum"], dense_aux["xent_sum"], "tiled vs dense xent_sum of a family without MTP")
    # A config that asks for MTP changes nothing for a family without an MTP block.
    with_mtp_config = pre_train_bridge.m3_loss_and_aux(family, _mini_config(num_vocab_tiling=2), _data())[0]
    _assert_close(with_mtp_config, tiled_loss, "a config asking for MTP, on a family without an MTP block")


class TiledGeometryContractTest(absltest.TestCase):
  """The bridge's tiled path checks the tile geometry on the real mesh while tracing."""

  def test_indivisible_tile_rows_fail_fast_at_trace(self):
    """AC-D1: 64 rows / 32 tiles is 2 rows per tile, less than one for each of the 4 devices."""
    config = _mini_config(num_vocab_tiling=32)  # passes config validation on its 12 x 2048 batch
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    model = _build_model(config, mesh)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      with self.assertRaisesRegex(
          ValueError,
          r"num_vocab_tiling=32 .* hidden states of shape \(2, 32, 256\) into 2 rows per tile, which mesh axes"
          r" \(\('fsdp', 2\), \('expert', 2\)\).*2/4 rows per device",
      ):
        jax.jit(lambda m, d: pre_train_bridge.m3_loss_and_aux(m, config, d, is_train=True))(model, _data())

  def test_missing_mesh_fails_fast(self):
    """AC-D2: an unplaced model reports the missing mesh instead of a `NamedSharding` `TypeError`."""
    config = _mini_config(num_vocab_tiling=2)
    model = m3_models.create_model(config, mesh=None)
    self.assertIsNone(model.mesh)
    with self.assertRaisesRegex(ValueError, "vocabulary tiling needs the driver's device mesh.*mesh=None"):
      pre_train_bridge.m3_loss_and_aux(model, config, _data(), is_train=True)


class _HiddenStatesModel:
  """Returns hidden states where the bridge expects logits."""

  def __init__(self, model):
    self._model = model

  def __call__(self, *args, **kwargs):
    return self._model(*args, return_hidden_states=True, **kwargs)

  def __getattr__(self, name):
    return getattr(self._model, name)


class _NoLogitsModel:
  """A model whose forward returns hidden states in place of logits (so the bridge never gets logits)."""

  def __init__(self, model):
    self._model = model

  def __call__(self, *args, **kwargs):
    return self._model(*args, return_hidden_states=True, **kwargs)

  def __getattr__(self, name):
    return getattr(self._model, name)


if __name__ == "__main__":
  absltest.main()
