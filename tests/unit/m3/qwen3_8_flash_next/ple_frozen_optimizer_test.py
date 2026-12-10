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

"""The PLE n-gram table is frozen end to end: no AdamW m/v, no weight decay, no update, no gradient.

Every check goes through the production optimizer entry point `optimizers.get_optimizer(config, schedule,
model, mesh=...)` with `adamw_mask=[]` and `adam_weight_decay > 0`, so the fact that the PLE table gets no weight
decay cannot come from any AdamW weight-decay mask. The e2e script no longer sets `adamw_mask`. Both model
shapes are covered: `scan_layers=False` (the
table lives at `decoder/layers_1/ple/...`) and `scan_layers=True` (`decoder/ple/...`). Each scan setting
also builds a negative-control model whose table is a plain `nnx.Param` again (the pre-fix type).

Each class builds its models once in `setUpClass` and shares them across its tests.
"""

from typing import Any
import unittest

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import UntrainableParam, variable_collection_name
from maxtext.configs import pyconfig  # pylint: disable=no-name-in-module
from maxtext.m3 import models as m3_models  # pylint: disable=no-name-in-module
from maxtext.m3.train import pre_train_bridge  # pylint: disable=no-name-in-module
from maxtext.optimizers import optimizers
from maxtext.utils import globals as maxtext_globals  # pylint: disable=no-name-in-module
from maxtext.utils import maxtext_utils, model_creation_utils
import numpy as np
import optax
import pytest

_PLE_LEAF = "ple_embedding/ngram_embedding/embedding"
_TRAINABLE = "lm_head/kernel"
# Trainable weights of the PLE layer itself; `conv1d` and `norm_conv` are left out because the conv kernel is
# zero-initialised, so nothing reaches them on the first step.
_PLE_NEIGHBOURS = ("key_proj/kernel", "value_proj/kernel", "norm_key/scale")

_LR = 1e-3
_WEIGHT_DECAY = 0.1


def _mini_config(scan_layers: bool):
  """The mini twin of qwen3.8-flash-next on a 2x2 (fsdp, expert) mesh, with AdamW weight decay on and no mask."""
  return pyconfig.initialize(
      [None, f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"],
      model_name="qwen3.8-flash-next-mini",
      override_model_config=True,
      scan_layers=scan_layers,
      packing=False,
      dtype="float32",
      weight_dtype="float32",
      run_name="ple_frozen_optimizer_test",
      skip_jax_distributed_system=True,
      ici_fsdp_parallelism=2,
      ici_expert_parallelism=2,
      opt_type="adamw",
      adamw_mask=[],
      adam_weight_decay=_WEIGHT_DECAY,
      mtp_num_layers=0,
  )


def _flatten(tree) -> dict[str, Any]:
  """`{"a/b/c": leaf}` for every leaf of a pytree, e.g. an `nnx.State` (the leaves are then `nnx.Variable`s)."""
  return {"/".join(str(key) for key in path): var for path, var in nnx.to_flat_state(tree)}


def _ple_dir(scan_layers: bool) -> str:
  """The `.../ple/` module holding the table and its trainable projections."""
  return "decoder/ple/" if scan_layers else "decoder/layers_1/ple/"


def _ple_path(scan_layers: bool) -> str:
  return _ple_dir(scan_layers) + _PLE_LEAF


def _is_masked(leaf) -> bool:
  """True for optax's placeholder for a weight that gets no state and no update."""
  return isinstance(leaf, optax.MaskedNode)


def _raw(leaves: dict[str, Any], path: str):
  """The leaf's value without `UntrainableParam.get_value()`'s `stop_gradient`, i.e. without its `nnx.Variable`.

  A leaf that is not a Variable is returned as it is: `freeze_params` masks the whole frozen weight, so in the
  optimizer state its slot is a bare `optax.MaskedNode` (optax stopping at the weight leaves a Variable around one).
  """
  leaf = leaves[path]
  return leaf.get_raw_value() if isinstance(leaf, nnx.Variable) else leaf


def _max_abs(leaf) -> float:
  """`max(abs(leaf))`; a masked leaf (`optax.MaskedNode`) carries no update at all, so it counts as 0."""
  return 0.0 if _is_masked(leaf) else float(jnp.max(jnp.abs(leaf)))


def _moment_state(opt_state):
  """The AdamW `ScaleByAdamState` (`count`, `mu`, `nu`) inside `opt_state`, wherever optax nested it.

  `freeze_params` wraps the optimizer in `optax.multi_transform`, whose state holds the per-label states under
  `inner_states`; without frozen paths optax's `chain` returns a flat tuple. Only the public namedtuple type is
  relied on, not optax's private key names.
  """
  found = []

  def _walk(node):
    if isinstance(node, optax.ScaleByAdamState):
      found.append(node)
    elif isinstance(node, (tuple, list)):
      for child in node:
        _walk(child)
    elif isinstance(node, dict):
      for child in node.values():
        _walk(child)
    else:
      for key in ("inner_states", "inner_state"):
        inner = getattr(node, key, None)
        if isinstance(inner, dict):
          for child in inner.values():
            _walk(child)
        elif inner is not None:
          _walk(inner)

  _walk(opt_state)
  assert len(found) == 1, f"expected one AdamW moment state, found {len(found)}"
  return found[0]


def _one_update(p, u):
  """`p + u` for one leaf, Variable-wrapped or not; a masked update (`optax.MaskedNode`) leaves the weight alone."""
  if _is_masked(u):
    return p
  return p.replace(p.get_raw_value() + u) if isinstance(p, nnx.Variable) else p + u


def _apply_updates(params, updates):
  """`optax.apply_updates` for a tree of `nnx.Variable`s."""
  return jax.tree.map(
      _one_update,
      params,
      updates,
      is_leaf=lambda x: isinstance(x, nnx.Variable) or _is_masked(x),
  )


def _constant_grads(params, value: float):
  """A gradient tree shaped like `params` whose leaves are all `value`."""
  return jax.tree.map(
      lambda v: v.replace(jnp.full(v.get_raw_value().shape, value, v.get_raw_value().dtype)),
      params,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def _update(tx):
  return jax.jit(lambda p, s, g: tx.update(g, s, p)[0])


class _MiniModel:
  """A mini model plus its split params and the optimizer built from it by `get_optimizer`."""

  def __init__(self, scan_layers: bool, regular_param: bool = False):
    self.scan_layers = scan_layers
    self.ple_dir = _ple_dir(scan_layers)
    self.ple_path = _ple_path(scan_layers)
    self.config = _mini_config(scan_layers)
    self.mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(self.config), self.config.mesh_axes)
    with jax.set_mesh(self.mesh):
      self.model = m3_models.create_model(self.config, mesh=self.mesh)
    if regular_param:
      self._make_ple_a_regular_param()
    self.graphdef, self.params, self.rest = nnx.split(self.model, nnx.Param, ...)
    self.tx = optimizers.get_optimizer(self.config, optax.constant_schedule(_LR), self.model, mesh=self.mesh)
    self.opt_state = jax.jit(self.tx.init)(self.params)

  def _make_ple_a_regular_param(self):
    """Negative control: the pre-fix weight type, on this instance only."""
    module = self.model.decoder.ple if self.scan_layers else self.model.decoder.layers_1.ple
    ngram = module.ple_embedding.ngram_embedding
    ngram.embedding = nnx.Param(ngram.embedding.get_raw_value())

  def raw_param(self, path: str):
    return _raw(_flatten(self.params), path)

  def update(self, grad_value: float, path: str):
    """The optimizer's update for `path` when every gradient leaf equals `grad_value`."""
    return _raw(_flatten(_update(self.tx)(self.params, self.opt_state, _constant_grads(self.params, grad_value))), path)

  def apply(self, grad_value: float, path: str):
    """`path` after one step with every gradient leaf equal to `grad_value`."""
    updates = _update(self.tx)(self.params, self.opt_state, _constant_grads(self.params, grad_value))
    return _raw(_flatten(_apply_updates(self.params, updates)), path)

  def loss_grads(self):
    """Gradients of `m3_loss_and_aux` w.r.t. the split params; the PLE table takes part in the forward pass."""
    tokens = jax.device_put(
        jax.random.randint(jax.random.PRNGKey(0), (2, 16), 4, 1000),
        jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec()),
    )
    data = {"inputs": tokens, "targets": tokens, "targets_segmentation": jnp.ones((2, 16), jnp.int32)}

    def loss_fn(params):
      model = nnx.merge(self.graphdef, params, self.rest)
      loss, _ = pre_train_bridge.m3_loss_and_aux(model, self.config, data, is_train=True)
      return loss

    return _flatten(jax.jit(jax.grad(loss_fn))(self.params))


@pytest.mark.cpu_only
class PLEFrozenOptimizerTest(parameterized.TestCase):
  """The frozen PLE table gets no optimizer state, update, decay or gradient; a plain `nnx.Param` does."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if jax.device_count() < 4:
      raise unittest.SkipTest("Needs 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    cls.frozen = {scan: _MiniModel(scan) for scan in (False, True)}
    cls.regular = {scan: _MiniModel(scan, regular_param=True) for scan in (False, True)}

  @classmethod
  def tearDownClass(cls):
    del cls.frozen, cls.regular
    super().tearDownClass()

  @parameterized.parameters((False, "decoder/layers_1/ple/"), (True, "decoder/ple/"))
  def test_untrainable_paths_is_exactly_the_ple_table(self, scan_layers, prefix):
    mini = self.frozen[scan_layers]

    self.assertEqual(optimizers.untrainable_paths(mini.model), frozenset({prefix + _PLE_LEAF}))
    self.assertEqual(mini.raw_param(prefix + _PLE_LEAF).shape, (4064, 64))

  @parameterized.parameters(False, True)
  def test_params_collection_still_holds_the_table(self, scan_layers):
    mini = self.frozen[scan_layers]
    ple_var = _flatten(mini.params)[mini.ple_path]

    self.assertIsInstance(ple_var, UntrainableParam)
    self.assertEqual(variable_collection_name(type(ple_var)), "params")
    self.assertIn(mini.ple_path, _flatten(nnx.state(mini.model, nnx.Param)))
    self.assertEqual(_flatten(nnx.state(mini.model, UntrainableParam)).keys(), {mini.ple_path})

  @parameterized.parameters(False, True)
  def test_abstract_model_has_the_same_frozen_paths(self, scan_layers):
    """`train_compile.get_shaped_inputs` builds the optimizer from the abstract model, not the real one."""
    mini = self.frozen[scan_layers]
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(mini.config, mini.mesh)

    self.assertEqual(optimizers.untrainable_paths(abstract_model), optimizers.untrainable_paths(mini.model))
    self.assertIsInstance(_flatten(nnx.split(abstract_model, nnx.Param, ...)[1])[mini.ple_path], UntrainableParam)

  @parameterized.parameters(False, True)
  def test_ple_has_no_optimizer_state_but_trainable_weights_do(self, scan_layers):
    mini = self.frozen[scan_layers]
    moments = _moment_state(mini.opt_state)
    mu, nu = _flatten(moments.mu), _flatten(moments.nu)

    self.assertEqual(mini.raw_param(_TRAINABLE).shape, (256, 1024))
    for slot in (mu, nu):
      # `_raw` sees through a Variable: the slot holds no array, neither as a bare `MaskedNode` (optax stops at the
      # frozen weight) nor as `UntrainableParam(MaskedNode())` (optax stops inside the Variable).
      self.assertIsInstance(_raw(slot, mini.ple_path), optax.MaskedNode)
      self.assertEqual(_raw(slot, _TRAINABLE).shape, (256, 1024))
    # The table's shape appears nowhere in the state: not as a moment, not as any other array.
    state_shapes = {tuple(x.shape) for x in jax.tree.leaves(mini.opt_state) if hasattr(x, "shape")}
    self.assertIn((256, 1024), state_shapes)
    self.assertNotIn((4064, 64), state_shapes)

  @parameterized.parameters(False, True)
  def test_ple_is_never_updated_or_decayed(self, scan_layers):
    mini = self.frozen[scan_layers]
    before = mini.raw_param(mini.ple_path)

    for grad_value in (1.0, 0.0):
      with self.subTest(fake_grad=grad_value):
        self.assertEqual(_max_abs(mini.update(grad_value, mini.ple_path)), 0.0)
        np.testing.assert_array_equal(np.asarray(mini.apply(grad_value, mini.ple_path)), np.asarray(before))

  @parameterized.parameters(False, True)
  def test_trainable_weight_is_updated_and_decayed(self, scan_layers):
    """Positive control for the decay check: a zero gradient leaves exactly `-lr * wd * w`."""
    mini = self.frozen[scan_layers]
    before = mini.raw_param(_TRAINABLE)
    decay_only = mini.update(0.0, _TRAINABLE)
    with_grad = mini.update(1.0, _TRAINABLE)

    np.testing.assert_allclose(np.asarray(decay_only), np.asarray(-_LR * _WEIGHT_DECAY * before), rtol=1e-4, atol=1e-9)
    # Adam's first step is `lr * (sign(g) + wd * w)` up to the `eps` regularisation: an `lr`-sized update.
    self.assertTrue(0.9 * _LR < float(jnp.max(jnp.abs(with_grad))) < 1.1 * _LR, with_grad)
    self.assertFalse(np.array_equal(np.asarray(mini.apply(1.0, _TRAINABLE)), np.asarray(before)))

  @parameterized.parameters(False, True)
  def test_ple_gets_no_gradient_from_the_training_loss(self, scan_layers):
    mini = self.frozen[scan_layers]
    grads = mini.loss_grads()

    self.assertGreater(float(jnp.max(jnp.abs(grads[_TRAINABLE]))), 0.0)
    self.assertEqual(float(jnp.max(jnp.abs(grads[mini.ple_path]))), 0.0)
    for name in _PLE_NEIGHBOURS:
      self.assertGreater(float(jnp.max(jnp.abs(grads[mini.ple_dir + name]))), 0.0, name)

  @parameterized.parameters(False, True)
  def test_regular_param_control_is_optimized_and_decayed(self, scan_layers):
    """Negative control: with a plain `nnx.Param` every frozen-table assertion must reverse."""
    mini = self.regular[scan_layers]
    before = mini.raw_param(mini.ple_path)

    self.assertEqual(optimizers.untrainable_paths(mini.model), frozenset())
    moments = _moment_state(mini.opt_state)
    # A plain `nnx.Param` takes the trainable branch, so its slot is a Variable around a full-size array.
    for slot in (moments.mu, moments.nu):
      self.assertEqual(_raw(_flatten(slot), mini.ple_path).shape, (4064, 64))
    decay_only = np.asarray(mini.update(0.0, mini.ple_path))
    np.testing.assert_allclose(decay_only, np.asarray(-_LR * _WEIGHT_DECAY * before), rtol=1e-4, atol=1e-9)
    self.assertTrue(0.9 * _LR < float(jnp.max(jnp.abs(mini.update(1.0, mini.ple_path)))) < 1.1 * _LR)
    self.assertFalse(np.array_equal(np.asarray(mini.apply(1.0, mini.ple_path)), np.asarray(before)))

  @parameterized.parameters(False, True)
  def test_gradient_is_stopped_at_the_lookup_even_for_a_regular_param(self, scan_layers):
    """The negative control does NOT reverse the gradient check: `_frozen_embed_lookup` stops the gradient of
    whatever variable holds the table, so the zero gradient is guaranteed by the lookup, not by the type.
    This is why `UntrainableParam` is needed for the optimizer state and weight decay (which it does not stop)."""
    mini = self.regular[scan_layers]

    self.assertEqual(float(jnp.max(jnp.abs(mini.loss_grads()[mini.ple_path]))), 0.0)


if __name__ == "__main__":
  absltest.main()
