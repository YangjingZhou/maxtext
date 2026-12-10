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

"""Tile geometry and z-loss contract of `vocab_tiling_nnx_loss` (the standard `train.py` path).

`train.py`'s `loss_fn` slices data to the logical micro batch (`num_devices * per_device_batch_size`),
so the hidden states traced here span all 4 devices; the batch x sequence rows of one tile are split
over the fsdp axis, and `rows_per_device_per_tile` is `batch * seq // num_vocab_tiling // 4`. The
tests pin that value, the fail-fast errors (indivisible or sub-1 rows, missing mesh), the one-shot
host-side efficiency warning, and the z-loss contract: the coefficient is a required keyword-only
argument of `vocab_tiling_nnx_loss` and `tiled_cross_entropy`, and the standard path through
`train.py` still produces the z-loss of `config.z_loss_multiplier`.
"""

from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp

from maxtext.configs import pyconfig
from maxtext.m3.train import pre_train_tiled_ce  # pylint: disable=no-name-in-module
from maxtext.trainers.pre_train import train as pre_train_train  # pylint: disable=no-name-in-module
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.utils import vocabulary_tiling
from maxtext.utils.vocabulary_tiling import vocab_tiling_nnx_loss, rows_per_device_per_tile

from tests.utils.test_helpers import get_test_config_path

_SEQ, _EMB, _BATCH = 64, 32, 4


def _config(num_vocab_tiling=4, z_loss_multiplier=1e-4, per_device_batch_size=1, num_layers=0):
  """Tiny NNX Transformer on a 4-device fsdp mesh: 4 rows per device of the flattened batch."""
  return pyconfig.initialize(
      [None, get_test_config_path(), "base_emb_dim=32", "vocab_size=128"],
      run_name="vocab_tiling_geometry",
      enable_checkpointing=False,
      enable_dropout=False,
      max_target_length=_SEQ,
      per_device_batch_size=per_device_batch_size,
      logits_via_embedding=False,
      base_num_decoder_layers=num_layers,
      dtype="float32",
      matmul_precision="high",
      ici_fsdp_parallelism=4,
      num_vocab_tiling=num_vocab_tiling,
      z_loss_multiplier=z_loss_multiplier,
  )


def _data(batch, seed=7):
  """A batch of `batch` sequences: the `train.loss_fn` inputs (`vocab_tiling_nnx_loss` reads the `targets*`)."""
  rng_inputs, rng_targets = jax.random.split(jax.random.PRNGKey(seed), 2)
  return {
      "inputs": jax.random.randint(rng_inputs, (batch, _SEQ), 0, 128),
      "inputs_position": jnp.broadcast_to(jnp.arange(_SEQ, dtype=jnp.int32), (batch, _SEQ)),
      "inputs_segmentation": jnp.ones((batch, _SEQ), dtype=jnp.int32),
      "targets": jax.random.randint(rng_targets, (batch, _SEQ), 0, 128),
      "targets_segmentation": jnp.ones((batch, _SEQ)),
  }


def _hidden_and_data(batch):
  """Random hidden states `[batch, seq, emb]` and a matching batch."""
  rng_hidden = jax.random.PRNGKey(7)
  hidden = jax.random.normal(rng_hidden, (batch, _SEQ, _EMB), dtype=jnp.float32)
  return hidden, _data(batch)


class VocabTilingGeometryTest(absltest.TestCase):
  """Rows per device per tile follow the live mesh axes of the tile axis; bad geometry fails fast."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg = _config()
    cls.mesh = maxtext_utils.get_mesh_from_config(cls.cfg)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cls.cfg)
    with nn_partitioning.axis_rules(cls.cfg.logical_axis_rules):
      cls.model = model_creation_utils.from_config(cls.cfg, mesh=cls.mesh, rngs=rngs)

  def _rows(self, shape, num_vocab_tiling, rules=None):
    with nn_partitioning.axis_rules(self.cfg.logical_axis_rules if rules is None else rules):
      return rows_per_device_per_tile(self.mesh, shape, num_vocab_tiling)

  def test_rows_follow_the_logical_shape_not_a_per_device_one(self):
    """The traced batch is the logical micro batch (num_devices x per_device_batch_size)."""
    # per_device_batch_size=2 on 4 devices: `train.py` traces the logical batch 8, i.e. 2 x 64 / 2 = 64
    # rows per fsdp device for 2 tiles.
    config = _config(per_device_batch_size=2)
    self.assertEqual((config.micro_batch_size_to_train_on, config.num_target_devices), (8, 4))
    with nn_partitioning.axis_rules(config.logical_axis_rules):
      self.assertEqual(rows_per_device_per_tile(self.mesh, (8, _SEQ, _EMB), 2), (64, 256, (("fsdp", 4),)))
      self.assertEqual(rows_per_device_per_tile(self.mesh, (8, _SEQ, _EMB), 4), (32, 128, (("fsdp", 4),)))
      # Had `hidden_shape` been the per-device batch (2), the same tiles would report 4x fewer rows.
      self.assertEqual(rows_per_device_per_tile(self.mesh, (2, _SEQ, _EMB), 2), (16, 64, (("fsdp", 4),)))

  def test_rows_follow_the_tile_axis_rule(self):
    """The tile rows sit on fsdp: `batch * seq // tiles // 4`, replicated without a rule or a live axis."""
    self.assertEqual(self._rows((_BATCH, _SEQ, _EMB), 4), (16, 64, (("fsdp", 4),)))
    self.assertEqual(self._rows((_BATCH, _SEQ, _EMB), 16), (4, 16, (("fsdp", 4),)))
    # No rule for the tile axis (or no rule context at all, as outside `train.py`): every device holds
    # whole tiles. The logical rules are the single source, not a hard-coded axis list.
    self.assertEqual(self._rows((_BATCH, _SEQ, _EMB), 4, rules=[]), (64, 64, ()))
    without_tile_rule = tuple(r for r in self.cfg.logical_axis_rules if r[0] != vocabulary_tiling.TILE_ROWS_LOGICAL_AXIS)
    with nn_partitioning.axis_rules(without_tile_rule):
      self.assertEqual(rows_per_device_per_tile(self.mesh, (_BATCH, _SEQ, _EMB), 4), (64, 64, ()))

  def test_indivisible_or_sub_one_rows_raise_an_actionable_error(self):
    """2 rows per tile cannot give 4 devices a whole row; the message names every knob."""
    with self.assertRaisesRegex(
        ValueError,
        r"num_vocab_tiling=128 .* hidden states of shape \(4, 64, 32\) into 2 rows per tile, which mesh axes"
        r" \(\('fsdp', 4\),\).*2/4 rows per device.*Lower `num_vocab_tiling`, raise `per_device_batch_size`",
    ):
      self._rows((_BATCH, _SEQ, _EMB), 128)
    # 1 row per device per tile is the smallest legal geometry.
    self.assertEqual(self._rows((_BATCH, _SEQ, _EMB), 64), (1, 4, (("fsdp", 4),)))

  def test_loss_fails_fast_at_trace_on_bad_geometry(self):
    """A batch smaller than the config assumed is caught at trace time from static shapes, before device work."""
    # Config time sees 4 x 64 rows / 64 tiles = 4 rows per tile, 1 per fsdp device: legal. The traced
    # batch has 64 rows / 64 tiles = 1 row per tile, which the 4 fsdp devices cannot share.
    hidden, data = _hidden_and_data(batch=1)
    with nn_partitioning.axis_rules(self.cfg.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, r"num_vocab_tiling=64 .* \(1, 64, 32\) into 1 rows per tile"):
        vocab_tiling_nnx_loss(
            self.model,
            hidden,
            data,
            _config(num_vocab_tiling=64, per_device_batch_size=4),
            is_train=True,
            z_loss_multiplier=0.0,
        )

  def test_missing_mesh_is_an_actionable_error(self):
    """`mesh=None` no longer surfaces as a `TypeError` from `NamedSharding`."""
    model = nnx.clone(self.model)
    model.mesh = None  # an unplaced model, as CPU tests build them
    hidden, data = _hidden_and_data(batch=_BATCH)
    with nn_partitioning.axis_rules(self.cfg.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "vocabulary tiling needs the driver's device mesh.*mesh=None"):
        vocab_tiling_nnx_loss(model, hidden, data, self.cfg, is_train=True, z_loss_multiplier=0.0)

  def test_low_rows_warn_once_per_geometry_on_the_host(self):
    """Below MIN_ROWS_PER_DEVICE_PER_TILE one warning per geometry is logged, from the tracing host."""
    vocabulary_tiling._LOW_ROWS_WARNED.clear()  # pylint: disable=protected-access
    threshold = vocabulary_tiling.MIN_ROWS_PER_DEVICE_PER_TILE
    shape = (16, _SEQ, _EMB)  # 1024 logical rows, split over the 4 fsdp devices
    with (
        nn_partitioning.axis_rules(self.cfg.logical_axis_rules),
        mock.patch.object(vocabulary_tiling.max_logging, "warning") as warn,
        mock.patch.object(vocabulary_tiling.max_logging, "log") as log,
    ):
      check = vocabulary_tiling._check_tile_geometry  # pylint: disable=protected-access
      # 128 rows per tile, 32 per device: a pathological geometry (per_device_batch_size x seq / T
      # of 128 or less when the tile axes hold every device) warns exactly once.
      self.assertEqual(check(self.mesh, shape, 8), 32)
      warn.assert_called_once()
      self.assertRegex(
          warn.call_args.args[0],
          r"num_vocab_tiling=8 leaves only 32 row\(s\) per device per tile \(128 rows per tile over mesh"
          r" axes \(\('fsdp', 4\),\)\), below MIN_ROWS_PER_DEVICE_PER_TILE=64",
      )
      check(self.mesh, shape, 8)
      warn.assert_called_once()  # the same geometry does not warn twice
      # On the threshold (256 / 4 = 64 rows) and above it: no warning. The recommended topologies sit
      # here (per_device_batch_size=2, seq=2048: T=8 -> 512 and T=16 -> 256 rows per device).
      self.assertEqual(check(self.mesh, shape, 4), threshold)
      self.assertEqual(check(self.mesh, shape, 2), 2 * threshold)
      warn.assert_called_once()
    log.assert_not_called()

  def test_threshold_caps_the_weight_re_read_overhead(self):
    """MIN_ROWS_PER_DEVICE_PER_TILE caps the weight re-read overhead of a tile's lm_head GEMM.

    One tile's GEMM `[rows, emb] x [emb, vocab]` reads the whole weight once and does `2 * emb * vocab`
    FLOPs per row, so the overhead is `t_weight / (rows * t_row) = 2 * flops_per_s / (hbm_bytes_per_s
    * rows)` per device. At the TPU 7x BF16 peak of one JAX device (one TensorCore: 1.1535e12
    FLOP/s, HBM 3.69e12 B/s) it is 0.625 / rows.
    """
    emb, vocab = 2560, 248320
    weight_bytes, flops_per_row = emb * vocab * 4, 2 * emb * vocab
    t_weight = weight_bytes / 3.69e12
    t_row = flops_per_row / 1.1535e12
    threshold = vocabulary_tiling.MIN_ROWS_PER_DEVICE_PER_TILE
    self.assertEqual(threshold, 64)
    self.assertAlmostEqual(t_weight / t_row, 0.625, delta=0.001)  # rows whose compute equals one weight read
    self.assertLessEqual(t_weight / (threshold * t_row), 0.01)  # <= 1% of the GEMM time at the threshold
    self.assertGreater(t_weight / (1 * t_row), 0.6)  # 1 row per device: the weight read costs 60% extra

  def test_z_loss_coefficient_is_required(self):
    """(a) No default: omitting the coefficient of `vocab_tiling_nnx_loss` is a `TypeError`."""
    hidden, data = _hidden_and_data(batch=_BATCH)
    with nn_partitioning.axis_rules(self.cfg.logical_axis_rules):
      # The two calls below are intentionally malformed: no coefficient / positional coefficient.
      # pylint: disable=missing-kwoa,too-many-function-args
      with self.assertRaisesRegex(TypeError, "z_loss_multiplier"):
        vocab_tiling_nnx_loss(self.model, hidden, data, self.cfg, is_train=True)
      # Keyword-only, as before.
      with self.assertRaises(TypeError):
        vocab_tiling_nnx_loss(self.model, hidden, data, self.cfg, True, None, None, self.cfg.z_loss_multiplier)
      # pylint: enable=missing-kwoa,too-many-function-args
      # An explicit coefficient is honored: the config's gives z > 0 and moves the loss by it; 0 gives 0.
      loss_config, z_config = vocab_tiling_nnx_loss(
          self.model, hidden, data, self.cfg, is_train=True, z_loss_multiplier=self.cfg.z_loss_multiplier
      )
      loss_zero, z_zero = vocab_tiling_nnx_loss(self.model, hidden, data, self.cfg, is_train=True, z_loss_multiplier=0.0)
    self.assertGreater(float(z_config), 0.0)
    self.assertEqual(float(z_zero), 0.0)
    _assert_close(float(loss_config) - float(loss_zero), float(z_config), "loss(z) - loss(0)", atol=1e-3)
    self.assertTrue(float(loss_config) > float(loss_zero))

  def test_tiled_cross_entropy_requires_the_coefficient(self):
    """(c) The m3 tiled CE takes the coefficient as a required keyword-only argument too."""
    # Intentionally malformed: no coefficient.
    # pylint: disable=missing-kwoa
    with self.assertRaisesRegex(TypeError, "z_loss_multiplier"):
      pre_train_tiled_ce.tiled_cross_entropy(object(), object(), object(), config=self.cfg, loss_module=object())
    # pylint: enable=missing-kwoa


class TrainPathZLossTest(absltest.TestCase):
  """The standard path: `train.py`'s `loss_fn` hands `config.z_loss_multiplier` to the tiled loss."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # One decoder layer: `train.loss_fn`'s training forward needs a real decoder stack.
    cls.config = _config(num_layers=1)
    cls.mesh = maxtext_utils.get_mesh_from_config(cls.config)
    with nn_partitioning.axis_rules(cls.config.logical_axis_rules):
      cls.model = model_creation_utils.from_config(
          cls.config, mesh=cls.mesh, rngs=maxtext_utils_nnx.create_nnx_rngs(cls.config)
      )

  def _train_loss_fn(self, z_loss_multiplier):
    """`(loss, aux)` of `train.loss_fn`, jitted as `train_step` runs it, plus its hidden states and data."""
    config = _config(z_loss_multiplier=z_loss_multiplier, num_layers=1)  # micro batch = 4 devices x 1
    data = _data(batch=config.micro_batch_size_to_train_on)
    with nn_partitioning.axis_rules(config.logical_axis_rules):
      loss_and_aux = jax.jit(lambda m, d: pre_train_train.loss_fn(m, config, d, None, None, is_train=True))(
          nnx.clone(self.model), data
      )
    return loss_and_aux, data

  def _decoder_hidden_states(self, data):
    """The hidden states `loss_fn` feeds to the tiled loss, i.e. the ones its forward sows (no dropout)."""

    def hidden_of(m, d):
      m(
          decoder_input_tokens=d["inputs"],
          decoder_positions=d["inputs_position"],
          decoder_segment_ids=d["inputs_segmentation"],
          enable_dropout=False,
          decoder_target_tokens=d["targets"],
          decoder_target_mask=d["targets_segmentation"],
      )
      return nnx.pop(m, nnx.Intermediate).to_pure_dict()["decoder"]["hidden_states"][0]

    with nn_partitioning.axis_rules(self.config.logical_axis_rules):
      return jax.jit(hidden_of)(nnx.clone(self.model), data)

  def _dense_reference(self, z_loss_multiplier, hidden, data):
    """`(loss, z_loss)` of the full-vocab `max_utils.cross_entropy_with_logits` on the same hidden states."""
    mask = data["targets_segmentation"] != 0
    total_weights = jnp.sum(mask)

    def reference(h):
      logits = self.model.logits_from_hidden_states_for_vocab_tiling(h, True, "train")
      xent, z_loss = max_utils.cross_entropy_with_logits(
          logits, jax.nn.one_hot(data["targets"], self.config.vocab_size), z_loss=z_loss_multiplier
      )
      xent_sum, z_loss_sum = jnp.sum(xent * mask), jnp.sum(z_loss * mask)
      return xent_sum / (total_weights + 1e-8), z_loss_sum / (total_weights + 1e-8)  # xent already holds z

    with nn_partitioning.axis_rules(self.config.logical_axis_rules):
      return jax.jit(reference)(hidden)

  def test_train_path_reports_the_configured_z_loss(self):
    """(b) z_loss_multiplier > 0: the standard tiled path reports its z-loss (> 0); 0: exactly 0."""
    vocabulary_tiling._LOW_ROWS_WARNED.clear()  # pylint: disable=protected-access
    with self.assertLogs(level="WARNING"):
      (loss_z, aux_z), data = self._train_loss_fn(self.config.z_loss_multiplier)
    (loss_0, aux_0), _ = self._train_loss_fn(0.0)
    self.assertGreater(float(aux_z["z_loss"]), 0.0)
    self.assertEqual(float(aux_0["z_loss"]), 0.0)
    hidden = self._decoder_hidden_states(data)
    ref_z, ref_z_value = self._dense_reference(self.config.z_loss_multiplier, hidden, data)
    ref_0, _ = self._dense_reference(0.0, hidden, data)
    _assert_close(aux_z["z_loss"], ref_z_value, "reported z_loss vs dense reference", rtol=1e-4, atol=1e-6)
    _assert_close(loss_z, ref_z, "loss with z-loss vs dense reference", rtol=1e-4, atol=1e-5)
    _assert_close(loss_0, ref_0, "loss without z-loss vs dense reference", rtol=1e-4, atol=1e-5)
    _assert_close(float(loss_z) - float(loss_0), float(aux_z["z_loss"]), "loss(z) - loss(0)", rtol=1e-4, atol=1e-6)


def _assert_close(actual, expected, msg, *, rtol=1e-5, atol=1e-6):
  if not jnp.allclose(jnp.asarray(actual), jnp.asarray(expected), rtol=rtol, atol=atol):
    raise AssertionError(f"{msg}: {actual} vs {expected}")


if __name__ == "__main__":
  absltest.main()
