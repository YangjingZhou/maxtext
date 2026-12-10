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

"""Tests for `mfu_peak_tflops_per_device`, the key that makes `record_train_metrics` report `perf/mfu`."""

import sys

import pytest

from maxtext.common.metric_logger import MetadataKey, MetricLogger
from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path

_KEY = "mfu_peak_tflops_per_device"
_TPU7X_PEAK_PER_DEVICE = 1153.5
_PER_DEVICE_TFLOPS = 1000.0
_PER_DEVICE_TOKENS = 2048.0
_STEP_TIME = 2.0


def _config(*cli_overrides, **overrides):
  """Builds the real config, so the key is parsed and validated on the same path as in training."""
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path(), *cli_overrides],
      run_name="metric_logger_mfu_peak",
      enable_checkpointing=False,
      log_config=False,
      skip_jax_distributed_system=True,
      **overrides,
  )


def _record_train_metrics(config):
  """Records one post-rampup step and returns the scalar metrics."""
  logger = MetricLogger.__new__(MetricLogger)  # skip __init__: no writers, MLRun or wandb
  logger.config = config
  logger.metadata = {MetadataKey.PER_DEVICE_TFLOPS: _PER_DEVICE_TFLOPS, MetadataKey.PER_DEVICE_TOKENS: _PER_DEVICE_TOKENS}
  logger.learning_rate_schedule = lambda step: 0.0
  logger.performance_metric_queue = None
  metrics = {"scalar": {}}
  logger.record_train_metrics(metrics, step=config.rampup_end_step, step_time=_STEP_TIME)
  return metrics["scalar"]


def test_default_none_reports_tflops_but_no_mfu():
  scalars = _record_train_metrics(_config())
  assert scalars["perf/per_device_tflops_per_sec"] == pytest.approx(_PER_DEVICE_TFLOPS / _STEP_TIME)
  assert "perf/mfu" not in scalars


def test_positive_peak_reports_mfu():
  scalars = _record_train_metrics(_config(**{_KEY: _TPU7X_PEAK_PER_DEVICE}))
  assert scalars["perf/mfu"] == pytest.approx(scalars["perf/per_device_tflops_per_sec"] / _TPU7X_PEAK_PER_DEVICE)


def test_cli_override_parses_as_float_and_reports_mfu():
  config = _config(f"{_KEY}={_TPU7X_PEAK_PER_DEVICE}")
  assert isinstance(getattr(config, _KEY), float)
  assert getattr(config, _KEY) == _TPU7X_PEAK_PER_DEVICE
  scalars = _record_train_metrics(config)
  assert scalars["perf/mfu"] == pytest.approx(scalars["perf/per_device_tflops_per_sec"] / _TPU7X_PEAK_PER_DEVICE)


@pytest.mark.parametrize(
    "peak",
    [0, 0.0, -_TPU7X_PEAK_PER_DEVICE, float("nan"), float("inf"), float("-inf")],
    ids=["int-zero", "zero", "negative", "nan", "pos-inf", "neg-inf"],
)
def test_non_finite_or_non_positive_peak_fails_fast(peak):
  with pytest.raises(ValueError, match=_KEY):
    _config(**{_KEY: peak})
