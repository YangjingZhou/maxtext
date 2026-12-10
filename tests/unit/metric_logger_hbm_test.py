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

"""Tests for the runtime HBM scalars of `record_train_metrics` and the `host` tag of local metric rows."""

import json
import sys
from types import SimpleNamespace

import jax
import pytest

from maxtext.common.metric_logger import MetadataKey, MetricLogger
from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path

_GIB = 2**30
_STEP_TIME = 2.0
_PEAK_KEY = "perf/peak_hbm_gib"
_IN_USE_KEY = "perf/hbm_in_use_gib"
_UTILIZATION_KEY = "perf/hbm_utilization_pct"
_STALE_ROW = json.dumps({"step": 0.0, "run_name": "stale", "host": 0, "learning/loss": 1.0}) + "\n"


class _FakeDevice:
  """A local device whose `memory_stats()` returns `stats`, or raises it when `stats` is an exception."""

  def __init__(self, stats):
    self._stats = stats

  def memory_stats(self):
    if isinstance(self._stats, Exception):
      raise self._stats
    return self._stats


def _stats(in_use_gib, peak_gib=None, limit_gib=94, reported_peak=False):
  """A device's counters in bytes. With no `peak_gib`, `peak_bytes_in_use` is left out, as a backend that has no such
  counter does, unless `reported_peak` gives a value for the backend to report anyway (None, -1, a non-number).
  """
  stats = {"bytes_in_use": in_use_gib * _GIB, "bytes_limit": limit_gib * _GIB}
  if peak_gib is not None:
    stats["peak_bytes_in_use"] = peak_gib * _GIB
  elif reported_peak is not False:
    stats["peak_bytes_in_use"] = reported_peak
  return stats


def _config(metrics_file=""):
  """Builds the real config, as `pre_train/train.py` hands it to `MetricLogger`."""
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      run_name="metric_logger_peak_hbm",
      enable_checkpointing=False,
      log_config=False,
      skip_jax_distributed_system=True,
      metrics_file=metrics_file,
  )


def _make_logger(config):
  logger = MetricLogger.__new__(MetricLogger)  # skip __init__: no writers, MLRun or wandb
  logger.config = config
  logger.metadata = {MetadataKey.PER_DEVICE_TFLOPS: 1000.0, MetadataKey.PER_DEVICE_TOKENS: 2048.0}
  logger.learning_rate_schedule = lambda step: 0.0
  logger.performance_metric_queue = None
  return logger


def _patch_hbm_devices(monkeypatch, hbm_devices):
  """Makes the backend-less `jax.local_devices()` of the HBM sample call `hbm_devices()`.

  `jax.local_devices(backend="cpu")`, the learning-rate schedule's own lookup, keeps answering the real CPU devices.
  """
  real_local_devices = jax.local_devices

  def local_devices(*, backend=None):
    return real_local_devices(backend=backend) if backend is not None else hbm_devices()

  monkeypatch.setattr(jax, "local_devices", local_devices)


def _record(logger, step):
  metrics = {"scalar": {}}
  logger.record_train_metrics(metrics, step, step_time=_STEP_TIME)
  return metrics["scalar"]


def test_hbm_scalars_take_the_largest_value_over_local_devices(monkeypatch):
  _patch_hbm_devices(monkeypatch, lambda: [_FakeDevice(_stats(10, peak_gib=30)), _FakeDevice(_stats(20, peak_gib=50))])
  scalars = _record(_make_logger(_config()), step=0)

  assert scalars[_PEAK_KEY] == 50.0
  assert scalars[_IN_USE_KEY] == 20.0
  assert scalars[_UTILIZATION_KEY] == pytest.approx(100.0 * 50 / 94)
  # The sample is additive: the scalars that were reported before are unchanged.
  assert scalars["perf/step_time_seconds"] == _STEP_TIME
  assert scalars["learning/current_learning_rate"] == 0.0


def test_peak_hbm_keeps_the_high_water_mark_once_hbm_is_freed(monkeypatch):
  """peak is what the backend's counter says, neither the instantaneous amount nor a maximum taken by this code."""
  counters = _stats(20, peak_gib=50)
  _patch_hbm_devices(monkeypatch, lambda: [_FakeDevice(counters)])
  logger = _make_logger(_config())

  assert _record(logger, step=0)[_IN_USE_KEY] == 20.0
  counters["bytes_in_use"] = 5 * _GIB
  scalars = _record(logger, step=1)

  assert scalars[_PEAK_KEY] == 50.0
  assert scalars[_IN_USE_KEY] == 5.0
  assert scalars[_UTILIZATION_KEY] == pytest.approx(100.0 * 50 / 94)


def test_utilization_uses_peak_and_the_smallest_limit_after_rampup(monkeypatch):
  _patch_hbm_devices(
      monkeypatch, lambda: [_FakeDevice(_stats(20, peak_gib=30)), _FakeDevice(_stats(10, peak_gib=50, limit_gib=90))]
  )
  config = _config()
  scalars = _record(_make_logger(config), step=config.rampup_end_step)

  assert scalars[_PEAK_KEY] == 50.0
  assert scalars[_IN_USE_KEY] == 20.0
  assert scalars[_UTILIZATION_KEY] == pytest.approx(100.0 * 50 / 90)
  assert scalars["perf/per_device_tflops_per_sec"] == pytest.approx(1000.0 / _STEP_TIME)


@pytest.mark.parametrize(
    ("devices", "expected_peak_gib"),
    [
        pytest.param([_stats(10), _stats(20)], 20.0, id="no-device-has-peak"),
        pytest.param([_stats(10, peak_gib=30), _stats(20)], 30.0, id="one-device-has-peak"),
        pytest.param([_stats(10, peak_gib=30), _stats(50)], 50.0, id="fallback-is-the-largest"),
        pytest.param([_stats(10, peak_gib=30), _stats(40, peak_gib=None, reported_peak=None)], 40.0, id="null-peak"),
        pytest.param([_stats(10, peak_gib=30), _stats(40, reported_peak=-1)], 40.0, id="unavailable-peak"),
        pytest.param([_stats(10, peak_gib=30), _stats(40, reported_peak="45 GiB")], 40.0, id="not-a-number-peak"),
    ],
)
def test_peak_hbm_falls_back_to_bytes_in_use_of_the_device_without_peak(monkeypatch, devices, expected_peak_gib):
  in_use_gib = max(device["bytes_in_use"] / _GIB for device in devices)
  _patch_hbm_devices(monkeypatch, lambda: [_FakeDevice(device) for device in devices])
  scalars = _record(_make_logger(_config()), step=0)

  assert scalars[_PEAK_KEY] == expected_peak_gib
  assert scalars[_IN_USE_KEY] == in_use_gib
  assert scalars[_UTILIZATION_KEY] == pytest.approx(100.0 * expected_peak_gib / 94)


@pytest.mark.parametrize(
    "device_without_limit",
    [
        pytest.param({"bytes_in_use": 10 * _GIB}, id="missing-bytes-limit"),
        pytest.param({"bytes_in_use": 10 * _GIB, "bytes_limit": -1}, id="unavailable-bytes-limit"),
    ],
)
def test_utilization_is_skipped_when_a_device_has_no_bytes_limit(monkeypatch, device_without_limit):
  _patch_hbm_devices(monkeypatch, lambda: [_FakeDevice(device_without_limit), _FakeDevice(_stats(12, peak_gib=30))])
  scalars = _record(_make_logger(_config()), step=0)

  assert scalars[_PEAK_KEY] == 30.0
  assert scalars[_IN_USE_KEY] == 12.0
  assert _UTILIZATION_KEY not in scalars


@pytest.mark.parametrize(
    "devices",
    [
        pytest.param([_FakeDevice(None)], id="none"),
        pytest.param(
            [_FakeDevice({"peak_bytes_in_use": 50 * _GIB, "bytes_limit": 94 * _GIB})], id="missing-bytes-in-use"
        ),
        pytest.param([_FakeDevice({"bytes_in_use": None, "peak_bytes_in_use": 50 * _GIB})], id="null-bytes-in-use"),
        pytest.param([_FakeDevice({"bytes_in_use": -1, "peak_bytes_in_use": 50 * _GIB})], id="unavailable-bytes-in-use"),
        pytest.param([_FakeDevice({"bytes_in_use": "20 GiB", "peak_bytes_in_use": 30 * _GIB})], id="not-a-number"),
        pytest.param(
            [
                _FakeDevice(_stats(20, peak_gib=30)),
                _FakeDevice(RuntimeError("MemoryStats is only supported for addressable devices")),
            ],
            id="raises",
        ),
        pytest.param(
            [_FakeDevice(_stats(20, peak_gib=30)), _FakeDevice(NotImplementedError("no memory stats"))],
            id="not-implemented",
        ),
        pytest.param([_FakeDevice(_stats(20, peak_gib=30)), SimpleNamespace(platform="tpu")], id="no-memory-stats"),
        pytest.param([], id="no-local-device"),
    ],
)
def test_hbm_scalars_are_skipped_when_any_device_cannot_report(monkeypatch, devices):
  _patch_hbm_devices(monkeypatch, lambda: devices)
  config = _config()
  scalars = _record(_make_logger(config), step=config.rampup_end_step)

  assert _PEAK_KEY not in scalars
  assert _IN_USE_KEY not in scalars
  assert _UTILIZATION_KEY not in scalars
  assert scalars["perf/per_device_tflops_per_sec"] == pytest.approx(1000.0 / _STEP_TIME)
  assert scalars["perf/per_device_tokens_per_sec"] == pytest.approx(2048.0 / _STEP_TIME)


def test_hbm_scalars_are_skipped_when_local_devices_cannot_be_listed(monkeypatch):
  def raise_runtime_error():
    raise RuntimeError("backend is gone")

  _patch_hbm_devices(monkeypatch, raise_runtime_error)
  scalars = _record(_make_logger(_config()), step=0)

  assert _PEAK_KEY not in scalars
  assert _IN_USE_KEY not in scalars
  assert _UTILIZATION_KEY not in scalars
  assert scalars["perf/step_time_seconds"] == _STEP_TIME


def test_cpu_devices_report_no_hbm_scalars():
  """CPU devices answer `memory_stats()` with None, so the CPU unit tests and CI get no HBM rows."""
  scalars = _record(_make_logger(_config()), step=0)

  assert _PEAK_KEY not in scalars
  assert _IN_USE_KEY not in scalars
  assert _UTILIZATION_KEY not in scalars


def test_local_row_carries_the_process_index(monkeypatch, tmp_path):
  monkeypatch.setattr(jax, "process_index", lambda: 3)
  metrics_file = tmp_path / "metrics.jsonl"
  _make_logger(_config(str(metrics_file))).write_metrics_locally({"scalar": {"learning/loss": 1.5}}, step=5)

  rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf8").splitlines()]
  assert rows == [{"learning/loss": 1.5, "step": 5.0, "run_name": "metric_logger_peak_hbm", "host": 3}]


@pytest.mark.parametrize(
    "process_index",
    [pytest.param(0, id="process-0-truncates"), pytest.param(2, id="other-process-keeps-existing-rows")],
)
def test_only_process_0_truncates_the_file_at_step_0(monkeypatch, tmp_path, process_index):
  monkeypatch.setattr(jax, "process_index", lambda: process_index)
  metrics_file = tmp_path / "metrics.jsonl"
  metrics_file.write_text(_STALE_ROW, encoding="utf8")
  logger = _make_logger(_config(str(metrics_file)))

  logger.write_metrics_locally({"scalar": {"learning/loss": 2.0}}, step=0)
  logger.write_metrics_locally({"scalar": {"learning/loss": 1.0}}, step=1)

  losses = [json.loads(line)["learning/loss"] for line in metrics_file.read_text(encoding="utf8").splitlines()]
  assert losses == ([2.0, 1.0] if process_index == 0 else [1.0, 2.0, 1.0])


def test_step_above_zero_never_truncates(monkeypatch, tmp_path):
  monkeypatch.setattr(jax, "process_index", lambda: 0)
  metrics_file = tmp_path / "metrics.jsonl"
  metrics_file.write_text(_STALE_ROW, encoding="utf8")

  _make_logger(_config(str(metrics_file))).write_metrics_locally({"scalar": {"learning/loss": 2.0}}, step=3)

  assert len(metrics_file.read_text(encoding="utf8").splitlines()) == 2
