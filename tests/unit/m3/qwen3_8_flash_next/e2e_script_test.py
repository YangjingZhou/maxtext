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

"""Locks the qwen3.8-flash-next Step 2 script to `override_model_config=false` and its fail-fast prechecks.

The script is executed with a `python3` test double on `PATH` that only echoes its argv, so every
assertion is about the command the script would really hand to `maxtext.trainers.pre_train.train`.
That captured command is then replayed through `pyconfig.initialize`, which is where the
`override_model_config` semantics live: with the default `false`, a CLI value that differs from a key
pinned by `configs/models/qwen3.8-flash-next.yml` is rejected, an equal value is not, and `true` lets
the CLI win.
"""

import os
import pathlib
import re
import subprocess
import tempfile
import unittest

import pytest

from maxtext.configs import pyconfig  # pylint: disable=no-name-in-module

pytestmark = pytest.mark.cpu_only

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SCRIPT_DIR = REPO_ROOT / "tests/end_to_end/tpu/qwen3.8-flash-next"
TRAIN_SCRIPT = SCRIPT_DIR / "2_test_qwen3.8_flash_next.sh"
CONVERT_SCRIPT = SCRIPT_DIR / "1_test_qwen3.8_flash_next.sh"
README = SCRIPT_DIR / "README.md"
BASE_YML = REPO_ROOT / "src/maxtext/configs/base.yml"
TRAIN_MODULE = "maxtext.trainers.pre_train.train"

# `:?` lines of the script: each must abort before the training command when unset.
REQUIRED_VARIABLES = (
    "RUN_NAME",
    "BASE_OUTPUT_DIRECTORY",
    "DATASET_PATH",
    "DATASET_TYPE",
    "PER_DEVICE_BATCH_SIZE",
    "MAX_TARGET_LENGTH",
    "STEPS",
)
# Every variable the script reads, dropped from the environment so a developer's shell cannot leak in.
SCRIPT_VARIABLES = REQUIRED_VARIABLES + (
    "GRAIN_FILE_TYPE",
    "ICI_FSDP_PARALLELISM",
    "ICI_EXPERT_PARALLELISM",
    "LOAD_PARAMETERS_PATH",
    "OVERRIDE_MODEL_CONFIG",
    "EXTRA_FLAGS",
    "NUM_VOCAB_TILING",
    "TOKENIZER_PATH",
    "MAXTEXT_CONFIGS_DIR",
    "MAXTEXT_REPO_ROOT",
)
# The documented invocation: the recommended topology and no `OVERRIDE_MODEL_CONFIG`, no `EXTRA_FLAGS`.
DEFAULT_ARGUMENTS = (
    "RUN_NAME=qwen38-pretrain",
    "BASE_OUTPUT_DIRECTORY=gs://your-bucket/qwen38",
    "DATASET_PATH=gs://your-dataset",
    "DATASET_TYPE=grain",
    "GRAIN_FILE_TYPE=tfrecord",
    "PER_DEVICE_BATCH_SIZE=2",
    "MAX_TARGET_LENGTH=2048",
    "STEPS=20",
    "ICI_FSDP_PARALLELISM=1",
    "ICI_EXPERT_PARALLELISM=-1",
)
ARGV_MARKER = "PYTHON3_ARGV"

# A test double for the interpreter, not a training shim: it records the argv and does nothing else.
PYTHON3_DOUBLE = f"""#!/bin/bash
echo "{ARGV_MARKER}"
for argument in "$@"; do printf '%s\\n' "$argument"; done
"""


def run_train_script(arguments):
  """Runs Step 2 with the `python3` double first on `PATH` and returns the completed process."""
  environment = {key: value for key, value in os.environ.items() if key not in SCRIPT_VARIABLES}
  with tempfile.TemporaryDirectory() as double_dir:
    double = pathlib.Path(double_dir) / "python3"
    double.write_text(PYTHON3_DOUBLE)
    double.chmod(0o755)
    environment["PATH"] = f"{double_dir}{os.pathsep}{environment.get('PATH', '')}"
    return subprocess.run(  # pylint: disable=subprocess-run-check
        ["bash", str(TRAIN_SCRIPT), *arguments],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def captured_argv(result):
  """The argv the script handed to `python3`, as a list of arguments."""
  lines = result.stdout.splitlines()
  return lines[lines.index(ARGV_MARKER) + 1 :]


def readme_train_commands():
  """The Step 2 commands of the README, one list of shell words per fenced block."""
  section = README.read_text().split("### 2. Run pre-training on TPU", 1)[1]
  section = section.split("\n## Arguments", 1)[0]
  commands = []
  for block in re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL):
    words = [word for line in block.strip().splitlines() for word in line.rstrip("\\").split()]
    commands.append(words)
  return commands


class TrainScriptCommandTest(unittest.TestCase):
  """The command `2_test_qwen3.8_flash_next.sh` builds, and the prechecks that run before it."""

  def test_scripts_exist_and_pass_bash_syntax(self):
    for script in (TRAIN_SCRIPT, CONVERT_SCRIPT):
      self.assertTrue(script.is_file(), f"missing script {script}")
      result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
      self.assertEqual(result.returncode, 0, f"bash -n failed for {script}:\n{result.stderr}")

  def test_default_command_does_not_pass_override_model_config(self):
    result = run_train_script(DEFAULT_ARGUMENTS)
    self.assertEqual(result.returncode, 0, result.stderr)
    argv = captured_argv(result)
    self.assertEqual(argv[:3], ["-m", TRAIN_MODULE, str(BASE_YML)])
    overrides = dict(argument.split("=", 1) for argument in argv[3:])
    self.assertNotIn("override_model_config", overrides, "the script must not pin override_model_config")
    # Equal-value duplicates of keys pinned by the model yml stay allowed and keep the check enabled.
    self.assertEqual(overrides["use_m3_model"], "true")
    self.assertEqual(overrides["qsa_attention_kernel"], "flash")
    self.assertEqual(overrides["num_vocab_tiling"], "4")
    self.assertEqual(overrides["ici_fsdp_parallelism"], "1")
    self.assertEqual(overrides["ici_expert_parallelism"], "-1")

  def test_override_model_config_is_passed_only_when_set(self):
    for value in ("true", "false"):
      with self.subTest(value=value):
        argv = captured_argv(run_train_script(DEFAULT_ARGUMENTS + (f"OVERRIDE_MODEL_CONFIG={value}",)))
        self.assertEqual(
            [argument for argument in argv if argument.startswith("override_model_config=")],
            [f"override_model_config={value}"],
        )

  def test_extra_flags_are_appended_after_the_script_arguments(self):
    extra_flags = ("z_loss_multiplier=1e-4", "enable_checkpointing=false")
    for override in ((), ("OVERRIDE_MODEL_CONFIG=true",)):
      with self.subTest(override=override):
        result = run_train_script(DEFAULT_ARGUMENTS + override + ("EXTRA_FLAGS=" + " ".join(extra_flags),))
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = captured_argv(result)
        self.assertEqual(argv[-len(extra_flags) :], list(extra_flags))
        self.assertLess(argv.index("num_vocab_tiling=4"), len(argv) - len(extra_flags))
        self.assertEqual(
            "override_model_config=true" in argv,
            bool(override),
            "EXTRA_FLAGS must not change whether the script passes its own override_model_config",
        )

  def test_command_no_longer_sets_adamw_mask(self):
    # The PLE table is an `UntrainableParam`; `optimizers.freeze_params` needs no weight-decay mask,
    # and a mask would hide a regression back to `nnx.Param` (m/v would return silently).
    argv = captured_argv(run_train_script(DEFAULT_ARGUMENTS))
    self.assertEqual([argument for argument in argv if argument.startswith("adamw_mask=")], [])

  def test_indivisible_vocab_tiling_exits_before_training(self):
    result = run_train_script(DEFAULT_ARGUMENTS + ("MAX_TARGET_LENGTH=2047",))
    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
    self.assertIn("must be divisible by num_vocab_tiling", result.stderr)
    self.assertNotIn(ARGV_MARKER, result.stdout)

  def test_missing_required_variable_exits_before_training(self):
    for variable in REQUIRED_VARIABLES:
      with self.subTest(variable=variable):
        arguments = tuple(
            argument for argument in DEFAULT_ARGUMENTS if not argument.startswith(f"{variable}=")
        )
        result = run_train_script(arguments)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"Please set {variable}", result.stderr)
        self.assertNotIn(ARGV_MARKER, result.stdout)

  def test_ici_axes_are_required_unless_given_in_extra_flags(self):
    for variable, key in (
        ("ICI_FSDP_PARALLELISM", "ici_fsdp_parallelism"),
        ("ICI_EXPERT_PARALLELISM", "ici_expert_parallelism"),
    ):
      arguments = tuple(
          argument for argument in DEFAULT_ARGUMENTS if not argument.startswith(f"{variable}=")
      )
      with self.subTest(variable=variable, source="missing"):
        result = run_train_script(arguments)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"Please set {variable}", result.stderr)
        self.assertNotIn(ARGV_MARKER, result.stdout)
      with self.subTest(variable=variable, source="EXTRA_FLAGS"):
        result = run_train_script(arguments + (f"EXTRA_FLAGS={key}=1",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(ARGV_MARKER, result.stdout)

  def test_expert_axis_not_dividing_num_experts_is_rejected(self):
    result = run_train_script(DEFAULT_ARGUMENTS + ("ICI_EXPERT_PARALLELISM=48",))
    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
    self.assertIn("does not divide num_experts=512", result.stderr)
    self.assertNotIn(ARGV_MARKER, result.stdout)

  def test_tile_geometry_is_a_hint_that_defers_to_the_trace_time_check(self):
    hint = (
        "rows per device per tile = PER_DEVICE_BATCH_SIZE x MAX_TARGET_LENGTH / NUM_VOCAB_TILING"
        " = {pdb} x {seq} / {tiles} = {rows} (when fsdp x expert covers the whole slice; validated at"
        " trace time by the training process, see utils/vocabulary_tiling.py rows_per_device_per_tile"
        " / MIN_ROWS_PER_DEVICE_PER_TILE)"
    )
    for pdb, seq, tiles, rows in (("2", "2048", "8", "512"), ("1", "2048", "16", "128"), ("1", "64", "16", "4")):
      with self.subTest(pdb=pdb, seq=seq, tiles=tiles):
        result = run_train_script(
            DEFAULT_ARGUMENTS
            + (f"PER_DEVICE_BATCH_SIZE={pdb}", f"MAX_TARGET_LENGTH={seq}", f"NUM_VOCAB_TILING={tiles}")
        )
        # 4 rows is below the soft warning threshold: the script only reports it and still starts.
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"num_vocab_tiling={tiles}", captured_argv(result))
        self.assertIn(
            hint.format(pdb=pdb, seq=seq, tiles=tiles, rows=rows),
            result.stdout.splitlines(),
        )
    # Single source of truth: the script copies neither the threshold nor a rule built on it.
    script = TRAIN_SCRIPT.read_text()
    self.assertNotRegex(script, r"MIN_ROWS_PER_DEVICE_PER_TILE\s*[=:<>]+\s*\d+")
    self.assertNotRegex(script, r"(ROWS_PER_DEVICE_PER_TILE|rows)\s*(-lt|-ge|<|>)\s*\d+")

  def test_docs_cite_files_and_symbols_not_line_numbers(self):
    # Line numbers drift with every edit; a `file:line` citation is wrong as soon as it is written.
    for document in (TRAIN_SCRIPT, CONVERT_SCRIPT, README):
      with self.subTest(document=document.name):
        self.assertNotRegex(document.read_text(), r"\.(py|yml|sh):\d+")

  def test_readme_examples_run_on_both_slice_sizes(self):
    commands = readme_train_commands()
    self.assertEqual(len(commands), 2, commands)
    for command in commands:
      result = run_train_script(tuple(command[2:]))
      self.assertEqual(result.returncode, 0, result.stderr)
      argv = captured_argv(result)
      self.assertTrue(command[1].endswith(TRAIN_SCRIPT.name), command)
      overrides = dict(argument.split("=", 1) for argument in argv[3:])
      tiles = int(overrides["num_vocab_tiling"])
      with self.subTest(num_vocab_tiling=tiles):
        rows = 2 * 2048 // tiles  # both examples: PER_DEVICE_BATCH_SIZE=2, MAX_TARGET_LENGTH=2048
        self.assertEqual(
            (
                overrides["per_device_batch_size"],
                overrides["max_target_length"],
                overrides["ici_fsdp_parallelism"],
                overrides["ici_expert_parallelism"],
            ),
            ("2", "2048", "1", "-1"),
        )
        self.assertIn(f"= 2 x 2048 / {tiles} = {rows} (", result.stdout)
        config = pyconfig.initialize([*argv[2:], "skip_jax_distributed_system=True"])
        self.assertEqual((config.num_vocab_tiling, config.per_device_batch_size), (tiles, 2.0))
        self.assertEqual(config.ici_expert_parallelism, -1)
        # The README memory table is the arithmetic of this model's real vocab size, per fp32 tile.
        buffer_gib = rows * config.vocab_size * 4 / 2**30
        self.assertIn(
            f"| {tiles} | {rows} | about {buffer_gib:.2f} GiB | about {2 * buffer_gib:.2f} GiB |",
            README.read_text(),
        )


class OverrideModelConfigSemanticsTest(unittest.TestCase):
  """`pyconfig.initialize` on the arguments the script hands to the trainer."""

  @classmethod
  def setUpClass(cls):
    result = run_train_script(DEFAULT_ARGUMENTS)
    assert result.returncode == 0, result.stderr
    # `["-m", module, base.yml, "run_name=...", ...]` -> the argv `pyconfig.initialize` takes.
    cls.script_argv = captured_argv(result)[2:]

  def initialize(self, extra=(), replaced=()):
    # `skip_jax_distributed_system` only keeps this CPU process away from `jax.distributed.initialize`.
    script_arguments = [argument for argument in self.script_argv if argument.split("=")[0] not in replaced]
    return pyconfig.initialize([*script_arguments, "skip_jax_distributed_system=True", *extra])

  def test_default_script_arguments_load_with_the_check_enabled(self):
    config = self.initialize()
    self.assertEqual(config.override_model_config, False)
    self.assertEqual(config.qsa_attention_kernel, "flash")
    self.assertEqual(config.num_vocab_tiling, 4)
    self.assertEqual(config.adamw_mask, [])

  def test_conflicting_cli_override_is_rejected(self):
    with self.assertRaisesRegex(
        ValueError,
        r"Keys \['qsa_attention_kernel'\] are overridden by both model config and CLI/kwargs with"
        " different values",
    ):
      self.initialize(("qsa_attention_kernel=dense",))

  def test_equal_cli_override_is_accepted(self):
    config = self.initialize(("qsa_attention_kernel=flash", "use_m3_model=true"))
    self.assertEqual(config.qsa_attention_kernel, "flash")
    self.assertEqual(config.override_model_config, False)

  def test_override_model_config_true_lets_the_cli_value_win(self):
    orders = (
        ("override_model_config=true", "qsa_attention_kernel=dense"),
        ("qsa_attention_kernel=dense", "override_model_config=true"),
    )
    for order in orders:
      with self.subTest(order=order):
        config = self.initialize(order)
        self.assertEqual(config.override_model_config, True)
        self.assertEqual(config.qsa_attention_kernel, "dense")

  def test_override_model_config_false_keeps_the_check(self):
    with self.assertRaisesRegex(ValueError, r"\['qsa_attention_kernel'\] are overridden"):
      self.initialize(("override_model_config=false", "qsa_attention_kernel=dense"))

  def test_vocab_tiling_divisibility_is_enforced_by_the_config(self):
    # The script's precheck mirrors this validator; neither is a substitute for the other.
    with self.assertRaisesRegex(ValueError, "divisible by the number of vocab tiles"):
      self.initialize(
          ("max_target_length=2047", "num_vocab_tiling=4"), replaced=("max_target_length", "num_vocab_tiling")
      )


if __name__ == "__main__":
  unittest.main()
