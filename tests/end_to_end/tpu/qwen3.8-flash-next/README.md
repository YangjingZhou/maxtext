# Qwen3.8-Flash-Next Pre-training

Requirements:
- MaxText dependencies installed (Step 1 installs CPU torch).
- `HF_TOKEN` for gated Hugging Face weights/tokenizer, or a local Hugging Face checkpoint.
- A GCS bucket you can write to for checkpoints and training output, and a dataset path compatible with the chosen `DATASET_TYPE`.
- Step 1 host RAM: the model is ~177B parameters, of which 51.2B is the PLE n-gram table. With `LAZY_LOAD_TENSORS=True` (the default) tensors are read one at a time; the eager path needs the whole bf16 state dict (~354 GB) resident at once.
- A TPU slice for Step 2. Set `ICI_FSDP_PARALLELISM` and `ICI_EXPERT_PARALLELISM` for its JAX devices count: their product must equal devices per slice, and at most one axis can be `-1` for auto-inference (`fill_unspecified_mesh_axes` in `utils/max_utils.py`). `num_experts=512` also requires `ICI_EXPERT_PARALLELISM` to divide 512, because the `experts` weight axis is sharded over `expert` alone (`DefaultSharding.map_axis` in `m3/core/sharding.py`).

  Recommended for both slice sizes: `ICI_FSDP_PARALLELISM=1 ICI_EXPERT_PARALLELISM=-1`, which fills the slice with the expert axis, as the comparable MoE e2e scripts do (qwen3-next-80b, glm5, gpt_oss). Valid explicit pairs:

  | Slice | Topology | Chips | JAX devices | `fsdp` x `expert` |
  | --- | --- | --- | --- | --- |
  | tpu7x-64 (0.5 cube) | 2x4x4 | 32 | 64 | 1 x 64, 2 x 32, 4 x 16 |
  | tpu7x-128 (1 cube) | 4x4x4 | 64 | 128 | 1 x 128, 2 x 64, 4 x 32 |

  tpu7x exposes two TensorCores per chip as separate JAX devices (`UserFacingNameToSystemCharacteristics` in `utils/accelerator_to_spec_map.py`), so a 4x4x4 slice is 64 chips but 128 JAX devices.

  This script does not expose `ici_tensor_parallelism` / `ici_tensor_sequence_parallelism`; pass them through `EXTRA_FLAGS` if a slice needs them.

## Quick Start

### 1. Convert the Hugging Face checkpoint on CPU
```bash
export HF_TOKEN="hf_your_token_here"
export HF_MODEL_PATH=/path/to/qwen3.8-flash-next-hf
export BASE_OUTPUT_PATH=gs://your-bucket/qwen3.8-flash-next
bash tests/end_to_end/tpu/qwen3.8-flash-next/1_test_qwen3.8_flash_next.sh
```

### 2. Run pre-training on TPU

0.5 cube (tpu7x-64, 64 JAX devices):
```bash
bash tests/end_to_end/tpu/qwen3.8-flash-next/2_test_qwen3.8_flash_next.sh \
  RUN_NAME=qwen38-pretrain \
  BASE_OUTPUT_DIRECTORY=gs://your-bucket/qwen38 \
  DATASET_PATH=gs://your-dataset \
  DATASET_TYPE=grain \
  GRAIN_FILE_TYPE=tfrecord \
  PER_DEVICE_BATCH_SIZE=2 \
  MAX_TARGET_LENGTH=2048 \
  STEPS=20 \
  ICI_FSDP_PARALLELISM=1 \
  ICI_EXPERT_PARALLELISM=-1 \
  TOKENIZER_PATH=Qwen/Qwen3.8-Flash-Next \
  NUM_VOCAB_TILING=8 \
  LOAD_PARAMETERS_PATH=gs://your-bucket/qwen3.8-flash-next/scanned/0/items
```

1 cube (tpu7x-128, 128 JAX devices):
```bash
bash tests/end_to_end/tpu/qwen3.8-flash-next/2_test_qwen3.8_flash_next.sh \
  RUN_NAME=qwen38-pretrain \
  BASE_OUTPUT_DIRECTORY=gs://your-bucket/qwen38 \
  DATASET_PATH=gs://your-dataset \
  DATASET_TYPE=grain \
  GRAIN_FILE_TYPE=tfrecord \
  PER_DEVICE_BATCH_SIZE=2 \
  MAX_TARGET_LENGTH=2048 \
  STEPS=20 \
  ICI_FSDP_PARALLELISM=1 \
  ICI_EXPERT_PARALLELISM=-1 \
  TOKENIZER_PATH=Qwen/Qwen3.8-Flash-Next \
  NUM_VOCAB_TILING=4 \
  LOAD_PARAMETERS_PATH=gs://your-bucket/qwen3.8-flash-next/scanned/0/items
```

Both examples use the recommended topology; `-1` resolves `ici_expert_parallelism` to 64 on the 0.5 cube and to 128 on the 1 cube. The two sets differ only in `NUM_VOCAB_TILING` (the script default is `4`), to show both ends of the table under [Vocabulary tiling, z-loss and tile geometry](#vocabulary-tiling-z-loss-and-tile-geometry): either value is valid on either slice, because the rows each device holds per tile and the per-tile buffer do not depend on the slice size. `PER_DEVICE_BATCH_SIZE * MAX_TARGET_LENGTH` must be divisible by `NUM_VOCAB_TILING` (`MaxTextConfig.set_derived_and_validate_values` in `configs/types.py`, mirrored by a precheck in the script); both examples satisfy this.

## Arguments

Step 1 requires `HF_MODEL_PATH` (local HF checkpoint directory or HF repo id, passed to `--hf_model_path`) and `BASE_OUTPUT_PATH` (GCS root for converted checkpoints). Optional: `MODEL_NAME` (default `qwen3.8-flash-next`), `LAZY_LOAD_TENSORS` (default `True`; set `False` only with host RAM for the full ~354 GB state dict), `SIMULATED_CPU_DEVICES_COUNT` (default `16`). Set `MAXTEXT_CONFIGS_DIR` or `MAXTEXT_REPO_ROOT` to override the `base.yml` location, otherwise `$PWD/src/maxtext/configs/base.yml` is used (`_resolve_or_infer_config` in `configs/pyconfig.py` maps the `to_maxtext` and pre-train entry points to `base.yml`).

Step 2 requires `RUN_NAME`, `BASE_OUTPUT_DIRECTORY`, `DATASET_PATH`, `DATASET_TYPE`, `PER_DEVICE_BATCH_SIZE`, `MAX_TARGET_LENGTH`, `STEPS`, `ICI_FSDP_PARALLELISM`, `ICI_EXPERT_PARALLELISM`, passed as KEY=VALUE arguments or exported as environment variables; KEY=VALUE takes precedence. The two ICI axes may also be passed in `EXTRA_FLAGS` as `ici_fsdp_parallelism=... ici_expert_parallelism=...`.

`DATASET_TYPE`, `PER_DEVICE_BATCH_SIZE`, `MAX_TARGET_LENGTH` have no script default: `configs/models/qwen3.8-flash-next.yml` pins no tokenizer, dataset, batch or sequence keys, and `m3_loss_and_aux` in `m3/train/pre_train_bridge.py` consumes `inputs`, `targets` and `targets_segmentation` (plus `inputs_position` / `inputs_segmentation` when the batch carries them). The `base.yml` defaults for `dataset_type`, `per_device_batch_size` and `max_target_length` are `synthetic` (which ignores `dataset_path`), `12.0` and `2048`. `MaxTextConfig.set_derived_and_validate_values` in `configs/types.py` lists the data-source choices for each `dataset_type`; for `grain` with `grain_file_type=tfrecord`, `dataset_name` and `train_split` come from the `base.yml` defaults. Optional `GRAIN_FILE_TYPE` (default `arrayrecord` in `base.yml`); `dataset_type`-dependent keys such as `grain_train_files` or `hf_path` go through `EXTRA_FLAGS`.

`OVERRIDE_MODEL_CONFIG` is optional and off by default: the script passes `override_model_config` only when the variable is set, so the `base.yml` default `false` applies (debugging/testing only). With it off, `_initialize_pydantic` in `configs/pyconfig.py` runs `validate_no_keys_overridden_twice`, which rejects an `EXTRA_FLAGS` value that differs from a key pinned in `configs/models/qwen3.8-flash-next.yml`; equal-value duplicates such as `use_m3_model=true` and `qsa_attention_kernel=flash` are fine. Turn it on (`OVERRIDE_MODEL_CONFIG=true` or `EXTRA_FLAGS='override_model_config=true'`) only when you deliberately need a CLI value to replace a key the model yml pins; the duplicate-key check is then bypassed for every key.

`tokenizer_type=huggingface` is explicit because the `base.yml` default for `tokenizer_type` is `sentencepiece`; `tokenizer_path=${TOKENIZER_PATH}` defaults to `Qwen/Qwen3.8-Flash-Next` from `HF_IDS` (`utils/globals.py`), the same derivation `_prepare_for_pydantic` in `configs/pyconfig.py` applies. Optional `NUM_VOCAB_TILING` defaults to `4`; the model yml deliberately leaves the key to the command line, and `m3_loss_and_aux` takes the tiled path when it is greater than 1.

Optional `LOAD_PARAMETERS_PATH` maps to `load_parameters_path` (empty by default in `base.yml`) to load the Step 1 checkpoint; omit it to train from scratch. `enable_checkpointing` (`true`), `weight_dtype` (`float32`), `packing` (`true`) and `remat_policy` (`full`) follow the `base.yml` defaults; override any of them with `EXTRA_FLAGS`, for example `EXTRA_FLAGS='enable_checkpointing=false weight_dtype=bfloat16'`. `EXTRA_FLAGS` is appended to the train command, after every argument the script builds.

The converted checkpoint is `${BASE_OUTPUT_PATH}/scanned/0/items` (printed by Step 1). Use it as `LOAD_PARAMETERS_PATH` or in `EXTRA_FLAGS='load_parameters_path=gs://your-bucket/qwen3.8-flash-next/scanned/0/items'`.

## Key maxtext parameters

- `model_name=qwen3.8-flash-next` with `use_m3_model=true`: `is_m3_pretrain` in `m3/train/pre_train_bridge.py` looks up `MODEL_REGISTRY.get(config.model_name)` and requires `compute_total_loss`, `cross_entropy_loss`, `router_load_balancing_loss` in the constructor's module.
- `override_model_config`: left at the `base.yml` default `false` (debugging/testing only); `validate_no_keys_overridden_twice` in `configs/pyconfig.py` validates CLI keys against the model yml instead of silently replacing pinned keys.
- `num_vocab_tiling`: tiled cross-entropy through `tiled_cross_entropy` in `m3/train/pre_train_tiled_ce.py` and `vocab_tiling_nnx_loss` in `utils/vocabulary_tiling.py`; see the section below.
- PLE n-gram table (`ngram_embedding` in `m3/models/qwen3_8_flash_next/modeling_qwen3_8_flash_next.py`): the table is an `UntrainableParam`, so `freeze_params` in `optimizers/optimizers.py` gives it no AdamW m/v, no weight decay and no update; the lookup (`_frozen_embed_lookup`) additionally stops the gradient. No `adamw_mask` entry is needed and the script no longer sets one. Before the fix the AdamW m/v of the 51.2B-parameter table took about 5.96 GiB per device on 64 devices and 2.98 GiB per device on 128 devices (fp32, assuming the table is sharded over all devices). Covered by `tests/unit/m3/qwen3_8_flash_next/ple_frozen_optimizer_test.py`.
- `qsa_attention_kernel=flash`: pinned by `configs/models/qwen3.8-flash-next.yml` and by the `Qwen3_8FlashNextConfig` preset in `m3/models/qwen3_8_flash_next/qwen3_8_config.py`; `use_indexer=false` matches the `base.yml` default.
- `ici_fsdp_parallelism` / `ici_expert_parallelism`: caller-supplied; `fill_unspecified_mesh_axes` in `utils/max_utils.py` requires the product to equal devices per slice and allows at most one `-1` axis.

Step 1 also sets `base_num_decoder_layers=48`, `scan_layers=true`, `hardware=cpu`, `skip_jax_distributed_system=True`, and uses the `to_maxtext` arguments `--eager_load_method=safetensors`, `--save_dtype=bfloat16`, `--lazy_load_tensors`, `--simulated_cpu_devices_count`.

## Vocabulary tiling, z-loss and tile geometry

With `NUM_VOCAB_TILING > 1` the trainer evaluates both the main cross-entropy and the MTP cross-entropy through the one tiled path (`vocab_tiling_nnx_loss` in `utils/vocabulary_tiling.py`: a `custom_vjp` over a `lax.scan`), so neither materializes a dense `[batch, seq, vocab]` logits tensor. The forward returns hidden states for both heads (`return_mtp_hidden_states` in `Qwen3_8FlashNextModel.__call__`) instead of MTP logits. `NUM_VOCAB_TILING=1` keeps the dense path.

The script prints the tile geometry as a hint:

```
rows per device per tile = PER_DEVICE_BATCH_SIZE x MAX_TARGET_LENGTH / NUM_VOCAB_TILING
```

This is the number of rows each device holds per tile when `fsdp x expert` covers the whole slice (the recommended topology, and every explicit pair in the table above), whatever the slice size: the 0.5 cube and the 1 cube give the same numbers. With `PER_DEVICE_BATCH_SIZE=2` and `MAX_TARGET_LENGTH=2048`:

| `NUM_VOCAB_TILING` | Rows per device per tile | Logits buffer per tile per device (fp32, vocab 248,320) | With its backward cotangent |
| --- | --- | --- | --- |
| 4 | 1024 | about 0.95 GiB | about 1.89 GiB |
| 8 | 512 | about 0.47 GiB | about 0.95 GiB |
| 16 | 256 | about 0.24 GiB | about 0.47 GiB |

`PER_DEVICE_BATCH_SIZE=1` halves the rows (512 / 256 / 128). Before the MTP cross-entropy was tiled, its dense logits took 3.79 GiB per device plus 3.79 GiB of cotangent on the same example. The main and the MTP cross-entropy run as two successive scans, so the peak holds one tile at a time. To shrink the buffer further, double `NUM_VOCAB_TILING`; each tile then re-reads the output-head weight for fewer rows.

Where the geometry is checked (the script only reports it and does not enforce anything beyond the divisibility precheck):

- Config time: `MaxTextConfig.set_derived_and_validate_values` in `configs/types.py` requires `(per_device_batch_size * max_target_length) % num_vocab_tiling == 0`.
- Trace time, in the training process (`_check_tile_geometry` and `rows_per_device_per_tile` in `utils/vocabulary_tiling.py`): the model must hold the device mesh, and every device must get at least one whole row per tile; otherwise the loss raises a `ValueError` that names the mesh axes and the row count. Below `MIN_ROWS_PER_DEVICE_PER_TILE = 64` rows the training process logs one host-side warning per geometry, because each tile re-reads the whole output-head weight for very few rows. The three recommended values above do not warn.

z-loss (`z_loss_multiplier`, default `0.0` in `base.yml`, set through `EXTRA_FLAGS`) is independent of tiling: the dense and the tiled path both support it, and `num_vocab_tiling` and `z_loss_multiplier` can be combined freely. The loss path hands the z-loss to the bridge through one field, `M3LossOutput.z_loss_sum` in `m3/train/pre_train_tiled_ce.py`, and the coefficient is a required argument of both `vocab_tiling_nnx_loss` and `tiled_cross_entropy`, so no caller gets a z-loss of 0 by omission. If `z_loss_multiplier > 0` and the active path produces no z-loss, `m3_loss_and_aux` raises a `ValueError` instead of silently dropping it. The reported value is `aux["z_loss"]` (`learning/z_loss` in the metrics).

## Known issues and limits

- Not validated on TPU hardware. The evidence behind this recipe is CPU unit tests on a mini configuration with four fake devices plus the static checks in `tests/unit/m3/qwen3_8_flash_next/e2e_script_test.py`; no run on a 0.5 or 1 cube has been made, and the memory figures above are arithmetic estimates.
- With `NUM_VOCAB_TILING=4` each tile still allocates about 0.95 GiB of fp32 logits per device (about 1.89 GiB with its backward cotangent). Use 8 or 16 for a smaller buffer.
- Evaluation with `mtp_eval_target_module > 0` (the MTP acceptance-rate path; the `base.yml` default is `0`) still falls back to the dense path and materializes dense full-vocabulary logits, because acceptance needs argmax over all logits.
- The tile-geometry check runs only when the training step is traced. After an elastic resize the result of the re-trace is authoritative; the only check before that is the config-time divisibility rule.
- The 64-row warning threshold is a soft warning derived from public peak compute and bandwidth figures, not from measurements; it does not affect correctness.
