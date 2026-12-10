#!/bin/bash

# This file is documentation for how to get started with Qwen3.8-Flash-Next.

# This file runs Step 2 on TPU.
# Run maxtext.trainers.pre_train.train with the qwen3.8-flash-next model config.
# ---
# Example Usage (tpu7x-128, 1 cube; the 0.5 cube differs only in the resolved expert axis size):
#
# bash tests/end_to_end/tpu/qwen3.8-flash-next/2_test_qwen3.8_flash_next.sh \
#   RUN_NAME=qwen38-pretrain \
#   BASE_OUTPUT_DIRECTORY=gs://your-bucket/qwen38 \
#   DATASET_PATH=gs://your-dataset \
#   DATASET_TYPE=grain \
#   GRAIN_FILE_TYPE=tfrecord \
#   PER_DEVICE_BATCH_SIZE=2 \
#   MAX_TARGET_LENGTH=2048 \
#   STEPS=20 \
#   ICI_FSDP_PARALLELISM=1 \
#   ICI_EXPERT_PARALLELISM=-1 \
#   TOKENIZER_PATH=Qwen/Qwen3.8-Flash-Next \
#   NUM_VOCAB_TILING=4 \
#   LOAD_PARAMETERS_PATH=gs://your-bucket/qwen3.8-flash-next/scanned/0/items
# ---

set -ex
set -o pipefail

# KEY=VALUE arguments override values from the environment.
for ARGUMENT in "$@"; do
    IFS='=' read -r KEY VALUE <<< "$ARGUMENT"
    export "$KEY"="$VALUE"
done

: "${RUN_NAME:?Please set RUN_NAME}"
: "${BASE_OUTPUT_DIRECTORY:?Please set BASE_OUTPUT_DIRECTORY to a GCS path you own}"
: "${DATASET_PATH:?Please set DATASET_PATH to your training dataset}"
# The :? messages must stay free of apostrophes: bash 3.2 mis-parses them and the check stops aborting.
: "${DATASET_TYPE:?Please set DATASET_TYPE; the base.yml dataset_type default is synthetic, which ignores dataset_path}"
: "${PER_DEVICE_BATCH_SIZE:?Please set PER_DEVICE_BATCH_SIZE; the base.yml per_device_batch_size default is 12.0}"
: "${MAX_TARGET_LENGTH:?Please set MAX_TARGET_LENGTH; base.yml defaults max_target_length to 2048}"
: "${STEPS:?Please set STEPS}"

# The ICI product must equal devices per slice, with at most one -1 axis (utils/max_utils.py,
# fill_unspecified_mesh_axes). ICI axes depend on the slice; supply them as KEY=VALUE, env vars, or
# EXTRA_FLAGS.
if [[ -z "${ICI_FSDP_PARALLELISM:-}" && "${EXTRA_FLAGS:-}" != *ici_fsdp_parallelism=* ]]; then
  echo "Please set ICI_FSDP_PARALLELISM or pass ici_fsdp_parallelism=... in EXTRA_FLAGS" >&2
  exit 1
fi
if [[ -z "${ICI_EXPERT_PARALLELISM:-}" && "${EXTRA_FLAGS:-}" != *ici_expert_parallelism=* ]]; then
  echo "Please set ICI_EXPERT_PARALLELISM or pass ici_expert_parallelism=... in EXTRA_FLAGS" >&2
  exit 1
fi

# configs/models/qwen3.8-flash-next.yml pins num_experts=512. The `experts` weight axis is sharded
# over `expert` only (m3/core/sharding.py, DefaultSharding.map_axis), and a size that does not divide
# 512 leaves experts replicated on some devices, so fail here rather than after the mesh is built. An
# explicit value of -1 is resolved by fill_unspecified_mesh_axes and cannot be checked in advance.
if [[ "${ICI_EXPERT_PARALLELISM:-}" =~ ^[0-9]+$ ]] && (( 512 % ICI_EXPERT_PARALLELISM != 0 )); then
  echo "ici_expert_parallelism=${ICI_EXPERT_PARALLELISM} does not divide num_experts=512" >&2
  exit 1
fi

# Recommended: ICI_FSDP_PARALLELISM=1 ICI_EXPERT_PARALLELISM=-1 (expert axis fills the slice), which is
# what the comparable MoE e2e scripts use (qwen3-next-80b, glm5, gpt_oss). The slice sizes that work:
#   tpu7x-64  (0.5 cube,  64 JAX devices): expert=64  fsdp=1  | expert=32  fsdp=2  | expert=16 fsdp=4
#   tpu7x-128 (1 cube,    128 JAX devices): expert=128 fsdp=1  | expert=64  fsdp=2  | expert=32 fsdp=4
# tpu7x exposes 2 TensorCores per chip, so 4x4x4 is 64 chips but 128 JAX devices.
# `tensor`/`tensor_sequence` stay at base.yml's 1; this script does not expose them.

# utils/globals.py (HF_IDS) maps the model name to Qwen/Qwen3.8-Flash-Next; configs/pyconfig.py
# (_prepare_for_pydantic) derives tokenizer_path and tokenizer_type from the same table.
TOKENIZER_PATH="${TOKENIZER_PATH:-Qwen/Qwen3.8-Flash-Next}"
# configs/models/qwen3.8-flash-next.yml leaves num_vocab_tiling to the CLI. m3/train/pre_train_bridge.py
# (m3_loss_and_aux) takes the tiled path when it is > 1, tiling both the main and the MTP
# cross-entropy; eval acceptance with mtp_eval_target_module > 0 still needs dense logits.
NUM_VOCAB_TILING="${NUM_VOCAB_TILING:-4}"

# configs/types.py (MaxTextConfig.set_derived_and_validate_values) requires
# (per_device_batch_size * max_target_length) % num_vocab_tiling == 0. EXTRA_FLAGS overrides appended
# below must satisfy the same constraint.
if [[ "${PER_DEVICE_BATCH_SIZE}" =~ ^[0-9]+$ && "${MAX_TARGET_LENGTH}" =~ ^[0-9]+$ && "${NUM_VOCAB_TILING}" =~ ^[0-9]+$ ]] \
   && (( (PER_DEVICE_BATCH_SIZE * MAX_TARGET_LENGTH) % NUM_VOCAB_TILING != 0 )); then
  echo "per_device_batch_size * max_target_length must be divisible by num_vocab_tiling" >&2
  exit 1
fi

# Geometry hint only, not a check: this equals the rows each device holds per vocab tile when
# `fsdp x expert` covers the whole slice (the recommended topology above), whatever the slice size.
# The training process is the authority: while tracing it validates the tile geometry and warns below
# MIN_ROWS_PER_DEVICE_PER_TILE (utils/vocabulary_tiling.py, rows_per_device_per_tile).
if [[ "${PER_DEVICE_BATCH_SIZE}" =~ ^[0-9]+$ && "${MAX_TARGET_LENGTH}" =~ ^[0-9]+$ \
   && "${NUM_VOCAB_TILING}" =~ ^[0-9]+$ ]]; then
  ROWS_PER_DEVICE_PER_TILE=$(( PER_DEVICE_BATCH_SIZE * MAX_TARGET_LENGTH / NUM_VOCAB_TILING ))
  echo "rows per device per tile = PER_DEVICE_BATCH_SIZE x MAX_TARGET_LENGTH / NUM_VOCAB_TILING" \
    "= ${PER_DEVICE_BATCH_SIZE} x ${MAX_TARGET_LENGTH} / ${NUM_VOCAB_TILING} = ${ROWS_PER_DEVICE_PER_TILE}" \
    "(when fsdp x expert covers the whole slice; validated at trace time by the training process, see" \
    "utils/vocabulary_tiling.py rows_per_device_per_tile / MIN_ROWS_PER_DEVICE_PER_TILE)"
fi

CONFIG_FILE="${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT:-$PWD}/src/maxtext/configs}/base.yml"

# m3/train/pre_train_bridge.py (_m3_loss_module / is_m3_pretrain) capability probe: use_m3_model
# plus MODEL_REGISTRY.get(model_name).
# configs/base.yml defaults override_model_config to false (debugging/testing only). With that default,
# configs/pyconfig.py (_initialize_pydantic) runs validate_no_keys_overridden_twice, which rejects CLI
# overrides that disagree with configs/models/qwen3.8-flash-next.yml; equal-value duplicates such as
# use_m3_model=true and qsa_attention_kernel=flash below are harmless.
TRAIN_ARGS=(
  "run_name=${RUN_NAME}"
  "base_output_directory=${BASE_OUTPUT_DIRECTORY}"
  "dataset_path=${DATASET_PATH}"
  "dataset_type=${DATASET_TYPE}"
  "steps=${STEPS}"
  "model_name=qwen3.8-flash-next"
  "use_m3_model=true"
  "num_vocab_tiling=${NUM_VOCAB_TILING}"
  "qsa_attention_kernel=flash"
  "use_indexer=false"
  "tokenizer_type=huggingface"
  "tokenizer_path=${TOKENIZER_PATH}"
  "per_device_batch_size=${PER_DEVICE_BATCH_SIZE}"
  "max_target_length=${MAX_TARGET_LENGTH}"
)
# No adamw_mask: the PLE n-gram table is an UntrainableParam, so optimizers.freeze_params already
# gives it no AdamW m/v, no weight decay and no update.

# configs/types.py (MaxTextConfig.set_derived_and_validate_values): dataset_type=grain needs one of
# four data sources.
if [[ -n "${GRAIN_FILE_TYPE:-}" ]]; then
  TRAIN_ARGS+=("grain_file_type=${GRAIN_FILE_TYPE}")
fi
if [[ -n "${ICI_FSDP_PARALLELISM:-}" ]]; then
  TRAIN_ARGS+=("ici_fsdp_parallelism=${ICI_FSDP_PARALLELISM}")
fi
if [[ -n "${ICI_EXPERT_PARALLELISM:-}" ]]; then
  TRAIN_ARGS+=("ici_expert_parallelism=${ICI_EXPERT_PARALLELISM}")
fi
if [[ -n "${LOAD_PARAMETERS_PATH:-}" ]]; then
  TRAIN_ARGS+=("load_parameters_path=${LOAD_PARAMETERS_PATH}")
fi
# Optional debugging/testing switch; configs/base.yml leaves it false. Set it only when an override
# must take a different value from a key pinned by configs/models/qwen3.8-flash-next.yml.
if [[ -n "${OVERRIDE_MODEL_CONFIG:-}" ]]; then
  TRAIN_ARGS+=("override_model_config=${OVERRIDE_MODEL_CONFIG}")
fi

# shellcheck disable=SC2086
python3 -m maxtext.trainers.pre_train.train "${CONFIG_FILE}" "${TRAIN_ARGS[@]}" ${EXTRA_FLAGS:-}
