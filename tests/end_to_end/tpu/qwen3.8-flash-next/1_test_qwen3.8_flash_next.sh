#!/bin/bash

# This file is documentation for how to get started with Qwen3.8-Flash-Next.

# This file runs Step 1 on CPU.
# Convert the HuggingFace checkpoint (bf16) to a MaxText-compatible scanned checkpoint (bf16).
#
# Host RAM: the model is ~177B parameters, of which 51.2B is the PLE n-gram table
# (`padded_vocab_size` 320001536 x 160, see `Qwen3_8NGramEmbedding`). LAZY_LOAD_TENSORS
# defaults to True so tensors are read one at a time from the safetensors shards
# (`LazyHFLoader`); the eager path would hold the whole bf16 state dict (~354 GB) at once.
# ---
# Example Usage:
#
# export HF_TOKEN=hf_...
# export HF_MODEL_PATH=/path/to/qwen3.8-flash-next-hf
# export BASE_OUTPUT_PATH=gs://your-bucket/qwen3.8-flash-next
# bash tests/end_to_end/tpu/qwen3.8-flash-next/1_test_qwen3.8_flash_next.sh
# ---

set -ex
set -o pipefail

: "${HF_MODEL_PATH:?Please set HF_MODEL_PATH to a local HF checkpoint directory or HF repo id}"
: "${BASE_OUTPUT_PATH:?Please set BASE_OUTPUT_PATH to a GCS path you own}"

MODEL_NAME="${MODEL_NAME:-qwen3.8-flash-next}"
CONFIG_FILE="${MAXTEXT_CONFIGS_DIR:-${MAXTEXT_REPO_ROOT:-$PWD}/src/maxtext/configs}/base.yml"
BASE_OUTPUT_PATH="${BASE_OUTPUT_PATH%/}"
SCANNED_PREFIX="${BASE_OUTPUT_PATH}/scanned"

# Install CPU torch for HuggingFace safetensors / checkpoint conversion
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu

python3 -m maxtext.checkpoint_conversion.to_maxtext "${CONFIG_FILE}" \
  model_name="${MODEL_NAME}" \
  use_m3_model=true \
  base_num_decoder_layers=48 \
  scan_layers=true \
  base_output_directory="${SCANNED_PREFIX}" \
  hardware=cpu \
  skip_jax_distributed_system=True \
  checkpoint_storage_use_zarr3=False \
  checkpoint_storage_use_ocdbt=False \
  --hf_model_path="${HF_MODEL_PATH}" \
  --lazy_load_tensors="${LAZY_LOAD_TENSORS:-True}" \
  --eager_load_method=safetensors \
  --save_dtype=bfloat16 \
  --simulated_cpu_devices_count="${SIMULATED_CPU_DEVICES_COUNT:-16}"

SCANNED_CKPT_PATH="${SCANNED_PREFIX}/0/items"
echo "Scanned checkpoint path: ${SCANNED_CKPT_PATH}"
