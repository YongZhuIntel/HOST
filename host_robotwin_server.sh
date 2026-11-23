#!/usr/bin/env bash
set -euo pipefail

HOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HOST_ROOT}"
CONDA_ENV="${HOST_POLICY_CONDA_ENV:-HOST_Policy}"
LINGBOT_VLA_ROOT="${LINGBOT_VLA_ROOT:-/llm/zhuyong/vla/lingbot-vla}"
CHECKPOINT_DIR="${HOST_CHECKPOINT_DIR:?Set HOST_CHECKPOINT_DIR to a RoboTwin fine-tuned checkpoint}"
DATASET_NAME="${HOST_DATASET_NAME:?Set HOST_DATASET_NAME to the dataset id in that checkpoint}"
VIEWS="${HOST_ROBOTWIN_VIEWS:-head_camera,wrist_camera}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found. Run this script inside test-image_zy_b8.1_conda." >&2
    exit 1
fi
if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
    echo "Checkpoint directory not found: ${CHECKPOINT_DIR}" >&2
    echo "Set HOST_CHECKPOINT_DIR to a training output containing config.yaml and checkpoints/weights/." >&2
    exit 1
fi
if [[ ! -d "${LINGBOT_VLA_ROOT}" ]]; then
    echo "LingBot repository not found: ${LINGBOT_VLA_ROOT}" >&2
    echo "Set LINGBOT_VLA_ROOT to the LingBot repository root." >&2
    exit 1
fi

export LINGBOT_VLA_ROOT
export XFORMERS_DISABLED=1
# Use the base weights already downloaded for training; never fetch at serve time.
MODEL_ROOT="${HOST_MODEL_ROOT:-/llm/models/HOST}"
export DIFFSYNTH_MODEL_BASE_PATH="${MODEL_ROOT}/diffsynth"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1
export HF_HOME="${MODEL_ROOT}/.cache/huggingface"
export TORCH_HOME="${MODEL_ROOT}/.cache/torch"
unset PYTHONHOME
export PYTHONPATH="${HOST_ROOT}/policy_training:${LINGBOT_VLA_ROOT}"

extra_args=()
if [[ -n "${HOST_TEXT_DEVICE:-}" ]]; then
    extra_args+=(--text-device "${HOST_TEXT_DEVICE}")
fi
if [[ -n "${HOST_CHECKPOINT_STEP:-}" ]]; then
    extra_args+=(--checkpoint-step "${HOST_CHECKPOINT_STEP}")
fi
if [[ "${HOST_DETERMINISTIC:-0}" == "1" ]]; then
    extra_args+=(--deterministic)
elif [[ "${HOST_DETERMINISTIC:-0}" != "0" ]]; then
    echo "HOST_DETERMINISTIC must be 0 or 1" >&2
    exit 1
fi

exec conda run --no-capture-output -n "${CONDA_ENV}" \
    python "${HOST_ROOT}/deploy/host_robotwin_policy.py" \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --dataset-name "${DATASET_NAME}" \
    --views "${VIEWS}" \
    --device "${HOST_DEVICE:-auto}" \
    --port "${HOST_ROBOTWIN_PORT:-8080}" \
    --execute-steps "${HOST_EXECUTE_STEPS:-24}" \
    "${extra_args[@]}" \
    --diffusion-steps "${HOST_DIFFUSION_STEPS:-20}"
