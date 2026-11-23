#!/usr/bin/env bash
# Run exactly 10 lift_pot closed-loop episodes against a running HOST server.
set -euo pipefail

ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-/llm/zhuyong/RoboTwin}"
LINGBOT_VLA_ROOT="${LINGBOT_VLA_ROOT:-/llm/zhuyong/vla/lingbot-vla}"
CONDA_ENV="${ROBOTWIN_CONDA_ENV:-robotwin_test}"
SERVER_HOST="${HOST_SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${HOST_ROBOTWIN_PORT:-8080}"
DEMO_ARCHIVE="${ROBOTWIN_DEMO_ARCHIVE:-/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip}"
INSTRUCTION_MODE="${ROBOTWIN_INSTRUCTION_MODE:-training}"
if [[ "${INSTRUCTION_MODE}" != "training" && "${INSTRUCTION_MODE}" != "unseen" ]]; then
    echo "ROBOTWIN_INSTRUCTION_MODE must be training or unseen" >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found; source /root/miniforge3/etc/profile.d/conda.sh first." >&2
    exit 1
fi
if [[ ! -f "${ROBOTWIN_ROOT}/script/eval_policy.py" \
        || ! -f "${ROBOTWIN_ROOT}/policy/Your_Policy/deploy_policy.yml" ]]; then
    echo "RoboTwin evaluation files not found under ${ROBOTWIN_ROOT}" >&2
    exit 1
fi
if [[ ! -d "${LINGBOT_VLA_ROOT}" ]]; then
    echo "LingBot WebSocket package not found under ${LINGBOT_VLA_ROOT}" >&2
    exit 1
fi
if [[ ! -f "${DEMO_ARCHIVE}" ]]; then
    echo "lift_pot demonstration archive not found: ${DEMO_ARCHIVE}" >&2
    exit 1
fi

cd "${ROBOTWIN_ROOT}"
unset PYTHONHOME
export PYTHONPATH="${ROBOTWIN_ROOT}:${LINGBOT_VLA_ROOT}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/intel_icd.json}"
export MESA_VK_DEVICE_SELECT="${MESA_VK_DEVICE_SELECT:-8086:e210}"
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE="${MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE:-1}"
export VK_ADD_LAYER_PATH="${VK_ADD_LAYER_PATH:-/llm/zhuyong/RoboTwin/vk_layer_no_device_clock}"
export VK_INSTANCE_LAYERS="${VK_INSTANCE_LAYERS:-VK_LAYER_robotwin_no_device_clock}"
export ROBOTWIN_CAMERA_SHADER="${ROBOTWIN_CAMERA_SHADER:-default}"
export ROBOTWIN_CAMERA_NEAR="${ROBOTWIN_CAMERA_NEAR:-0.02}"
export ROBOTWIN_LIFT_POT_MODEL_ID="${ROBOTWIN_LIFT_POT_MODEL_ID:-0}"
export ROBOTWIN_EXPERT_CHECK=0

DEMO_TMP_DIR="$(mktemp -d /tmp/robotwin-lift-pot-smoke-demo.XXXXXX)"
DEMO_HDF5="${DEMO_TMP_DIR}/episode3.hdf5"
TRAINING_INSTRUCTION="${DEMO_TMP_DIR}/instruction.txt"
cleanup_demo() {
    rm -f -- "${DEMO_HDF5}" "${TRAINING_INSTRUCTION}"
    rmdir -- "${DEMO_TMP_DIR}"
}
trap cleanup_demo EXIT
python - "${DEMO_ARCHIVE}" "${DEMO_HDF5}" "${TRAINING_INSTRUCTION}" <<'PY'
import json
import shutil
import sys
import zipfile
from pathlib import Path

archive_path, destination, instruction_path = map(Path, sys.argv[1:])
member = "aloha-agilex_clean_50/data/episode3.hdf5"
with zipfile.ZipFile(archive_path) as archive:
    if member not in archive.namelist():
        raise FileNotFoundError(f"Expected lift_pot demo member not found: {member}")
    with archive.open(member) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target)
    descriptions = json.loads(archive.read("aloha-agilex_clean_50/instructions/episode0.json"))
    instruction = descriptions["seen"][0].strip()
    if not instruction:
        raise ValueError("The training instruction is empty")
    instruction_path.write_text(instruction, encoding="utf-8")
print(f"Using lift_pot demonstration: {destination}")
PY

if [[ "${INSTRUCTION_MODE}" == "training" ]]; then
    export ROBOTWIN_FIXED_INSTRUCTION
    ROBOTWIN_FIXED_INSTRUCTION="$(<"${TRAINING_INSTRUCTION}")"
    echo "Using training episode0 instruction: ${ROBOTWIN_FIXED_INSTRUCTION}"
else
    unset ROBOTWIN_FIXED_INSTRUCTION
    echo "Using randomly sampled unseen instructions"
fi

conda run --no-capture-output -n "${CONDA_ENV}" \
    python "${ROBOTWIN_ROOT}/script/eval_policy.py" \
    --config "${ROBOTWIN_ROOT}/policy/Your_Policy/deploy_policy.yml" \
    --overrides \
    policy_name policy.host_wrapper \
    task_name lift_pot \
    task_config demo_clean \
    ckpt_setting default \
    seed 0 \
    host "${SERVER_HOST}" \
    port "${SERVER_PORT}" \
    demo_hdf5 "${DEMO_HDF5}" \
    eval_video_log True \
    test_num 10
