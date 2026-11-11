#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/robotwin_memory_test_20261109_164405/train/step_804}"
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_overfit4_rms}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"
CASES="${CASES:-${ROOT}/policy_training/configs/robotwin_xpu_memory_test_cases.json}"
RUN_ROOT="${RUN_ROOT:-/llm/models/HOST/robotwin_noise_sampling_ab_$(date +%Y%m%d_%H%M%S)}"
CONTROL_RUN_DIR="${RUN_ROOT}/control_shift5"
LOW_SIGMA_RUN_DIR="${RUN_ROOT}/low_sigma_shift1"
MEMORY_TEST="${ROOT}/policy_training/scripts/run_robotwin_xpu_memory_test.sh"

if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ ! -f "$CASES" ]]; then
    echo "Fixed sample list not found: ${CASES}" >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
    echo "Dataset directory not found: ${DATA_DIR}" >&2
    exit 1
fi
if [[ ! -d "$MODEL_ROOT" ]]; then
    echo "Model root not found: ${MODEL_ROOT}" >&2
    exit 1
fi
if [[ -e "$RUN_ROOT" ]]; then
    echo "Use a new RUN_ROOT: ${RUN_ROOT}" >&2
    exit 1
fi
if [[ ! -f "$MEMORY_TEST" ]]; then
    echo "Memory-test runner not found: ${MEMORY_TEST}" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"
echo "Starting serial noise-sampling A/B run"
echo "  checkpoint: ${RESUME_FROM}"
echo "  control:    ${CONTROL_RUN_DIR} (sampling shift 5)"
echo "  experiment: ${LOW_SIGMA_RUN_DIR} (sampling shift 1)"
echo "Each group trains 200 updates and evaluates the fixed cases at steps 0/50/100/200."

RESUME_FROM="$RESUME_FROM" \
DATA_DIR="$DATA_DIR" \
MODEL_ROOT="$MODEL_ROOT" \
CASES="$CASES" \
RUN_DIR="$CONTROL_RUN_DIR" \
ACTION_NOISE_SAMPLING_SHIFT=5 \
    bash "$MEMORY_TEST"

RESUME_FROM="$RESUME_FROM" \
DATA_DIR="$DATA_DIR" \
MODEL_ROOT="$MODEL_ROOT" \
CASES="$CASES" \
RUN_DIR="$LOW_SIGMA_RUN_DIR" \
ACTION_NOISE_SAMPLING_SHIFT=1 \
    bash "$MEMORY_TEST"

echo "Serial noise-sampling A/B run completed: ${RUN_ROOT}"
