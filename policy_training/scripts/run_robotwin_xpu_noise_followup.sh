#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

AB_ROOT="${AB_ROOT:-/llm/models/HOST/robotwin_noise_sampling_ab_20261111_130000}"
CONTROL_CHECKPOINT="${CONTROL_CHECKPOINT:-${AB_ROOT}/control_shift5/train/step_1004}"
LOW_SIGMA_CHECKPOINT="${LOW_SIGMA_CHECKPOINT:-${AB_ROOT}/low_sigma_shift1/train/step_1004}"
PROGRESS_CHECKPOINT="${PROGRESS_CHECKPOINT:-/llm/models/HOST/robotwin_feedback_long_20261106_143530/train/step_404}"
RUN_ROOT="${RUN_ROOT:-/llm/models/HOST/validation/noise_followup_$(date +%Y%m%d_%H%M%S)}"

for checkpoint in "$CONTROL_CHECKPOINT" "$LOW_SIGMA_CHECKPOINT" "$PROGRESS_CHECKPOINT"; do
    if [[ ! -f "${checkpoint}/complete.json" ]]; then
        echo "Incomplete checkpoint: ${checkpoint}" >&2
        exit 1
    fi
done
if [[ -e "$RUN_ROOT" ]]; then
    echo "Use a new RUN_ROOT: ${RUN_ROOT}" >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"
echo "Serial diagnostics output: ${RUN_ROOT}"

echo "[1/4] Four-setting confirmation: control step_1004"
CHECKPOINT="$CONTROL_CHECKPOINT" OUTPUT="${RUN_ROOT}/confirmation_control" \
    bash policy_training/scripts/run_robotwin_xpu_sampling_confirmation.sh \
    --task-window-mode training_dtw --seeds 0 1 2 3

echo "[2/4] Noise grid: control step_1004"
CHECKPOINT="$CONTROL_CHECKPOINT" OUTPUT="${RUN_ROOT}/noise_grid_control" \
    SAMPLES=8 NOISE_SEEDS=8 \
    bash policy_training/scripts/run_robotwin_xpu_noise_grid_8seeds.sh \
    --task-window-mode training_dtw

echo "[3/4] Noise grid: low-sigma step_1004"
CHECKPOINT="$LOW_SIGMA_CHECKPOINT" OUTPUT="${RUN_ROOT}/noise_grid_low_sigma" \
    SAMPLES=8 NOISE_SEEDS=8 \
    bash policy_training/scripts/run_robotwin_xpu_noise_grid_8seeds.sh \
    --task-window-mode training_dtw

echo "[4/4] Predicted-progress window: step_404"
CHECKPOINT="$PROGRESS_CHECKPOINT" OUTPUT="${RUN_ROOT}/predicted_window_step404" \
    bash policy_training/scripts/run_robotwin_xpu_predicted_window.sh

echo "Serial diagnostics completed: ${RUN_ROOT}"
