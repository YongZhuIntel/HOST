#!/usr/bin/env bash
# Read-only model diagnostics, executed serially; no optimizer or training changes.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != HOST_Policy ]]; then
    echo "Activate HOST_Policy inside test-image_zy_b8.1_conda first." >&2
    exit 1
fi
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_prepared_rms_20261113_v2}"
SCHEME_B_DIR="${SCHEME_B_DIR:-/llm/models/HOST/robotwin_scheme_b_20261113_v2}"
BASELINE="${BASELINE:-/llm/models/HOST/robotwin_random_anchor_a_20261112_113822/train_from_2154/step_2404}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to a new diagnostic output directory}"
DEVICE="${DEVICE:-xpu:0}"
TEXT_DEVICE="${TEXT_DEVICE:-xpu:1}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"
PROGRESS_SAMPLES_PER_EPISODE="${PROGRESS_SAMPLES_PER_EPISODE:-2}"
if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing existing output: $RUN_DIR" >&2
    exit 1
fi
if ! [[ "$PROGRESS_SAMPLES_PER_EPISODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "PROGRESS_SAMPLES_PER_EPISODE must be positive." >&2
    exit 1
fi
CHECKPOINTS=("$BASELINE")
for step in 4154 4404 2904; do
    CHECKPOINTS+=("$SCHEME_B_DIR/train_step_${step}/step_${step}")
done
for checkpoint in "${CHECKPOINTS[@]}"; do
    if [[ ! -f "$checkpoint/complete.json" || ! -f "$checkpoint/config.yaml" ]]; then
        echo "Missing complete checkpoint: $checkpoint" >&2
        exit 1
    fi
done
mkdir -p "$RUN_DIR"
for index in "${!CHECKPOINTS[@]}"; do
    checkpoint="${CHECKPOINTS[$index]}"
    name="$(basename "$checkpoint")"
    SPLITS=(train val)
    if (( index == 0 )); then
        SPLITS=(val)
    fi
    echo "==== $(date '+%F %T') $name splits=${SPLITS[*]}" | tee -a "$RUN_DIR/run.log"
    python policy_training/scripts/diagnose_robotwin_xpu_stopping.py \
        --checkpoint-dir "$checkpoint" --data-dir "$DATA_DIR" \
        --output-dir "$RUN_DIR/$name" --splits "${SPLITS[@]}" \
        --seeds 0 1 --progress-samples-per-episode "$PROGRESS_SAMPLES_PER_EPISODE" \
        --device "$DEVICE" --text-device "$TEXT_DEVICE" --model-root "$MODEL_ROOT" \
        2>&1 | tee -a "$RUN_DIR/run.log"
done
echo "Completed all four checkpoints: $RUN_DIR" | tee -a "$RUN_DIR/run.log"
