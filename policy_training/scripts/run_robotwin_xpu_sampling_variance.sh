#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

CHECKPOINT="${CHECKPOINT:-/llm/models/HOST/robotwin_feedback_long_20261106_143530/train/step_404}"
REFERENCE_CASES="${REFERENCE_CASES:-/llm/models/HOST/validation/feedback_quality_20261106_2351/after_openloop/cases.json}"
OUTPUT="${OUTPUT:-/llm/models/HOST/validation/sampling_variance_step404_$(date +%Y%m%d_%H%M%S)}"
RESUME="${RESUME:-0}"
if [[ -e "$OUTPUT" && "$RESUME" != "1" ]]; then
    echo "Use a new OUTPUT directory: ${OUTPUT}" >&2
    exit 1
fi
if [[ ! -f "${CHECKPOINT}/complete.json" ]]; then
    echo "Incomplete checkpoint: ${CHECKPOINT}" >&2
    exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1
args=(
    --checkpoint-dir "$CHECKPOINT"
    --reference-cases "$REFERENCE_CASES"
    --output-dir "$OUTPUT"
)
if [[ "$RESUME" == "1" ]]; then
    args+=(--resume)
fi
python policy_training/scripts/diagnose_robotwin_xpu_sampling_variance.py "${args[@]}" \
    2>&1 | tee -a "${OUTPUT}.log"
