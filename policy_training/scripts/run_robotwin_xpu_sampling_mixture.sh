#!/usr/bin/env bash
# Fixed-oracle step_4154 experiment. No training or checkpoint modification.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != HOST_Policy ]]; then
    echo "Activate HOST_Policy inside test-image_zy_b8.1_conda first." >&2
    exit 1
fi
CHECKPOINT="${CHECKPOINT:-/llm/models/HOST/robotwin_scheme_b_20261113_v2/train_step_4154/step_4154}"
REFERENCE_ACTIONS="${REFERENCE_ACTIONS:-/llm/models/HOST/stopping_diagnostics_20261116/step_4154/actions.jsonl}"
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_prepared_rms_20261113_v2}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to a new output directory}"
if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing existing output: $RUN_DIR" >&2
    exit 1
fi
if [[ ! -f "$CHECKPOINT/complete.json" || ! -f "$REFERENCE_ACTIONS" ]]; then
    echo "Missing checkpoint or reference actions." >&2
    exit 1
fi
python policy_training/scripts/diagnose_robotwin_xpu_sampling_mixture.py \
    --checkpoint-dir "$CHECKPOINT" --reference-actions "$REFERENCE_ACTIONS" \
    --data-dir "$DATA_DIR" --output-dir "$RUN_DIR" \
    --train-per-group 20 --selection-seed 0 \
    --model-root "${MODEL_ROOT:-/llm/models/HOST}" \
    --device "${DEVICE:-xpu:0}" --text-device "${TEXT_DEVICE:-xpu:1}"
