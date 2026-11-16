#!/usr/bin/env bash
# Resume step_2404 (or a later completed Scheme B checkpoint) on the 200-episode RMS dataset,
# evaluating all 20 validation episodes
# after each 250 optimizer updates. Run in test-image_zy_b8.1_conda / HOST_Policy.
#
#   RESUME_FROM=/llm/models/HOST/robotwin_random_anchor_a_20261112_113822/train_from_2154/step_2404 \
#   RUN_DIR=/llm/models/HOST/robotwin_scheme_b_20261113_v2 \
#   bash policy_training/scripts/run_robotwin_xpu_scheme_b.sh
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/robotwin_random_anchor_a_20261112_113822/train_from_2154/step_2404}"
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_prepared_rms_20261113_v2}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to a new output directory under /llm/models/HOST}"
TOTAL_STEPS="${TOTAL_STEPS:-2000}"
EVAL_EVERY="${EVAL_EVERY:-250}"
MAX_SKIPPED="${MAX_SKIPPED:-8}"
DEVICE="${DEVICE:-xpu:0}"
TEXT_DEVICE="${TEXT_DEVICE:-xpu:1}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"

if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Output already exists: ${RUN_DIR}. Choose a new RUN_DIR." >&2
    exit 1
fi
if ! [[ "$TOTAL_STEPS" =~ ^[1-9][0-9]*$ && "$EVAL_EVERY" =~ ^[1-9][0-9]*$ ]] \
        || (( TOTAL_STEPS % EVAL_EVERY != 0 )); then
    echo "TOTAL_STEPS and EVAL_EVERY must be positive, with TOTAL_STEPS divisible by EVAL_EVERY." >&2
    exit 1
fi

START_STEP="$(python - "$RESUME_FROM" "$DATA_DIR" <<'PY'
import json
import sys
from pathlib import Path
from omegaconf import OmegaConf

checkpoint, data_dir = Path(sys.argv[1]), Path(sys.argv[2])
complete = json.loads((checkpoint / "complete.json").read_text())
config = OmegaConf.load(checkpoint / "config.yaml")
expected = {
    "learning_rate": 1e-4,
    "gradient_accumulation_steps": 4,
    "action_mode": "qpos_delta",
    "qpos_encoder_init": "random",
    "proprio_lr_scale": 1.0,
    "max_action_loss": 1e4,
    "activation_offload": True,
    "stage1_trainable_checkpoint": True,
}
for key, value in expected.items():
    if config.get(key) != value:
        raise SystemExit(f"Checkpoint setting {key}={config.get(key)!r}; expected {value!r}")
if float(config.model.action_scheduler.sampling_shift) != 5.0:
    raise SystemExit("Scheme B requires action sampling shift 5")
if float(config.data.train.qpos_delta_clip) != 5.0:
    raise SystemExit("Scheme B requires RMS qpos_delta_clip 5")
if not (data_dir / "data_validation_report.json").is_file():
    raise SystemExit(f"Missing validated dataset at {data_dir}")
print(complete["step"])
PY
)"

mkdir -p "$RUN_DIR"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$LOG_DIR"
export XFORMERS_DISABLED=1

step() {
    local name="$1"; shift
    echo "==== $(date '+%F %T') ${name}" | tee -a "$LOG_DIR/run.log"
    "$@" 2>&1 | tee -a "$LOG_DIR/run.log"
}

CURRENT_RESUME="$RESUME_FROM"
CURRENT_STEP="$START_STEP"
while (( CURRENT_STEP < START_STEP + TOTAL_STEPS )); do
    NEXT_STEP=$((CURRENT_STEP + EVAL_EVERY))
    TRAIN_DIR="$RUN_DIR/train_step_${NEXT_STEP}"
    EVAL_DIR="$RUN_DIR/eval_step_${NEXT_STEP}"
    DATA_SWITCH_ARGS=(--allow-data-change)
    step "train_${NEXT_STEP}" python policy_training/scripts/train_robotwin_xpu_stage1.py \
        --resume "$CURRENT_RESUME" \
        --data-dir "$DATA_DIR" \
        --output-dir "$TRAIN_DIR" \
        --max-steps "$NEXT_STEP" \
        --save-every-updates "$EVAL_EVERY" \
        --gradient-accumulation-steps 4 \
        --learning-rate 0.0001 \
        --action-mode qpos_delta \
        --qpos-delta-clip 5.0 \
        --qpos-encoder-init random \
        --proprio-lr-scale 1.0 \
        --max-action-loss 10000 \
        --action-noise-sampling-shift 5.0 \
        --video-progress-keys mask \
        --fixed-chunk-span \
        --trainable-checkpoint \
        --max-skipped-microbatches "$MAX_SKIPPED" \
        --activation-offload \
        --device "$DEVICE" \
        "${DATA_SWITCH_ARGS[@]}"

    step "evaluate_${NEXT_STEP}" python policy_training/scripts/evaluate_robotwin_xpu_scheme_b.py \
        --checkpoint-dir "$TRAIN_DIR/step_${NEXT_STEP}" \
        --data-dir "$DATA_DIR" \
        --output-dir "$EVAL_DIR" \
        --model-root "$MODEL_ROOT" \
        --device "$DEVICE" \
        --text-device "$TEXT_DEVICE"
    python -c 'import json,sys; s=json.load(open(sys.argv[1])); print("gates:", json.dumps(s["gates"], sort_keys=True))' \
        "$EVAL_DIR/summary.json" | tee -a "$LOG_DIR/run.log"

    CURRENT_RESUME="$TRAIN_DIR/step_${NEXT_STEP}"
    CURRENT_STEP="$NEXT_STEP"
done

echo "Scheme B finished at step ${CURRENT_STEP}. Per-step gates are under ${RUN_DIR}/eval_step_*/summary.json" \
    | tee -a "$LOG_DIR/run.log"
