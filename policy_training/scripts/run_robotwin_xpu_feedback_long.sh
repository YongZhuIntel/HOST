#!/usr/bin/env bash
# Continue the validated RMS/no-LoRA feedback-masked checkpoint, retaining periodic checkpoints.
# Run inside test-image_zy_b8.1_conda, conda HOST_Policy. Allow roughly 1.2-1.7 hours.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/validation/rms_feedback_short_resume_20261106/resume/step_204}"
RUN_DIR="${RUN_DIR:-/llm/models/HOST/robotwin_feedback_long_$(date +%Y%m%d_%H%M%S)}"
MAX_STEPS="${MAX_STEPS:-404}"
SAVE_EVERY="${SAVE_EVERY:-50}"
if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Use a new RUN_DIR: ${RUN_DIR}" >&2
    exit 1
fi
mkdir -p "$RUN_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1

echo "resume=${RESUME_FROM} target=${MAX_STEPS} save_every=${SAVE_EVERY} run=${RUN_DIR}" \
    | tee "${RUN_DIR}/launch.log"

python policy_training/scripts/train_robotwin_xpu_stage1.py \
    --resume "$RESUME_FROM" \
    --model-root /llm/models/HOST \
    --data-dir /llm/datasets/HOST/robotwin_overfit4_rms \
    --output-dir "${RUN_DIR}/train" \
    --device xpu:0 --seed 42 \
    --max-steps "$MAX_STEPS" --save-every "$SAVE_EVERY" \
    --gradient-accumulation-steps 4 \
    --learning-rate 1e-4 \
    --action-mode qpos_delta --qpos-delta-clip 5 \
    --qpos-encoder-init random --proprio-lr-scale 1 \
    --fixed-chunk-span \
    --lora-rank 0 --video-lora-rank 0 \
    --video-progress-keys mask \
    --activation-offload \
    --max-action-loss 10000 --max-skipped-microbatches 0 \
    2>&1 | tee "${RUN_DIR}/train.log"

echo "Training completed: ${RUN_DIR}/train/step_${MAX_STEPS}" | tee -a "${RUN_DIR}/launch.log"
