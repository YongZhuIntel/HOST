#!/usr/bin/env bash
# Sequential Stage 1 random-anchor training and paired diagnostics.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/robotwin_feedback_long_20261106_143530/train/step_404}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_overfit4_rms}"
RUN_DIR="${RUN_DIR:-/llm/models/HOST/robotwin_random_anchor_a_$(date +%Y%m%d_%H%M%S)}"
UPDATES="${UPDATES:-2000}"
INTERVAL=250
if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Use a new RUN_DIR: ${RUN_DIR}" >&2
    exit 1
fi
if [[ ! "$UPDATES" =~ ^[1-9][0-9]*$ ]] || (( UPDATES < INTERVAL || UPDATES % INTERVAL != 0 )); then
    echo "UPDATES must be a positive multiple of ${INTERVAL}" >&2
    exit 1
fi
start="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' \
    "${RESUME_FROM}/complete.json")"
mkdir -p "$RUN_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1
cases="${RUN_DIR}/evaluation_cases.json"
python policy_training/scripts/diagnose_robotwin_xpu_random_anchor.py \
    --make-cases --cases "$cases" --data-dir "$DATA_DIR"
echo "resume=${RESUME_FROM} updates=${UPDATES} interval=${INTERVAL} run=${RUN_DIR}" \
    | tee "${RUN_DIR}/launch.log"

checkpoint="$RESUME_FROM"
for ((updates=0; updates<=UPDATES; updates+=INTERVAL)); do
    step=$((start + updates))
    if (( updates > 0 )); then
        python policy_training/scripts/train_robotwin_xpu_stage1.py \
            --resume "$checkpoint" --model-root "$MODEL_ROOT" --data-dir "$DATA_DIR" \
            --output-dir "${RUN_DIR}/train_from_$((step - INTERVAL))" \
            --device xpu:0 --seed 42 --max-steps "$step" --save-every-updates "$INTERVAL" \
            --gradient-accumulation-steps 4 --learning-rate 1e-4 \
            --action-mode qpos_delta --qpos-delta-clip 5 \
            --qpos-encoder-init random --proprio-lr-scale 1 --fixed-chunk-span \
            --lora-rank 0 --video-lora-rank 0 --video-progress-keys mask \
            --activation-offload --max-action-loss 10000 --max-skipped-microbatches 0 \
            --trainable-checkpoint 2>&1 | tee "${RUN_DIR}/train_step_${step}.log"
        checkpoint="${RUN_DIR}/train_from_$((step - INTERVAL))/step_${step}"
    fi
    python policy_training/scripts/diagnose_robotwin_xpu_oracle_window_progress.py \
        --checkpoint-dir "$checkpoint" --output-dir "${RUN_DIR}/progress_step_${step}" \
        --model-root "$MODEL_ROOT" --data-dir "$DATA_DIR" --device xpu:0 \
        2>&1 | tee "${RUN_DIR}/progress_step_${step}.log"
    python policy_training/scripts/diagnose_robotwin_xpu_random_anchor.py \
        --checkpoint-dir "$checkpoint" --output-dir "${RUN_DIR}/actions_step_${step}" \
        --cases "$cases" --model-root "$MODEL_ROOT" --data-dir "$DATA_DIR" --device xpu:0 \
        2>&1 | tee "${RUN_DIR}/actions_step_${step}.log"
done
echo "Training and diagnostics completed: ${RUN_DIR}" | tee -a "${RUN_DIR}/launch.log"
