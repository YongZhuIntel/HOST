#!/usr/bin/env bash
# Fine-tune step_404 on eight fixed samples, then evaluate those same frames.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/robotwin_feedback_long_20261106_143530/train/step_404}"
DATA_DIR="${DATA_DIR:-/llm/datasets/HOST/robotwin_overfit4_rms}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"
CASES="${CASES:-${ROOT}/policy_training/configs/robotwin_xpu_memory_test_cases.json}"
RUN_DIR="${RUN_DIR:-/llm/models/HOST/robotwin_memory_test_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Use a new RUN_DIR: ${RUN_DIR}" >&2
    exit 1
fi
if [[ ! -f "$CASES" ]]; then
    echo "Fixed sample list not found: ${CASES}" >&2
    exit 1
fi
START_STEP="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' \
    "${RESUME_FROM}/complete.json")"
MAX_STEPS="${MAX_STEPS:-$((START_STEP + 200))}"
if (( MAX_STEPS - START_STEP != 200 )); then
    echo "Memory test expects exactly 200 updates; got start=${START_STEP}, target=${MAX_STEPS}" >&2
    exit 1
fi
mkdir -p "$RUN_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1

echo "resume=${RESUME_FROM} target=${MAX_STEPS} fixed_cases=${CASES} " \
    "action_noise_sampling_shift=${ACTION_NOISE_SAMPLING_SHIFT:-train_shift} run=${RUN_DIR}" \
    | tee "${RUN_DIR}/launch.log"

TRAINING_OVERRIDES=()
if [[ -n "${ACTION_NOISE_SAMPLING_SHIFT:-}" ]]; then
    TRAINING_OVERRIDES+=(--action-noise-sampling-shift "$ACTION_NOISE_SAMPLING_SHIFT")
fi

python policy_training/scripts/train_robotwin_xpu_stage1.py \
    --resume "$RESUME_FROM" \
    --model-root "$MODEL_ROOT" \
    --data-dir "$DATA_DIR" \
    --output-dir "${RUN_DIR}/train" \
    --fixed-samples "$CASES" \
    --device xpu:0 --seed 42 \
    --max-steps "$MAX_STEPS" --save-every-updates 50 \
    --gradient-accumulation-steps 4 \
    --learning-rate 1e-4 \
    --action-mode qpos_delta --qpos-delta-clip 5 \
    --qpos-encoder-init random --proprio-lr-scale 1 \
    --fixed-chunk-span \
    --lora-rank 0 --video-lora-rank 0 \
    --video-progress-keys mask \
    --activation-offload \
    --max-action-loss 10000 --max-skipped-microbatches 0 \
    "${TRAINING_OVERRIDES[@]}" \
    2>&1 | tee "${RUN_DIR}/train.log"

for updates in 0 50 100 200; do
    step=$((START_STEP + updates))
    checkpoint="$RESUME_FROM"
    if (( updates > 0 )); then
        checkpoint="${RUN_DIR}/train/step_${step}"
    fi
    python policy_training/scripts/diagnose_robotwin_xpu_sampling_variance.py \
        --checkpoint-dir "$checkpoint" \
        --fixed-cases "$CASES" \
        --data-dir "$DATA_DIR" \
        --static-hold-threshold 0.05 \
        --task-window-mode training_dtw \
        --output-dir "${RUN_DIR}/memory_eval_step_${step}" \
        2>&1 | tee "${RUN_DIR}/memory_eval_step_${step}.log"
done

echo "Training and fixed-case evaluations completed: ${RUN_DIR}" | tee -a "${RUN_DIR}/launch.log"
