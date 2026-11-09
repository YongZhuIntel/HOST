#!/usr/bin/env bash
# Overfit test: can Stage 1 fit a tiny RoboTwin set at all?
#
# Prepares 4 episodes per training task (2 train + 2 val), trains Stage 1 on the 8 train
# episodes, then runs the open-loop check on those same train episodes for the new
# checkpoint (and optionally for BASELINE_CHECKPOINT).
#   beats hold on its own training episodes -> mostly under-training / learning rate
#   still worse than hold                    -> action representation or trainable capacity
#
# Usage (inside test-image_zy_b8.1_conda):
#   conda activate HOST_Policy
#   cd /llm/zhuyong/vla/HOST
#   bash policy_training/scripts/run_robotwin_xpu_overfit.sh
# Overridable: OVERFIT_DATA_DIR, OVERFIT_RUN_DIR, OVERFIT_STEPS, OVERFIT_LR,
#              ACTION_MODE (qpos_delta|absolute), QPOS_ENCODER_INIT (random|neutral|released),
#              PROPRIO_LR_SCALE, LORA_RANK (action-expert LoRA, 0 disables),
#              VIDEO_LORA_RANK (video-expert LoRA, 0 disables),
#              FIXED_SPAN (1 trains every chunk over exactly 24 frames, 0 keeps 0.5x-2x spans),
#              DELTA_NORM (rms|max qpos-offset normalisation used when preparing new data),
#              QPOS_DELTA_CLIP (normalised offset clip; ~5 for rms, 1 for max),
#              MAX_SKIPPED (rare action-loss spikes skipped before aborting),
#              VIDEO_PROGRESS_KEYS (legacy|mask; opt-in video progress K/V feedback handling),
#              BASELINE_CHECKPOINT (empty skips the baseline evaluation).
# The first run (absolute qpos, neutral init, lr 1e-4) is the reference result on the same
# 8 episodes: /llm/models/HOST/robotwin_overfit_20261102_154003/openloop_overfit.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

SCRIPTS=policy_training/scripts
# Same episodes as robotwin_overfit4; arm offsets normalised by per-joint RMS (unit scale like
# the diffusion noise) instead of the max-based robotwin_overfit4_delta.
DELTA_NORM="${DELTA_NORM:-rms}"
DATA_DIR="${OVERFIT_DATA_DIR:-/llm/datasets/HOST/robotwin_overfit4_${DELTA_NORM}}"
RUN_DIR="${OVERFIT_RUN_DIR:-/llm/models/HOST/robotwin_overfit_$(date +%Y%m%d_%H%M%S)}"
STEPS="${OVERFIT_STEPS:-200}"
LR="${OVERFIT_LR:-1e-4}"
ACTION_MODE="${ACTION_MODE:-qpos_delta}"
QPOS_ENCODER_INIT="${QPOS_ENCODER_INIT:-random}"
PROPRIO_LR_SCALE="${PROPRIO_LR_SCALE:-1}"
LORA_RANK="${LORA_RANK:-32}"
VIDEO_LORA_RANK="${VIDEO_LORA_RANK:-16}"
FIXED_SPAN="${FIXED_SPAN:-1}"
QPOS_DELTA_CLIP="${QPOS_DELTA_CLIP:-$([[ "$DELTA_NORM" == rms ]] && echo 5 || echo 1)}"
MAX_SKIPPED="${MAX_SKIPPED:-8}"
FEEDBACK_ARGS=()
if [[ -n "${VIDEO_PROGRESS_KEYS:-}" ]]; then
    FEEDBACK_ARGS=(--video-progress-keys "$VIDEO_PROGRESS_KEYS")
fi
BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT-}"
LOG_DIR="${RUN_DIR}/logs"
mkdir -p "$LOG_DIR"
export XFORMERS_DISABLED=1

step() {
    local name="$1"; shift
    echo "==== [$(date '+%F %T')] ${name}" | tee -a "${LOG_DIR}/run.log"
    "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
    echo "==== [$(date '+%F %T')] ${name} done" | tee -a "${LOG_DIR}/run.log"
}

echo "data=${DATA_DIR} run=${RUN_DIR} steps=${STEPS} lr=${LR} action=${ACTION_MODE}" \
    "qpos_init=${QPOS_ENCODER_INIT} proprio_lr_scale=${PROPRIO_LR_SCALE} lora_rank=${LORA_RANK}" \
    "video_lora_rank=${VIDEO_LORA_RANK} fixed_span=${FIXED_SPAN} delta_norm=${DELTA_NORM}" \
    "qpos_delta_clip=${QPOS_DELTA_CLIP} max_skipped=${MAX_SKIPPED}" \
    "baseline=${BASELINE_CHECKPOINT:-none}" \
    | tee "${LOG_DIR}/run.log"

if [[ ! -d "$DATA_DIR" ]]; then
    step 1_prepare python "${SCRIPTS}/prepare_robotwin_xpu_data.py" \
        --output-dir "$DATA_DIR" --limit-episodes 4 --delta-norm "$DELTA_NORM"
else
    echo "Reusing prepared data: ${DATA_DIR}" | tee -a "${LOG_DIR}/run.log"
fi

if [[ ! -f "${DATA_DIR}/data_validation_report.json" ]]; then
    step 2_validate python "${SCRIPTS}/validate_robotwin_xpu_data.py" \
        --data-dir "$DATA_DIR" --encode-text --all-samples
else
    echo "Reusing validated data and text caches" | tee -a "${LOG_DIR}/run.log"
fi

# Save only the final step (each checkpoint is ~16 GB).
step 3_train python "${SCRIPTS}/train_robotwin_xpu_stage1.py" \
    --data-dir "$DATA_DIR" \
    --output-dir "${RUN_DIR}/train" \
    --max-steps "$STEPS" \
    --gradient-accumulation-steps 4 \
    --save-every "$STEPS" \
    --learning-rate "$LR" \
    --action-mode "$ACTION_MODE" \
    --qpos-delta-clip "$QPOS_DELTA_CLIP" \
    --qpos-encoder-init "$QPOS_ENCODER_INIT" \
    --proprio-lr-scale "$PROPRIO_LR_SCALE" \
    --lora-rank "$LORA_RANK" \
    --video-lora-rank "$VIDEO_LORA_RANK" \
    $([[ "$FIXED_SPAN" == 1 ]] && echo --fixed-chunk-span) \
    --max-skipped-microbatches "$MAX_SKIPPED" \
    "${FEEDBACK_ARGS[@]}"

printf -v STEP_DIR "%s/train/step_%d" "$RUN_DIR" "$STEPS"
step 4_openloop_overfit python "${SCRIPTS}/evaluate_robotwin_xpu_openloop.py" \
    --checkpoint-dir "$STEP_DIR" \
    --data-dir "$DATA_DIR" --split train \
    --output-dir "${RUN_DIR}/openloop_overfit"

# Do predicted future frames beat copying the current frame? (actions follow these frames)
step 5_video_check python "${SCRIPTS}/evaluate_robotwin_xpu_video.py" \
    --checkpoint-dir "$STEP_DIR" \
    --data-dir "$DATA_DIR" --split train \
    --output-dir "${RUN_DIR}/video_check"

# One-step action error per forced (action, video) noise level vs holding the pose.
step 6_noise_levels python "${SCRIPTS}/diagnose_robotwin_xpu_noise_levels.py" \
    --checkpoint-dir "$STEP_DIR" \
    --output-dir "${RUN_DIR}/noise_levels"

if [[ -n "$BASELINE_CHECKPOINT" ]]; then
    step 7_openloop_baseline python "${SCRIPTS}/evaluate_robotwin_xpu_openloop.py" \
        --checkpoint-dir "$BASELINE_CHECKPOINT" \
        --data-dir "$DATA_DIR" --split train \
        --output-dir "${RUN_DIR}/openloop_baseline_step500"
fi

echo "All steps finished. Results: ${RUN_DIR}" | tee -a "${LOG_DIR}/run.log"
