#!/usr/bin/env bash
# Continue an overfit run for more steps, then repeat the open-loop check on the same episodes.
#   error keeps dropping clearly -> mostly under-training: train longer on full data
#   error plateaus               -> trainable capacity: add LoRA / unfreeze action-expert layers
#
# All training settings (data, learning rate, accumulation, action mode, initialization,
# encoder learning-rate scale, LoRA, offload, safety limit) are read from the checkpoint's
# config.yaml, because resume rejects any mismatch.
#
# Usage (inside test-image_zy_b8.1_conda):
#   conda activate HOST_Policy
#   cd /llm/zhuyong/vla/HOST
#   bash policy_training/scripts/run_robotwin_xpu_overfit_resume.sh
# Required:    RESUME_FROM (a train/step_N directory), e.g.
#   RESUME_FROM=/llm/models/HOST/robotwin_overfit_<time>/train/step_200 bash policy_training/scripts/...
# Overridable: EXTRA_STEPS (default 200),
#              MAX_SKIPPED (rare action-loss spikes skipped before aborting, default 8).
#              VIDEO_PROGRESS_KEYS (legacy|mask; unset inherits checkpoint policy).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

SCRIPTS=policy_training/scripts
RESUME_FROM="${RESUME_FROM:?Set RESUME_FROM to the train/step_N directory to continue}"
EXTRA_STEPS="${EXTRA_STEPS:-200}"
MAX_SKIPPED="${MAX_SKIPPED:-8}"
FEEDBACK_ARGS=()
if [[ -n "${VIDEO_PROGRESS_KEYS:-}" ]]; then
    FEEDBACK_ARGS=(--video-progress-keys "$VIDEO_PROGRESS_KEYS")
fi
if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi

# Fields as "NAME=value" lines; data_dir is the parent of the train split directory.
eval "$(python - "${RESUME_FROM}/config.yaml" <<'PY'
import json, shlex, sys
from pathlib import Path
from omegaconf import OmegaConf
config = OmegaConf.load(sys.argv[1])
step = json.loads((Path(sys.argv[1]).parent / "complete.json").read_text())["step"]
values = {
    "START_STEP": step,
    "DATA_DIR": Path(config.data.train.data_path).parent.parent,
    "LR": config.learning_rate,
    "ACCUMULATION": config.gradient_accumulation_steps,
    "ACTION_MODE": config.get("action_mode", "absolute"),
    "QPOS_ENCODER_INIT": config.qpos_encoder_init,
    "PROPRIO_LR_SCALE": config.get("proprio_lr_scale", 1.0),
    "MAX_ACTION_LOSS": config.max_action_loss,
    "OFFLOAD": "--activation-offload" if config.activation_offload else "--no-activation-offload",
    "LORA_RANK": (config.get("action_lora") or {}).get("rank", 0),
    "LORA_ALPHA": (config.get("action_lora") or {}).get("alpha", 0.0),
    "VIDEO_LORA_RANK": (config.get("video_lora") or {}).get("rank", 0),
    "VIDEO_LORA_ALPHA": (config.get("video_lora") or {}).get("alpha", 0.0),
    "QPOS_DELTA_CLIP": config.data.train.get("qpos_delta_clip", 1.0),
    "FIXED_SPAN_FLAG": "--fixed-chunk-span" if (
        config.data.train.sampling_interval_min_mult == config.data.train.sampling_interval_max_mult == 1.0
    ) else "",
}
for name, value in values.items():
    print(f"{name}={shlex.quote(str(value))}")
PY
)"

TARGET_STEP=$((START_STEP + EXTRA_STEPS))
RUN_DIR="$(dirname "$(dirname "$RESUME_FROM")")"
TRAIN_DIR="${RUN_DIR}/train_resume_step${TARGET_STEP}"
LOG_DIR="${RUN_DIR}/logs"
# Refuse before writing any log: step logs reuse fixed names inside the run's logs/ directory.
for output in "$TRAIN_DIR" "${RUN_DIR}/openloop_overfit_step${TARGET_STEP}" \
        "${RUN_DIR}/video_check_step${TARGET_STEP}"; do
    if [[ -e "$output" ]]; then
        echo "Already exists: ${output}. This run was already continued to step ${TARGET_STEP};" \
            "pick another RESUME_FROM or EXTRA_STEPS." >&2
        exit 1
    fi
done
mkdir -p "$LOG_DIR"
export XFORMERS_DISABLED=1

step() {
    local name="$1"; shift
    echo "==== [$(date '+%F %T')] ${name}" | tee -a "${LOG_DIR}/run.log"
    "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
    echo "==== [$(date '+%F %T')] ${name} done" | tee -a "${LOG_DIR}/run.log"
}

echo "resume=${RESUME_FROM} steps=${START_STEP}->${TARGET_STEP} data=${DATA_DIR} lr=${LR}" \
    "accumulation=${ACCUMULATION} action=${ACTION_MODE} qpos_init=${QPOS_ENCODER_INIT}" \
    "proprio_lr_scale=${PROPRIO_LR_SCALE} lora_rank=${LORA_RANK} video_lora_rank=${VIDEO_LORA_RANK}" \
    | tee -a "${LOG_DIR}/run.log"

# Save only the final step (each checkpoint is ~16 GB).
step "resume_train_step${TARGET_STEP}" python "${SCRIPTS}/train_robotwin_xpu_stage1.py" \
    --resume "$RESUME_FROM" \
    --data-dir "$DATA_DIR" \
    --output-dir "$TRAIN_DIR" \
    --max-steps "$TARGET_STEP" \
    --gradient-accumulation-steps "$ACCUMULATION" \
    --save-every "$TARGET_STEP" \
    --learning-rate "$LR" \
    --action-mode "$ACTION_MODE" \
    --qpos-delta-clip "$QPOS_DELTA_CLIP" \
    --qpos-encoder-init "$QPOS_ENCODER_INIT" \
    --proprio-lr-scale "$PROPRIO_LR_SCALE" \
    --max-action-loss "$MAX_ACTION_LOSS" \
    --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA" \
    --video-lora-rank "$VIDEO_LORA_RANK" --video-lora-alpha "$VIDEO_LORA_ALPHA" \
    ${FIXED_SPAN_FLAG:+"$FIXED_SPAN_FLAG"} \
    --max-skipped-microbatches "$MAX_SKIPPED" \
    "${FEEDBACK_ARGS[@]}" \
    "$OFFLOAD"

step "openloop_overfit_step${TARGET_STEP}" python "${SCRIPTS}/evaluate_robotwin_xpu_openloop.py" \
    --checkpoint-dir "${TRAIN_DIR}/step_${TARGET_STEP}" \
    --data-dir "$DATA_DIR" --split train \
    --output-dir "${RUN_DIR}/openloop_overfit_step${TARGET_STEP}"

step "video_check_step${TARGET_STEP}" python "${SCRIPTS}/evaluate_robotwin_xpu_video.py" \
    --checkpoint-dir "${TRAIN_DIR}/step_${TARGET_STEP}" \
    --data-dir "$DATA_DIR" --split train \
    --output-dir "${RUN_DIR}/video_check_step${TARGET_STEP}"

echo "All steps finished. Results: ${RUN_DIR}/openloop_overfit_step${TARGET_STEP}," \
    "${RUN_DIR}/video_check_step${TARGET_STEP}" | tee -a "${LOG_DIR}/run.log"
