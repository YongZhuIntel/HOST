#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
if ! command -v conda >/dev/null 2>&1; then
    source /root/miniforge3/etc/profile.d/conda.sh
fi
ulimit -n 65536

RESUME=/llm/models/HOST/robotwin_per_horizon_rms_ab_20261117/per_horizon_rms/train_step_6154/step_6154
DATA=/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117
RUN="${RUN_DIR:-/llm/models/HOST/robotwin_tail_sampling_20261120_manual}"

mkdir "$RUN"
echo "Training log: $RUN/train.log"
echo "Expected final checkpoint: $RUN/train/step_7154"
conda run --no-capture-output -n HOST_Policy \
    python policy_training/scripts/train_robotwin_xpu_stage1.py \
    --resume "$RESUME" \
    --data-dir "$DATA" \
    --output-dir "$RUN/train" \
    --max-steps 7154 \
    --save-every-updates 250 \
    --gradient-accumulation-steps 4 \
    --learning-rate 0.0001 \
    --action-mode qpos_delta \
    --qpos-delta-clip 5.0 \
    --qpos-encoder-init random \
    --proprio-lr-scale 1.0 \
    --max-action-loss 10000 \
    --max-skipped-microbatches 8 \
    --action-noise-sampling-shift 5.0 \
    --video-progress-keys mask \
    --fixed-chunk-span \
    --trainable-checkpoint \
    --activation-offload \
    --device xpu:0 \
    --sample-episode-tail 2>&1 | tee "$RUN/train.log"
echo "Training finished: $RUN/train/step_7154"
