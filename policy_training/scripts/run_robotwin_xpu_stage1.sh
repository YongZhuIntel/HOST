#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

exec python policy_training/scripts/train_robotwin_xpu_stage1.py \
    --max-steps 500 \
    --gradient-accumulation-steps 4 \
    --save-every 100 \
    --qpos-encoder-init neutral \
    --output-dir /llm/models/HOST/robotwin_stage1 \
    "$@"
