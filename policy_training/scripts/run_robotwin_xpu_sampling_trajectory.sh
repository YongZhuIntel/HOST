#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

CHECKPOINT="${CHECKPOINT:-/llm/models/HOST/robotwin_memory_test_20261109_164405/train/step_804}"
OUTPUT="${OUTPUT:-/llm/models/HOST/validation/sampling_trajectory_step804_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "${CHECKPOINT}/complete.json" ]]; then
    echo "Incomplete checkpoint: ${CHECKPOINT}" >&2
    exit 1
fi
if [[ -e "$OUTPUT" ]]; then
    echo "Use a new OUTPUT directory: ${OUTPUT}" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$OUTPUT")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1
python policy_training/scripts/diagnose_robotwin_xpu_sampling_trajectory.py \
    --checkpoint-dir "$CHECKPOINT" --output-dir "$OUTPUT" \
    --device xpu:0 --teacher-noise-seeds "${NOISE_SEEDS:-4}" \
    "$@" 2>&1 | tee "${OUTPUT}.log"
