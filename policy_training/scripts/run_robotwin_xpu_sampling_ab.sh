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
NOISE_SEEDS="${NOISE_SEEDS:-4}"
OUTPUT="${OUTPUT:-/llm/models/HOST/validation/sampling_ab_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "${CHECKPOINT}/complete.json" ]]; then
    echo "Incomplete checkpoint: ${CHECKPOINT}" >&2
    exit 1
fi
if [[ ! "$NOISE_SEEDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NOISE_SEEDS must be a positive integer: ${NOISE_SEEDS}" >&2
    exit 1
fi
if [[ -e "$OUTPUT" ]]; then
    echo "Use a new OUTPUT directory: ${OUTPUT}" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$OUTPUT")"
mkdir "$OUTPUT"

export CHECKPOINT NOISE_SEEDS
echo "checkpoint=${CHECKPOINT} noise_seeds=${NOISE_SEEDS} output=${OUTPUT}" \
    | tee "${OUTPUT}/launch.log"

echo "Starting A: fixed eight-sample noise grid" | tee -a "${OUTPUT}/launch.log"
OUTPUT="${OUTPUT}/noise_grid" SAMPLES=8 \
    bash policy_training/scripts/run_robotwin_xpu_noise_grid_8seeds.sh

echo "A completed; starting B: sampling trajectories" | tee -a "${OUTPUT}/launch.log"
OUTPUT="${OUTPUT}/sampling_trajectory" \
    bash policy_training/scripts/run_robotwin_xpu_sampling_trajectory.sh

echo "A and B completed: ${OUTPUT}" | tee -a "${OUTPUT}/launch.log"
