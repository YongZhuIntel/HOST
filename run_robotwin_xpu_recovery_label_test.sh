#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source /root/miniforge3/etc/profile.d/conda.sh
ulimit -Sn 65536

run="${RUN_DIR:-/llm/models/HOST/robotwin_dagger_round1_retry_20261124_1014}"
output="${OUTPUT_DIR:-$run/label_fit_full}"
script=policy_training/scripts/evaluate_robotwin_xpu_recovery_labels.py
baseline=/llm/models/HOST/robotwin_tail_sampling_20261120_manual/train/step_7154
if [[ -e "$output" ]]; then
    echo "Output already exists: $output. Set OUTPUT_DIR to a new path." >&2
    exit 1
fi

conda activate HOST_Policy
python -u "$script" prepare --run-dir "$run" --output-dir "$output"
for label in baseline control recovery; do
    checkpoint="$run/ab/$label/step_8154"
    if [[ "$label" == baseline ]]; then checkpoint="$baseline"; fi
    python -u "$script" predict --run-dir "$run" --output-dir "$output" \
        --checkpoint "$checkpoint" --label "$label" 2>&1 | tee "$output/$label.log"
done

# No model process remains alive when the renderer is created for FK scoring.
conda activate robotwin_test
export PYTHONPATH=/llm/zhuyong/RoboTwin
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MESA_VK_DEVICE_SELECT=8086:e210 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VK_ADD_LAYER_PATH=/llm/zhuyong/RoboTwin/vk_layer_no_device_clock
export VK_INSTANCE_LAYERS=VK_LAYER_robotwin_no_device_clock
export ROBOTWIN_CAMERA_SHADER=default ROBOTWIN_CAMERA_NEAR=0.02
export ROBOTWIN_LIFT_POT_MODEL_ID=0 ROBOTWIN_EXPERT_CHECK=0
python -u "$script" score --run-dir "$run" --output-dir "$output" 2>&1 | tee "$output/score.log"
echo "Recovery-label fitting report: $output/summary.json"
