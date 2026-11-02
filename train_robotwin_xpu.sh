RUN_DIR="/llm/models/HOST/robotwin_stage1_fixed_$(date +%Y%m%d_%H%M%S)"
set -o pipefail
bash policy_training/scripts/run_robotwin_xpu_stage1.sh \
  --output-dir "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
