ulimit -n 65536
export XFORMERS_DISABLED=1

python policy_training/scripts/train_robotwin_xpu_stage1.py \
  --probe \
  --max-steps 2 \
  --gradient-accumulation-steps 4 \
  --output-dir "/llm/models/HOST/validation/stage1_manual_$(date +%Y%m%d_%H%M%S)"
