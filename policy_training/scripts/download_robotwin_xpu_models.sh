#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="${1:-/llm/models/HOST}"
DIFFSYNTH_ROOT="${MODEL_ROOT}/diffsynth"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-${MODEL_ROOT}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${MODEL_ROOT}/.cache/torch}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_ROOT}"
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope

if ! command -v hf >/dev/null 2>&1; then
    echo "Missing Hugging Face CLI. Activate HOST_Policy and install huggingface-hub first." >&2
    exit 1
fi

python - <<'PY'
import timm
import torch

print(f"Using torch {torch.__version__}; XPU available: {torch.xpu.is_available()}")
print(f"Using timm {timm.__version__}")
PY

mkdir -p "${MODEL_ROOT}/released/HOST" "${HF_HOME}" "${TORCH_HOME}"

hf download Guangyan/HOST model.pt \
    --local-dir "${MODEL_ROOT}/released/HOST"

hf download Wan-AI/Wan2.2-TI2V-5B \
    --include 'diffusion_pytorch_model*.safetensors' \
    --local-dir "${DIFFSYNTH_ROOT}/Wan-AI/Wan2.2-TI2V-5B"

python - "${DIFFSYNTH_ROOT}/DiffSynth-Studio/Wan-Series-Converted-Safetensors" <<'PY'
import sys

from modelscope import snapshot_download

snapshot_download(
    "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
    local_dir=sys.argv[1],
    allow_file_pattern=[
        "models_t5_umt5-xxl-enc-bf16.safetensors",
        "Wan2.2_VAE.safetensors",
    ],
)
PY

hf download Wan-AI/Wan2.1-T2V-1.3B \
    --include 'google/umt5-xxl/*' \
    --local-dir "${DIFFSYNTH_ROOT}/Wan-AI/Wan2.1-T2V-1.3B"

python - <<'PY'
import timm
import torch

print("Caching DINOv2 ViT-B/14 weights...")
torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14",
    pretrained=True,
    trust_repo=True,
)

print("Caching SigLIP SO400M/14 weights...")
timm.create_model("vit_so400m_patch14_siglip_224", pretrained=True, num_classes=0)
PY

cat <<EOF
Model assets downloaded under: ${MODEL_ROOT}
For inference, export:
  HF_ENDPOINT=${HF_ENDPOINT}
  HF_HOME=${HF_HOME}
  TORCH_HOME=${TORCH_HOME}
  DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_ROOT}

The current model config contains internal DINOv2/SigLIP paths; set
visual_encoder.backbone_local_repo, backbone_weights_path, and
siglip_local_weights_path to null in the deployment config to use the caches above.
The released model.pt is a raw checkpoint; the current open-loop evaluator expects
config.yaml plus checkpoints/weights/step_*.pt, so checkpoint/config adaptation is still required.
EOF
