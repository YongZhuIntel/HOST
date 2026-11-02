"""Validate the released HOST checkpoint on XPU without executing robot actions."""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import time

import _ensure_project_src

_ensure_project_src.ensure()

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from self_grounded_prediction.models.wan22.helpers.loader import (
    _load_registered_model,
    _resolve_configs,
)
from self_grounded_prediction.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from self_grounded_prediction.utils.pytorch_utils import resolve_torch_device

logger = logging.getLogger(__name__)
MODEL_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/model/self_grounded_predictor_joint_cross_attn_ve.yaml"
)
TASK_CONFIG = (
    MODEL_CONFIG.parents[1] / "task/real_joint_2cam_224_1e-4_pac_headwise_ncp_ve.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--progress-steps", type=int, default=2)
    parser.add_argument("--task-video-frames", type=int, default=5)
    parser.add_argument("--prompt", default="Click the bell.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.progress_steps < 1:
        parser.error("--steps and --progress-steps must be positive")
    if args.task_video_frames < 5 or args.task_video_frames % 4 != 1:
        parser.error("--task-video-frames must be at least 5 and satisfy T % 4 == 1")
    return args


@torch.inference_mode()
def encode_prompt(prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    _, text_config, _, tokenizer_config = _resolve_configs(
        "Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B"
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    encoder = _load_registered_model(
        text_config.path, "wan_video_text_encoder", torch.bfloat16, str(device)
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path, seq_len=512, clean="whitespace"
    )
    ids, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
    mask = mask.to(device=device, dtype=torch.bool)
    context = encoder(ids.to(device), mask)
    context = context.masked_fill(~mask.unsqueeze(-1), 0)
    if not torch.isfinite(context).all():
        raise ValueError("Text encoder produced non-finite embeddings")
    return context.cpu(), mask.cpu()


def build_config(model_root: Path, progress_steps: int):
    config = OmegaConf.create({
        "data": {"train": {"processor": {
            "action_output_dim": 22, "proprio_output_dim": 20,
        }}},
        "model": OmegaConf.merge(
            OmegaConf.load(MODEL_CONFIG), OmegaConf.load(TASK_CONFIG).model
        ),
    })
    config.model.load_text_encoder = False
    config.model.skip_dit_load_from_pretrain = True
    config.model.action_dit_pretrained_path = None
    config.model.mot_checkpoint_mixed_attn = False
    config.model.video_dit_config.use_gradient_checkpointing = False
    config.model.action_dit_config.use_gradient_checkpointing = False
    config.model.num_inference_steps_progress = progress_steps
    config.model.log_cross_attn_weights = False
    hub = model_root / ".cache/torch/hub"
    dino_repo = hub / "facebookresearch_dinov2_main"
    dino_weights = hub / "checkpoints/dinov2_vitb14_pretrain.pth"
    siglip_snapshots = list(
        (model_root / ".cache/huggingface/hub").glob(
            "models--timm--vit_so400m_patch14_siglip_224.v2_webli/snapshots/*/model.safetensors"
        )
    )
    if len(siglip_snapshots) != 1:
        raise ValueError(
            f"Expected exactly one cached SigLIP snapshot, found {siglip_snapshots}"
        )
    for path in (dino_repo, dino_weights, siglip_snapshots[0]):
        if not path.exists():
            raise FileNotFoundError(f"Required offline vision asset is missing: {path}")
    config.model.visual_encoder.backbone_local_repo = str(dino_repo)
    config.model.visual_encoder.backbone_weights_path = str(dino_weights)
    config.model.visual_encoder.siglip_local_weights_path = str(siglip_snapshots[0])
    return config


def load_released_weights(model, path: Path) -> dict[str, int]:
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    key_counts = {}
    for name in (
        "mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder",
    ):
        module = getattr(model, name)
        module.load_state_dict(payload[name], strict=True)
        key_counts[name] = len(payload[name])
    logger.info("All released checkpoint keys matched strictly: %s", key_counts)
    return key_counts


def main() -> None:
    args = parse_args()
    model_root = args.model_root.resolve()
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(model_root / "diffsynth")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(model_root / ".cache/huggingface")
    os.environ["TORCH_HOME"] = str(model_root / ".cache/torch")
    os.environ["XFORMERS_DISABLED"] = "1"
    torch.hub.set_dir(str(model_root / ".cache/torch/hub"))
    device = resolve_torch_device(args.device)
    text_device = resolve_torch_device(args.text_device)
    if device.type != "xpu":
        raise ValueError(f"This validation requires an XPU model device, got {device}")
    checkpoint_path = model_root / "released/HOST/model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    config = build_config(model_root, args.progress_steps)
    logger.info("Encoding real prompt on %s before loading HOST on %s", text_device, device)
    text_start = time.monotonic()
    context, context_mask = encode_prompt(args.prompt, text_device)
    text_seconds = time.monotonic() - text_start
    gc.collect()
    if text_device.type == "xpu":
        torch.xpu.empty_cache()

    torch.manual_seed(args.seed)
    torch.xpu.reset_peak_memory_stats(device)
    load_start = time.monotonic()
    logger.info("Building model without redundant DiT/backbone initialization weights")
    model = instantiate(config.model, device=str(device), model_dtype=torch.bfloat16)
    key_counts = load_released_weights(model, checkpoint_path)
    model.eval()
    torch.xpu.synchronize(device)
    load_seconds = time.monotonic() - load_start
    logger.info("HOST loaded in %.2fs; beginning infer_joint", load_seconds)
    infer_start = time.monotonic()
    with torch.inference_mode():
        result = model.infer_joint(
            prompt=None,
            input_image=torch.zeros(1, 3, 448, 224),
            num_video_frames=5,
            action_horizon=24,
            proprio=torch.zeros(1, 20),
            context=context,
            context_mask=context_mask,
            task_video=torch.zeros(3, args.task_video_frames, 448, 224),
            num_inference_steps=args.steps,
            seed=args.seed,
            test_action_with_infer_action=False,
        )
    torch.xpu.synchronize(device)
    infer_seconds = time.monotonic() - infer_start
    action, progress = result["action"], result["progress"]
    if tuple(action.shape) != (24, 22) or tuple(progress.shape) != (2,):
        raise ValueError(f"Unexpected output shapes: {action.shape}, {progress.shape}")
    if not torch.isfinite(action).all() or not torch.isfinite(progress).all():
        raise ValueError("infer_joint returned non-finite actions or progress")
    video = result["video"]
    if len(video) != 5 or any(frame.size != (224, 448) for frame in video):
        raise ValueError("infer_joint did not return five RGB frames at 224x448")

    report = {
        "status": "passed",
        "scope": "Released checkpoint + synthetic sensors; not RoboTwin qpos evaluation",
        "torch_version": torch.__version__,
        "device": str(device),
        "device_name": torch.xpu.get_device_name(device),
        "text_device": str(text_device),
        "checkpoint": str(checkpoint_path),
        "strict_checkpoint_keys": key_counts,
        "seed": args.seed,
        "steps": args.steps,
        "progress_steps": args.progress_steps,
        "task_video_frames": args.task_video_frames,
        "action_shape": list(action.shape),
        "progress_shape": list(progress.shape),
        "video_frames": len(video),
        "text_seconds": text_seconds,
        "load_seconds": load_seconds,
        "infer_seconds": infer_seconds,
        "peak_allocated_gib": torch.xpu.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.xpu.max_memory_reserved(device) / 2**30,
        "model_config": OmegaConf.to_container(config.model, resolve=True),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"action": action, "progress": progress}, args.output_dir / "outputs.pt")
    for index, frame in enumerate(video):
        frame.save(args.output_dir / f"predicted_{index:02d}.png")
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "PASS: action=%s progress=%s infer=%.2fs peak=%.2f GiB; report=%s",
        tuple(action.shape), tuple(progress.shape), infer_seconds,
        report["peak_allocated_gib"], report_path,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
