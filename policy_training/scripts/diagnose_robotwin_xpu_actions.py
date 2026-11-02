"""Trace fixed RoboTwin forward passes without optimizer updates."""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import json
import logging
import os
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from hydra.utils import instantiate

from train_robotwin_xpu_stage1 import build_training_config
from validate_robotwin_xpu import load_released_weights
from prepare_robotwin_xpu_data import write_json
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator
from self_grounded_prediction.trainer import Wan22Trainer
from train_robotwin_xpu_stage1 import initialize_qpos_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_prepared"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Compare precision/backends on a saved case")
    parser.add_argument("--neutral-qpos-encoder", action="store_true",
                        help="Diagnostic ablation: zero proprio weights, retain bias and real qpos")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    random.seed(42)
    torch.manual_seed(42)
    options = SimpleNamespace(
        **vars(args), device="xpu:0", learning_rate=1e-5, max_steps=4,
        gradient_accumulation_steps=1, activation_offload=True, seed=42,
        qpos_encoder_init="neutral" if args.neutral_qpos_encoder else "released", max_action_loss=1e4,
    )
    config = build_training_config(options)
    dataset = instantiate(config.data.train)
    model = instantiate(config.model, device="xpu:0", model_dtype=torch.bfloat16)
    load_released_weights(model, root / "released/HOST/model.pt")
    Wan22Trainer._apply_stage_train_mode(model, 1)
    initialize_qpos_encoder(model, options.qpos_encoder_init, resuming=False)
    from omegaconf import OmegaConf
    OmegaConf.save(config, args.output_dir / "config.yaml")
    order = list(range(len(dataset)))
    random.shuffle(order)
    traces = []
    current = []

    def stats(tensor):
        return {
            "absmax": tensor.detach().abs().amax().item(),
            "rms": tensor.detach().float().square().mean().sqrt().item(),
            "shape": list(tensor.shape), "dtype": str(tensor.dtype),
        }

    def hook(name):
        def capture(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            record = {"name": name, "input": stats(inputs[0]), "output": stats(tensor)}
            if "cross_attn" in name:
                record["context"] = stats(inputs[1])
            current.append(record)
        return capture

    handles = []
    for expert_name, expert in (("action", model.action_expert), ("video", model.video_expert)):
        for name, module in expert.named_modules():
            if name in ("head", "time_embedding", "time_projection", "action_encoder", "text_embedding") or (
                name.startswith("blocks.") and len(name.split(".")) == 3
                and name.split(".")[-1] in ("self_attn", "cross_attn", "task_video_cross_attn", "ffn", "norm1", "norm2")
            ):
                handles.append(module.register_forward_hook(hook(expert_name + "." + name)))
    if args.replay:
        case = torch.load(args.replay, weights_only=True)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        comparisons = []
        original_proprio_weight = model.proprio_encoder.weight.detach().clone()
        for name, autocast, training, math_attention in (
            ("autocast_train", True, True, False),
            ("no_autocast_train", False, True, False),
            ("autocast_eval", True, False, False),
            ("math_sdpa_train", True, True, True),
            ("no_clean_progress_noise", True, True, False),
            ("no_noisy_group", True, True, False),
            ("zero_proprio", True, True, False),
            ("zero_text", True, True, False),
            ("zero_rgb", True, True, False),
            ("neutral_qpos_encoder", True, True, False),
            ("scaled_proprio", True, True, False),
        ):
            model.train(training)
            model.noise_clean_progress_token = name != "no_clean_progress_noise"
            model.use_noisy_progress_group = name != "no_noisy_group"
            with torch.no_grad():
                model.proprio_encoder.weight.copy_(original_proprio_weight)
                if name == "neutral_qpos_encoder":
                    model.proprio_encoder.weight.zero_()
            sample = copy.copy(case["sample"])
            if name == "zero_proprio":
                sample["proprio"] = torch.zeros_like(sample["proprio"])
            if name == "scaled_proprio":
                sample["proprio"] = sample["proprio"] * 0.1
            if name == "zero_text":
                sample["context"] = torch.zeros_like(sample["context"])
            if name == "zero_rgb":
                sample["video"] = torch.zeros_like(sample["video"])
                sample["task_video"] = torch.zeros_like(sample["task_video"])
            torch.set_rng_state(case["torch_rng"])
            torch.xpu.set_rng_state(case["xpu_rng"], "xpu:0")
            current = []
            backend = sdpa_kernel(SDPBackend.MATH) if math_attention else nullcontext()
            with torch.no_grad(), backend, torch.autocast("xpu", dtype=torch.bfloat16, enabled=autocast):
                loss, details = model.training_loss(sample)
            result = {"variant": name, "loss": loss.item(), "trace": current}
            comparisons.append(result)
            write_json(args.output_dir / "comparisons.json", comparisons)
            print("REPLAY", name, loss.item(), flush=True)
        return
    with torch.no_grad():
        for position, index in enumerate(order[:4]):
            current = []
            batch = CustomCollator(512)([dataset._get_single_item(index)])
            torch.save({
                "sample": batch, "torch_rng": torch.get_rng_state(),
                "xpu_rng": torch.xpu.get_rng_state("xpu:0"),
            }, args.output_dir / f"case_{position}.pt")
            with torch.autocast("xpu", dtype=torch.bfloat16):
                loss, details = model.training_loss(batch)
            traces.append({"index": index, "loss": loss.item(), "metrics": details, "trace": current})
            # Attention metrics use NaN sentinels; keep only finite loss metrics in JSON.
            traces[-1]["metrics"] = {key: value for key, value in details.items() if key.startswith("loss_")}
            write_json(args.output_dir / "trace.json", traces)
            print("CASE", position, "index", index, "loss", loss.item(), flush=True)
            for record in current:
                if record["output"]["absmax"] > 100:
                    print(json.dumps(record), flush=True)
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
