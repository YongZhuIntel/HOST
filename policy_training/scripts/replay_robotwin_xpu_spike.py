"""Replay a guarded Stage 1 loss spike (spike_case_*.pt) and locate where activations explode.

Rebuilds the model at the spike step (released weights + saved trainable tensors + LoRA),
then runs the same sample with the same RNG under several variants: as trained, LoRA off,
and each LoRA target group off. For every variant it records the action loss and per-layer
output magnitudes of the action expert.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from pathlib import Path

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from prepare_robotwin_xpu_data import write_json
from validate_robotwin_xpu import load_released_weights
from self_grounded_prediction.models.wan22.lora import ActionLoRA

logger = logging.getLogger(__name__)
LORA_GROUPS = ("self_attn", "cross_attn", "task_video_cross_attn", "ffn")


def lora_group(key: str) -> str:
    # Keys look like blocks__<i>__<group>__<layer>.
    return key.split("__")[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="spike_case_step<N>_<k>.pt written by training")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    torch.hub.set_dir(str(root / ".cache/torch/hub"))

    case = torch.load(args.case, map_location="cpu", weights_only=False)
    config = OmegaConf.create(case["config"])
    model = instantiate(config.model, device=args.device, model_dtype=torch.bfloat16)
    load_released_weights(model, root / "released/HOST/model.pt")
    parameters = dict(model.named_parameters())
    missing = set(case["trainable"]) - set(parameters)
    if missing:
        raise KeyError(f"Saved trainable tensors not in model: {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, value in case["trainable"].items():
            parameters[name].copy_(value)

    lora = None
    if case["lora"] is not None:
        lora_config = case["lora"]["config"]
        lora = ActionLoRA(model.action_expert, lora_config["rank"], lora_config["alpha"], lora_config["targets"])
        lora.load_state_dict(case["lora"]["state_dict"], strict=True)
        lora.to(args.device).attach()
    saved_b = None if lora is None else {key: adapter.lora_B.detach().clone() for key, adapter in lora.adapters.items()}

    trace = []

    def record(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            trace.append({"name": name, "absmax": tensor.detach().abs().amax().item()})
        return hook

    # Registered after the LoRA hooks, so recorded outputs include the adapter updates.
    handles = [
        module.register_forward_hook(record(name))
        for name, module in model.action_expert.named_modules()
        if isinstance(module, torch.nn.Linear) or name == "head"
    ]

    variants = [("as_trained", None)]
    if lora is not None:
        variants += [("lora_off", set(LORA_GROUPS))] + [(f"{group}_lora_off", {group}) for group in LORA_GROUPS]
    results = []
    model.train(True)
    for name, disabled in variants:
        if lora is not None:
            with torch.no_grad():
                for key, adapter in lora.adapters.items():
                    adapter.lora_B.copy_(saved_b[key])
                    if disabled and lora_group(key) in disabled:
                        adapter.lora_B.zero_()
        torch.set_rng_state(case["torch_rng"])
        torch.xpu.set_rng_state(case["xpu_rng"], args.device)
        trace = []
        with torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16):
            loss, details = model.training_loss(copy.copy(case["sample"]))
        layers = sorted(trace, key=lambda item: item["absmax"], reverse=True)
        first_large = next((item for item in trace if item["absmax"] > 1e3), None)
        results.append({
            "variant": name, "loss": loss.item(),
            "loss_action": float(details["loss_action"]),
            "first_layer_absmax_over_1e3": first_large,
            "largest_layers": layers[:10],
        })
        write_json(args.output_dir / "replay.json", {
            "case_step": case["step"], "case_action_loss": case["action_loss"], "variants": results,
        })
        logger.info("%-28s loss_action=%.4g first>1e3=%s", name, results[-1]["loss_action"],
                    json.dumps(first_large))
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
