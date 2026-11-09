"""Replay a guarded Stage 1 loss spike (spike_case_*.pt) and locate where activations explode.

Rebuilds the model at the spike step (released weights + saved trainable tensors + LoRAs),
then runs the same sample with the same RNG under several variants: as trained, all LoRAs
off, each expert's LoRA off, and each LoRA target group off. For every variant it records
the action loss and per-layer output magnitudes of both experts. --diagnose-amplification
instead runs input/attention/backend ablations and saves complete activation traces.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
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
from self_grounded_prediction.models.wan22.lora import LORA_EXPERTS, BlockLoRA
from self_grounded_prediction.models.wan22.wan_video_dit import CrossAttention
from self_grounded_prediction.trainer import Wan22Trainer

logger = logging.getLogger(__name__)
LORA_GROUPS = ("self_attn", "cross_attn", "task_video_cross_attn", "ffn")


def lora_group(key: str) -> str:
    # Keys look like blocks__<i>__<group>__<layer>.
    return key.split("__")[2]


def replay_attention_fp32(path: Path) -> dict:
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    module = CrossAttention(
        snapshot["hidden_dim"], snapshot["attn_head_dim"], snapshot["num_heads"],
        eps=snapshot["eps"], gate_mode=snapshot["gate_mode"],
    ).float()
    module.load_state_dict(snapshot["state_dict"], strict=True)
    inputs = [value.float() for value in snapshot["inputs"]]
    kwargs = {
        key: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for key, value in snapshot["kwargs"].items()
    }
    kwargs["return_weights"] = True
    with torch.no_grad():
        output, weights = module(*inputs, **kwargs)
        mask = kwargs["ctx_mask"].clone()
        mask[..., 0] = False
        without_progress, _ = module(*inputs, **{**kwargs, "ctx_mask": mask})
        b, query, _ = torch.unravel_index(output.abs().argmax(), output.shape)
        values = module.v(inputs[1])
    return {
        "snapshot": path.name,
        "xpu_bf16_absmax": snapshot["output"].abs().amax().item(),
        "cpu_fp32_absmax": output.abs().amax().item(),
        "cpu_fp32_progress_key_off_absmax": without_progress.abs().amax().item(),
        "max_absolute_difference": (output - snapshot["output"].float()).abs().amax().item(),
        "offending_query_index": query.item(),
        "offending_query_progress_attention_by_head": weights[b, :, query, 0].tolist(),
        "v_progress_absmax": values[:, :1].abs().amax().item(),
        "v_task_absmax": values[:, 1:].abs().amax().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="spike_case_step<N>_<k>.pt written by training")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--diagnose-amplification", action="store_true",
                        help="Fixed-state input/attention/backend ablations with full activation traces")
    parser.add_argument("--video-progress-keys", choices=["legacy", "mask"],
                        help="Explicitly override the saved model's video progress K/V policy")
    parser.add_argument("--check-gradients", action="store_true",
                        help="Backward on as_trained with CPU activation offload; no optimizer update")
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
    if args.video_progress_keys is not None:
        config.model.video_progress_keys = args.video_progress_keys
        logger.warning("Explicit replay policy override: video_progress_keys=%s", args.video_progress_keys)
    model = instantiate(config.model, device=args.device, model_dtype=torch.bfloat16)
    load_released_weights(model, root / "released/HOST/model.pt")
    parameters = dict(model.named_parameters())
    missing = set(case["trainable"]) - set(parameters)
    if missing:
        raise KeyError(f"Saved trainable tensors not in model: {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, value in case["trainable"].items():
            parameters[name].copy_(value)

    loras = {}
    for lora_name, saved in case["loras"].items():
        lora_config = saved["config"]
        lora = BlockLoRA(getattr(model, LORA_EXPERTS[lora_name]), lora_config["rank"],
                         lora_config["alpha"], lora_config["targets"])
        lora.load_state_dict(saved["state_dict"], strict=True)
        loras[lora_name] = lora.to(args.device).attach()
    saved_b = {
        (lora_name, key): adapter.lora_B.detach().clone()
        for lora_name, lora in loras.items() for key, adapter in lora.adapters.items()
    }

    trace = []

    def record(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            item = {"name": name, "absmax": tensor.detach().abs().amax().item()}
            if args.diagnose_amplification:
                item["rms"] = tensor.detach().float().square().mean().sqrt().item()
                item["input_absmax"] = _inputs[0].detach().abs().amax().item()
                if name.endswith("task_video_cross_attn"):
                    item["context_absmax"] = _inputs[1].detach().abs().amax().item()
                    item["progress_context_absmax"] = _inputs[1][:, :1].detach().abs().amax().item()
                    item["task_context_absmax"] = _inputs[1][:, 1:].detach().abs().amax().item()
                    item["first_query_output_absmax"] = tensor[:, :1].detach().abs().amax().item()
                if name.endswith(".gate"):
                    item["gate_absmax"] = _inputs[1].detach().abs().amax().item()
                    item["residual_absmax"] = _inputs[2].detach().abs().amax().item()
            trace.append(item)
        return hook

    # Registered after the LoRA hooks, so recorded outputs include the adapter updates.
    handles = [
        module.register_forward_hook(record(f"{prefix}.{name}"))
        for prefix, expert in (("action", model.action_expert), ("video", model.video_expert))
        for name, module in expert.named_modules()
        if isinstance(module, torch.nn.Linear) or name == "head" or (
            args.diagnose_amplification and name.split(".")[-1] in (
                "task_video_cross_attn", "cross_attn", "gate", "norm1", "norm2", "norm3",
                "norm_task_video", "norm_q", "norm_k",
            )
        )
    ]

    # Each variant lists the (lora name, group) pairs whose adapters are switched off.
    every = {(lora_name, group) for lora_name in loras for group in LORA_GROUPS}
    variants = [("as_trained", set())]
    if loras:
        variants.append(("all_lora_off", every))
        for lora_name in loras:
            variants.append((f"{lora_name}_off", {(lora_name, group) for group in LORA_GROUPS}))
            variants += [(f"{lora_name}_{group}_off", {(lora_name, group)}) for group in LORA_GROUPS]
    results = []
    if args.diagnose_amplification:
        variants = [(name, set()) for name in (
            "as_trained", "repeat_baseline", "zero_proprio", "neutral_proprio_weight",
            "released_proprio_weight", "zero_text", "video_dynamic_attention_off",
            "action_dynamic_attention_off", "no_autocast", "math_sdpa",
            "video_progress_key_off", "normalized_video_dynamic_context",
            "video_progress_key_off_layer0", "video_progress_key_off_layer7",
        )]
    proprio_weight = model.proprio_encoder.weight.detach().clone()
    released_proprio = None
    if args.diagnose_amplification:
        released = torch.load(root / "released/HOST/model.pt", map_location="cpu", mmap=True, weights_only=True)
        released_proprio = released["proprio_encoder"]["weight"].to(args.device)
        del released
    model.train(True)
    if args.check_gradients:
        Wan22Trainer._apply_stage_train_mode(model, 1)
    gradient_report = None
    for name, disabled in variants:
        ablation_handles = []
        sample = copy.copy(case["sample"])
        with torch.no_grad():
            model.proprio_encoder.weight.copy_(proprio_weight)
            if name == "neutral_proprio_weight":
                model.proprio_encoder.weight.zero_()
            elif name == "released_proprio_weight":
                model.proprio_encoder.weight.copy_(released_proprio)
        if name == "zero_proprio":
            sample["proprio"] = torch.zeros_like(sample["proprio"])
        if name == "zero_text":
            sample["context"] = torch.zeros_like(sample["context"])
        if name in ("video_dynamic_attention_off", "action_dynamic_attention_off"):
            expert = model.video_expert if name.startswith("video") else model.action_expert
            def disable_attention(_module, _inputs, output):
                return torch.zeros_like(output[0]), output[1]
            ablation_handles = [
                block.task_video_cross_attn.register_forward_hook(disable_attention)
                for block in expert.blocks if block.task_video_cross_attn is not None
            ]
        if name.startswith("video_progress_key_off") or name == "normalized_video_dynamic_context":
            def alter_video_context(_module, inputs, kwargs):
                inputs = list(inputs)
                if name == "normalized_video_dynamic_context":
                    inputs[1] = torch.nn.functional.layer_norm(
                        inputs[1].float(), (inputs[1].shape[-1],)
                    ).to(inputs[1].dtype)
                else:
                    mask = kwargs["ctx_mask"].clone()
                    mask[..., 0] = False
                    kwargs = {**kwargs, "ctx_mask": mask}
                return tuple(inputs), kwargs
            ablation_handles = [
                block.task_video_cross_attn.register_forward_pre_hook(alter_video_context, with_kwargs=True)
                for index, block in enumerate(model.video_expert.blocks)
                if block.task_video_cross_attn is not None and (
                    "_layer" not in name or index == int(name.rsplit("layer", 1)[1])
                )
            ]
        if args.diagnose_amplification and name == "as_trained" and "video_lora" not in loras:
            def capture_layer(index):
                def save_attention_layer(module, inputs, kwargs, output):
                    torch.save({
                        "state_dict": {key: value.detach().cpu() for key, value in module.state_dict().items()},
                        "inputs": [value.detach().cpu() for value in inputs],
                        "kwargs": {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                                   for key, value in kwargs.items()},
                        "output": output[0].detach().cpu(),
                        "hidden_dim": module.hidden_dim, "num_heads": module.num_heads,
                        "attn_head_dim": module.attn_head_dim, "gate_mode": module.gate_mode,
                        "eps": module.norm_q.eps,
                    }, args.output_dir / f"video_cross_attention_layer{index}.pt")
                return save_attention_layer
            ablation_handles.extend(
                model.video_expert.blocks[index].task_video_cross_attn.register_forward_hook(
                    capture_layer(index), with_kwargs=True
                )
                for index in (0, 7, 10)
            )
        with torch.no_grad():
            for lora_name, lora in loras.items():
                for key, adapter in lora.adapters.items():
                    adapter.lora_B.copy_(saved_b[(lora_name, key)])
                    if (lora_name, lora_group(key)) in disabled:
                        adapter.lora_B.zero_()
        torch.set_rng_state(case["torch_rng"])
        torch.xpu.set_rng_state(case["xpu_rng"], args.device)
        trace = []
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backend = sdpa_kernel(SDPBackend.MATH) if name == "math_sdpa" else nullcontext()
        try:
            check_gradients = args.check_gradients and name == "as_trained"
            offload = torch.autograd.graph.save_on_cpu(
                pin_memory=False, device_type="xpu"
            ) if check_gradients else nullcontext()
            with torch.enable_grad() if check_gradients else torch.no_grad():
                with offload:
                    with backend, torch.autocast("xpu", dtype=torch.bfloat16, enabled=name != "no_autocast"):
                        loss, details = model.training_loss(sample)
                    if check_gradients:
                        if not torch.isfinite(loss) or float(details["loss_action"]) > config.max_action_loss:
                            raise FloatingPointError("Unsafe action loss during feedback gradient validation")
                        loss.backward()
                        trainable = dict(model.named_parameters())
                        for lora_name, lora in loras.items():
                            trainable.update({f"{lora_name}.{key}": value for key, value in lora.named_parameters()})
                        for key, parameter in trainable.items():
                            if parameter.requires_grad and (
                                parameter.grad is None or not torch.isfinite(parameter.grad).all()
                            ):
                                raise FloatingPointError(f"Missing/non-finite gradient: {key}")
                        proprio = model.proprio_encoder.weight.grad
                        if proprio is None or proprio.abs().amax().item() == 0:
                            raise FloatingPointError("No nonzero qpos gradient")
                        gradient_report = {
                            "status": "passed", "all_trainable_gradients_finite": True,
                            "proprio_grad_absmax": proprio.abs().amax().item(),
                            "optimizer_updated": False,
                        }
                        model.zero_grad(set_to_none=True)
                        for lora in loras.values():
                            lora.zero_grad(set_to_none=True)
        finally:
            for handle in ablation_handles:
                handle.remove()
        layers = sorted(trace, key=lambda item: item["absmax"], reverse=True)
        first_large = next((item for item in trace if item["absmax"] > 1e3), None)
        results.append({
            "variant": name, "loss": loss.item(),
            "loss_action": float(details["loss_action"]),
            "first_layer_absmax_over_1e3": first_large,
            "largest_layers": layers[:10],
        })
        del loss
        if args.diagnose_amplification:
            write_json(args.output_dir / f"{name}_trace.json", trace)
        write_json(args.output_dir / "replay.json", {
            "case_step": case["step"], "case_action_loss": case["action_loss"], "variants": results,
            "video_progress_keys": model.mot.video_progress_keys,
            "gradient_check": gradient_report,
            "trace_notes": {
                "attention_off": "Attention hooks record pre-ablation output; downstream receives zeros.",
                "no_autocast": "Weights remain bf16; this is not a full FP32-model test.",
                "first_query_output": "Only the video expert's first query is a progress token.",
            } if args.diagnose_amplification else None,
        })
        logger.info("%-40s loss_action=%.4g first>1e3=%s", name, results[-1]["loss_action"],
                    json.dumps(first_large))
    for handle in handles:
        handle.remove()
    if args.diagnose_amplification:
        if "video_lora" in loras:
            logger.warning("CPU FP32 layer replay skipped: snapshots would omit video LoRA hooks.")
        else:
            write_json(args.output_dir / "attention_cpu_fp32.json", [
                replay_attention_fp32(args.output_dir / f"video_cross_attention_layer{index}.pt")
                for index in (0, 7, 10)
            ])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
