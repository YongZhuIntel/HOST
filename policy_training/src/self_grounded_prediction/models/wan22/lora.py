"""Low-rank adapters for the DiT experts' blocks, applied as forward hooks.

Adapters are kept outside the model, so the model's parameters, state_dict and checkpoint
format are unchanged and base weights stay exactly as loaded. The low-rank update is added
to each target layer's output instead of being merged into the bf16 weights, where updates
smaller than the weight's rounding step (~1e-4 at |w| ~ 0.02) would be lost.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Linear layers inside each expert block (self, text-cross and task-video-cross attention
# projections and both FFN layers). Action and video experts share the DiTBlock layout.
DEFAULT_TARGETS = (
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
    "task_video_cross_attn.q", "task_video_cross_attn.k",
    "task_video_cross_attn.v", "task_video_cross_attn.o",
    "ffn.0", "ffn.2",
)


class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float):
        super().__init__()
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale


# Config key (and `<key>.pt` file next to the weights) -> model attribute holding the expert.
LORA_EXPERTS = {"action_lora": "action_expert", "video_lora": "video_expert"}


class BlockLoRA(nn.Module):
    """Adapters for `blocks.<i>.<target>` linears of an expert, keyed by module path."""

    DEFAULT_TARGETS = DEFAULT_TARGETS

    def __init__(self, expert: nn.Module, rank: int, alpha: float, targets=DEFAULT_TARGETS):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError("LoRA rank must be >= 1 and alpha > 0")
        self.config = {"rank": int(rank), "alpha": float(alpha), "targets": list(targets)}
        self.adapters = nn.ModuleDict()
        self._modules_by_key = {}
        for index, block in enumerate(expert.blocks):
            for target in targets:
                try:
                    module = block.get_submodule(target)
                except AttributeError:  # e.g. blocks without task-video cross-attention
                    continue
                if not isinstance(module, nn.Linear):
                    raise TypeError(f"LoRA target blocks.{index}.{target} is not nn.Linear")
                key = f"blocks.{index}.{target}".replace(".", "__")
                self.adapters[key] = LoRAAdapter(module.in_features, module.out_features, rank, alpha)
                self._modules_by_key[key] = module
        if not self.adapters:
            raise ValueError(f"No LoRA targets found for {targets}")
        self._handles = []

    def attach(self) -> "BlockLoRA":
        if self._handles:
            raise RuntimeError("LoRA adapters are already attached")
        for key, module in self._modules_by_key.items():
            adapter = self.adapters[key]
            self._handles.append(module.register_forward_hook(
                lambda _module, inputs, output, adapter=adapter: output + adapter.delta(inputs[0])
            ))
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def save(self, path: Path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, expert: nn.Module, path: Path, device=None) -> "BlockLoRA":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        config = payload["config"]
        lora = cls(expert, config["rank"], config["alpha"], config["targets"])
        lora.load_state_dict(payload["state_dict"], strict=True)
        return lora.to(device) if device is not None else lora
