"""Strict, base-referenced checkpoints for the RoboTwin Stage 1 trainer."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch


SECTIONS = ("mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder")
FORMAT = "robotwin_stage1_trainable_v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trainable_names(model):
    return {
        section: [name for name, parameter in getattr(model, section).named_parameters()
                  if parameter.requires_grad]
        for section in SECTIONS
    }


def verify_frozen_base(model, checkpoint: Path, base: Path) -> None:
    source = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    reference = torch.load(base, map_location="cpu", mmap=True, weights_only=True)
    trainable = trainable_names(model)
    for section in SECTIONS:
        if source[section].keys() != reference[section].keys():
            raise ValueError(f"Checkpoint/base keys differ in {section}")
        for name, tensor in source[section].items():
            if name in trainable[section]:
                continue
            other = reference[section][name]
            if tensor.dtype != other.dtype or tensor.shape != other.shape or not torch.equal(tensor, other):
                raise ValueError(f"Frozen checkpoint tensor differs from base: {section}.{name}")


def save_trainable_checkpoint(model, path: Path, step: int, base: Path, digest: str) -> None:
    names = trainable_names(model)
    if not any(names.values()):
        raise ValueError("No trainable parameters to save")
    weights = {}
    for section in SECTIONS:
        parameters = dict(getattr(model, section).named_parameters())
        weights[section] = {name: parameters[name].detach().cpu() for name in names[section]}
    torch.save({"format": FORMAT, "step": step, "base": str(base.resolve()),
                "base_sha256": digest, "trainable_names": names, "trainable": weights}, path)


def load_trainable_checkpoint(model, path: Path, *, expected_names=None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"Not a supported Stage 1 trainable checkpoint: {path}")
    base = Path(payload["base"])
    if file_sha256(base) != payload["base_sha256"]:
        raise ValueError(f"Published checkpoint hash differs: {base}")
    reference = torch.load(base, map_location="cpu", mmap=True, weights_only=True)
    names = payload["trainable_names"]
    weights = payload["trainable"]
    if set(names) != set(SECTIONS) or set(weights) != set(SECTIONS):
        raise ValueError("Invalid trainable checkpoint sections")
    if expected_names is not None and names != expected_names:
        raise ValueError("Trainable checkpoint does not match the current Stage 1 freeze policy")
    for section in SECTIONS:
        module = getattr(model, section)
        parameters = dict(module.named_parameters())
        if len(names[section]) != len(set(names[section])) or set(names[section]) != set(weights[section]):
            raise ValueError(f"Invalid trainable parameter list in {section}")
        for name, tensor in weights[section].items():
            if (name not in parameters or parameters[name].shape != tensor.shape
                    or parameters[name].dtype != tensor.dtype):
                raise ValueError(f"Unknown or incompatible trainable parameter: {section}.{name}")
        module.load_state_dict(reference[section], strict=True)
        with torch.no_grad():
            for name, tensor in weights[section].items():
                parameters[name].copy_(tensor)
    return payload
