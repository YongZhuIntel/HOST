"""Encode HOST instruction.pt files and validate converted RoboTwin data end to end."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

from prepare_robotwin_xpu_data import DATASET, TRAIN_TASKS, write_json
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator
from self_grounded_prediction.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from self_grounded_prediction.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from self_grounded_prediction.utils.pytorch_utils import resolve_torch_device

logger = logging.getLogger(__name__)


def episode_paths(root: Path, split: str) -> list[Path]:
    return [Path(path) for path in json.loads(
        (root / split / f"{DATASET}_video_paths.json").read_text()
    )]


@torch.inference_mode()
def encode_instructions(root: Path, model_root: Path, device: torch.device) -> None:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(model_root / "diffsynth")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["HF_HOME"] = str(model_root / ".cache/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    groups = {}
    for path in episode_paths(root, "train") + episode_paths(root, "val"):
        prompt = (path / "instruction.txt").read_text().strip()
        if not prompt:
            raise ValueError(f"Empty instruction: {path}")
        groups.setdefault(prompt, []).append(path)
    _, text_config, _, tokenizer_config = _resolve_configs(
        "Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B"
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    encoder = _load_registered_model(
        text_config.path, "wan_video_text_encoder", torch.bfloat16, str(device)
    ).eval()
    tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=512, clean="whitespace")
    for index, (prompt, paths) in enumerate(groups.items()):
        ids, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
        mask = mask.to(device=device, dtype=torch.bool)
        context = encoder(ids.to(device), mask).masked_fill(~mask.unsqueeze(-1), 0)
        if not mask.any() or not torch.isfinite(context).all():
            raise ValueError(f"Invalid T5 embedding for {paths[0]}")
        context, mask = context[0].cpu(), mask[0].cpu()
        length = int(mask.sum())
        payload = {"context": context[:length], "mask": mask[:length]}
        for path in paths:
            temporary = path / "instruction.pt.tmp"
            torch.save(payload, temporary)
            temporary.replace(path / "instruction.pt")
        logger.info("Encoded prompt %d/%d (%d episodes)", index + 1, len(groups), len(paths))
    del encoder
    gc.collect()
    if device.type == "xpu":
        torch.xpu.empty_cache()
    manifest_path = root / "preparation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["text_embeddings"] = {
        "encoder": "WanVideoTextEncoder", "unique_prompts": len(groups),
        "prompt_policy": "first seen instruction, verbatim", "dtype": "bfloat16",
    }
    write_json(manifest_path, manifest)


def validate(root: Path, all_samples: bool) -> dict:
    config = OmegaConf.load(root / "data_config.yaml")
    paths_by_split = {split: episode_paths(root, split) for split in ("train", "val")}
    if set(paths_by_split["train"]) & set(paths_by_split["val"]):
        raise ValueError("Train/validation episode overlap")
    lengths = []
    train_qpos = []
    for split, paths in paths_by_split.items():
        allowed = set(paths)
        for path in paths:
            if path.parent.name not in TRAIN_TASKS:
                raise ValueError(f"Unexpected/held-out task: {path}")
            data = json.loads((path / f"{path.name}.json").read_text())["data"]
            qpos = np.asarray([
                row["left_arm"] + [row["left_gripper"]] + row["right_arm"] + [row["right_gripper"]]
                for row in data
            ])
            if qpos.shape != (len(data), 14) or not np.isfinite(qpos).all():
                raise ValueError(f"Invalid converted qpos: {path}")
            if split == "train":
                train_qpos.append(qpos)
            n = len(data)
            lengths.append(n)
            progress = json.loads((path / "info_dtw.json").read_text())
            aligned = progress["aligned_progress"]
            values = np.asarray([aligned[str(i)] for i in range(n)])
            if not np.isfinite(values).all() or np.any(np.diff(values) < 0) or values[0] != 0 or values[-1] != 1:
                raise ValueError(f"Invalid progress: {path}")
            reference = Path(progress["ref_path"])
            if reference not in paths_by_split["train"] or reference.parent.name != path.parent.name:
                raise ValueError(f"Reference leakage/task mismatch: {path}")
            peers = [Path(peer) for peer in json.loads((path / "task_paths.json").read_text())["same"]]
            if not peers or any(peer == path or peer not in allowed or peer.parent != path.parent for peer in peers):
                raise ValueError(f"Task-peer leakage: {path}")
            for view in ("head_camera", "wrist_camera"):
                if len(list((path / view).glob("*.jpg"))) != n:
                    raise ValueError(f"Image count mismatch: {path}/{view}")
            embedding = torch.load(path / "instruction.pt", map_location="cpu", weights_only=True)
            if (
                embedding["context"].ndim != 2 or embedding["context"].shape[-1] != 4096
                or embedding["mask"].shape != embedding["context"].shape[:1]
                or embedding["mask"].dtype != torch.bool or not embedding["mask"].any()
                or not torch.isfinite(embedding["context"]).all()
            ):
                raise ValueError(f"Invalid real T5 cache: {path}")
    combined = np.concatenate(train_qpos)
    mapping = json.loads((root / "mappings" / f"{DATASET}_joint_action_mapping.json").read_text())
    statistics = mapping[str(root)]["norm_min_delta"]
    keys = mapping[str(root)]["joint_keys"]
    stored_min = np.concatenate([statistics[key]["min"] for key in keys])
    stored_delta = np.concatenate([statistics[key]["delta"] for key in keys])
    if not np.array_equal(stored_min, combined.min(axis=0)) or not np.array_equal(
        stored_delta, np.maximum(combined.max(axis=0) - combined.min(axis=0), 1e-6)
    ):
        raise ValueError("Normalization does not match training-only qpos statistics")
    sample_reports = []
    torch.manual_seed(42)
    import random
    random.seed(42)
    np.random.seed(42)
    for split, paths in paths_by_split.items():
        dataset = instantiate(config.data[split])
        indices = range(len(paths)) if all_samples else [
            next(i for i, path in enumerate(paths) if path.parent.name == task) for task in TRAIN_TASKS
        ]
        for index in indices:
            sample = dataset._get_single_item(index)
            if (
                sample["action"].shape != (24, 22) or sample["proprio"].shape != (1, 20)
                or sample["task_video_dropped"]
                or not torch.isfinite(sample["action"]).all()
                or not torch.isfinite(sample["proprio"]).all()
                or not torch.equal(sample["action_dim_mask"], torch.tensor([True] * 14 + [False] * 6 + [True] * 2))
                or torch.count_nonzero(sample["action"][:, 14:20])
                or torch.count_nonzero(sample["proprio"][:, 14:])
            ):
                raise ValueError(f"Bad padded training sample: {paths[index]}")
            batch = CustomCollator(512)([sample])
            if batch["action_dim_mask"].shape != (1, 22) or batch["video"].shape[:3] != (1, 3, 5):
                raise ValueError(f"Bad collated sample: {paths[index]}")
            sample_reports.append({
                "split": split, "path": str(paths[index]),
                "action": list(batch["action"].shape), "proprio": list(batch["proprio"].shape),
                "video": list(batch["video"].shape), "task_video": list(batch["task_video"].shape),
                "context": list(batch["context"].shape),
            })
    report = {
        "status": "passed", "episodes": sum(map(len, paths_by_split.values())),
        "train": len(paths_by_split["train"]), "val": len(paths_by_split["val"]),
        "minimum_frames": min(lengths), "loaded_samples": len(sample_reports),
        "data_config_sha256": hashlib.sha256((root / "data_config.yaml").read_bytes()).hexdigest(),
        "samples": sample_reports,
    }
    write_json(root / "data_validation_report.json", report)
    logger.info("Data validation passed: %d episodes, %d loaded samples", report["episodes"], len(sample_reports))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--encode-text", action="store_true")
    parser.add_argument("--all-samples", action="store_true", help="Load all episodes, not just each task/split")
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    if args.encode_text:
        encode_instructions(args.data_dir, args.model_root, resolve_torch_device(args.text_device))
    validate(args.data_dir, args.all_samples)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
