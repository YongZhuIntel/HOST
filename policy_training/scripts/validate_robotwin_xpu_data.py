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


def validate(root: Path, all_samples: bool, *, recovery_base: Path | None = None) -> dict:
    config = OmegaConf.load(root / "data_config.yaml")
    paths_by_split = {split: episode_paths(root, split) for split in ("train", "val")}
    if set(paths_by_split["train"]) & set(paths_by_split["val"]):
        raise ValueError("Train/validation episode overlap")
    if any(len(paths) != len(set(paths)) for paths in paths_by_split.values()):
        raise ValueError("Duplicate episode paths")
    original_train = paths_by_split["train"]
    recovery_paths = set()
    joint_file = f"{DATASET}_joint_action_mapping.json"
    mapping = json.loads((root / "mappings" / joint_file).read_text())
    if recovery_base is not None:
        original_train = episode_paths(recovery_base, "train")
        if (paths_by_split["train"][:len(original_train)] != original_train
                or paths_by_split["val"] != episode_paths(recovery_base, "val")):
            raise ValueError("Recovery dataset must preserve original train and validation lists")
        recovery_paths = set(paths_by_split["train"][len(original_train):])
        base_mapping = json.loads((recovery_base / "mappings" / joint_file).read_text())
        if not recovery_paths or mapping != {str(root): base_mapping[str(recovery_base)]}:
            raise ValueError("Recovery dataset must preserve the entire original normalization entry")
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
            partial = path in recovery_paths
            partial_marker = path / "partial_segment.json"
            is_partial_segment = partial_marker.is_file()
            if is_partial_segment and (not partial or json.loads(partial_marker.read_text()) != {
                "kind": "recovery_partial_v1"
            }):
                raise ValueError(f"Invalid partial recovery marker: {path}")
            if split == "train" and not partial:
                train_qpos.append(qpos)
            n = len(data)
            lengths.append(n)
            progress = json.loads((path / "info_dtw.json").read_text())
            aligned = progress["aligned_progress"]
            values = np.asarray([aligned[str(i)] for i in range(n)])
            start = 0.0
            expected_progress = None
            if partial:
                if path.parent != root / "train" / "lift_pot":
                    raise ValueError(f"Recovery data must be train-only lift_pot: {path}")
                metadata = json.loads((path / "source.json").read_text())
                if "expert_frames" in metadata and not is_partial_segment:
                    raise ValueError(f"Partial recovery is missing its segment marker: {path}")
                source = Path(metadata["source_episode"])
                if source not in original_train or source.parent.name != "lift_pot":
                    raise ValueError(f"Invalid recovery source: {path}")
                source_info = json.loads((source / "info_dtw.json").read_text())
                start = source_info["aligned_progress"][str(metadata["target_frame"])]
                if not 0 < start < 1 or progress["ref_path"] != source_info["ref_path"]:
                    raise ValueError(f"Invalid recovery phase/reference: {path}")
                if is_partial_segment:
                    frames = np.asarray(metadata["expert_frames"])
                    boundary = metadata["suffix_start"]
                    source_rows = json.loads((source / f"{source.name}.json").read_text())["data"]
                    if (frames.shape != (n,) or not np.issubdtype(frames.dtype, np.integer)
                            or not isinstance(boundary, int) or not 2 <= boundary < n
                            or not 24 <= n - boundary <= 48
                            or np.any(frames[:boundary] != metadata["target_frame"])
                            or not np.array_equal(
                                frames[boundary:],
                                np.arange(metadata["target_frame"] + 1,
                                          metadata["target_frame"] + 1 + n - boundary))
                            or frames[-1] >= len(source_rows)):
                        raise ValueError(f"Invalid partial recovery source frames: {path}")
                    source_values = source_info["aligned_progress"]
                    expected_progress = np.asarray([source_values[str(i)] for i in frames])
                    source_qpos = np.asarray([
                        row["left_arm"] + [row["left_gripper"]] + row["right_arm"] + [row["right_gripper"]]
                        for row in source_rows
                    ])
                    if not np.allclose(qpos[boundary:], source_qpos[frames[boundary:]], rtol=0, atol=1e-6):
                        raise ValueError(f"Partial recovery suffix differs from expert targets: {path}")
                for name in ("instruction.txt", "instruction.pt"):
                    if (path / name).read_bytes() != (source / name).read_bytes():
                        raise ValueError(f"Recovery instruction cache differs from source: {path}")
            if (not np.isfinite(values).all() or np.any(np.diff(values) < 0) or values[0] != start
                    or (expected_progress is None and values[-1] != 1)
                    or (expected_progress is not None and not np.array_equal(values, expected_progress))):
                raise ValueError(f"Invalid progress: {path}")
            reference = Path(progress["ref_path"])
            if reference not in paths_by_split["train"] or reference.parent.name != path.parent.name:
                raise ValueError(f"Reference leakage/task mismatch: {path}")
            peers = [Path(peer) for peer in json.loads((path / "task_paths.json").read_text())["same"]]
            peer_group = set(original_train) - recovery_paths if partial else allowed
            if not peers or any(
                peer == path or peer not in peer_group or
                (peer.parent.name != "lift_pot" if partial else peer.parent != path.parent)
                for peer in peers
            ):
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
        if split == "train" and recovery_paths:
            config.data.train.sample_episode_tail = True
        dataset = instantiate(config.data[split])
        indices = range(len(paths)) if all_samples else [
            next(i for i, path in enumerate(paths) if path.parent.name == task) for task in TRAIN_TASKS
        ] + [i for i, path in enumerate(paths) if path in recovery_paths]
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
    if recovery_base is not None:
        report["recovery_base"] = str(recovery_base)
        report["recovery_episodes"] = len(recovery_paths)
        report["mapping_sha256"] = hashlib.sha256((root / "mappings" / joint_file).read_bytes()).hexdigest()
        report["train_list_sha256"] = hashlib.sha256(Path(config.data.train.data_path).read_bytes()).hexdigest()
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
    parser.add_argument("--recovery-base", type=Path)
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    if args.encode_text:
        if args.recovery_base:
            parser.error("Do not encode text through recovery lists; they reference original episodes")
        encode_instructions(args.data_dir, args.model_root, resolve_torch_device(args.text_device))
    validate(args.data_dir, args.all_samples,
             recovery_base=args.recovery_base.resolve(strict=True) if args.recovery_base else None)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
