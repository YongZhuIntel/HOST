"""Paired stopping, demonstration and raw-progress diagnostics; no training updates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from diagnose_robotwin_xpu_progress_special import _capture_training_sample
from evaluate_robotwin_xpu_openloop import joints_dict, load_prepared_episode
from evaluate_robotwin_xpu_scheme_b import _bootstrap_mean_interval, _episode_demo
from prepare_robotwin_xpu_data import DATASET, KEYS, VIEWS, write_json
from robotwin_motion_diagnostics import action_diagnostic, summarize_motion
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

logger = logging.getLogger(__name__)


def progress_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0}
    expected = np.asarray([row["expected"] for row in rows])
    predicted = np.asarray([row["predicted"] for row in rows])
    if (expected.shape != predicted.shape or not np.isfinite(predicted).all()
            or not np.isfinite(expected).all()):
        raise ValueError("Invalid raw progress predictions")
    result = {"count": len(rows),
              "start_mae": float(np.abs(predicted[:, 0] - expected[:, 0]).mean()),
              "end_mae": float(np.abs(predicted[:, 1] - expected[:, 1]).mean()),
              "start_bias": float((predicted[:, 0] - expected[:, 0]).mean())}
    # Raw head values use [-1,1], just like the training label; not the
    # monotonic/clamped global progress state maintained by the evaluator.
    for column, name in enumerate(("start", "end")):
        slope = intercept = None
        if len(rows) >= 2 and np.ptp(expected[:, column]) > 1e-8:
            fitted = np.polyfit(expected[:, column], predicted[:, column], 1)
            slope, intercept = map(float, fitted)
        result[f"{name}_slope"] = slope
        result[f"{name}_intercept"] = intercept
    return result


def rebase_dataset_mapping_keys(dataset, source_root: Path, target_root: Path) -> None:
    source_root, target_root = source_root.resolve(), target_root.resolve()
    if source_root == target_root:
        return
    for attribute in ("_cam_mapping_cache", "_joint_action_mapping_cache"):
        cache = getattr(dataset, attribute)[DATASET]
        aliases = {}
        for key, value in cache.items():
            path = Path(key)
            if path.is_relative_to(source_root):
                aliases[str(target_root / path.relative_to(source_root))] = value
        if not aliases:
            raise ValueError(f"No {attribute} entries under source root {source_root}")
        for key, value in aliases.items():
            if key in cache and cache[key] != value:
                raise ValueError(f"Conflicting mapping alias for {key}")
        cache.update(aliases)
    logger.warning("Diagnostic-only mapping key rebase %s -> %s; normalization unchanged",
                   source_root, target_root)


def summarize_rows(rows: list[dict], progress_rows: list[dict]) -> dict:
    actions = defaultdict(list)
    progress = defaultdict(list)
    for row in rows:
        for task in ("all", row["task"]):
            actions[(row["split"], task, row["mode"])].append(row)
    for row in progress_rows:
        for task in ("all", row["task"]):
            progress[(row["split"], task)].append(row)
    pairs = []
    for (split, task, mode), group in sorted(actions.items()):
        if mode != "oracle":
            continue
        zero = {(row["episode"], row["seed"], row["frame"]): row for row in
                actions[(split, task, "oracle_zero")]}
        free = {(row["episode"], row["seed"], row["frame"]): row for row in
                actions[(split, task, "free")]}
        for name in ("static", "medium", "large"):
            episode_differences = defaultdict(list)
            oracle_errors, free_errors = [], []
            for row in group:
                if row["motion_group"] != name:
                    continue
                key = (row["episode"], row["seed"], row["frame"])
                if key not in zero or key not in free:
                    raise ValueError(f"Incomplete action pair: {key}")
                episode_differences[row["episode"]].append(zero[key]["mae_model"] - row["mae_model"])
                oracle_errors.append(row["mae_model"])
                free_errors.append(free[key]["mae_model"])
            differences = [float(np.mean(values)) for values in episode_differences.values()]
            oracle_mae = float(np.mean(oracle_errors)) if oracle_errors else None
            free_mae = float(np.mean(free_errors)) if free_errors else None
            pairs.append({
                "split": split, "task": task, "motion_group": name,
                "count": len(oracle_errors), "episodes": len(differences),
                "zero_minus_oracle_episode_mean": float(np.mean(differences)) if differences else None,
                "zero_minus_oracle_episode_ci95": _bootstrap_mean_interval(differences) if len(differences) >= 2 else None,
                "free_oracle_relative_gap": abs(free_mae - oracle_mae) / oracle_mae if oracle_mae else None,
            })
    return {
        "actions": [
            {"split": split, "task": task, "mode": mode, "groups": summarize_motion(group)}
            for (split, task, mode), group in sorted(actions.items())
        ],
        "raw_progress": [
            {"split": split, "task": task,
             "groups": {name: progress_summary([row for row in group if row["motion_group"] == name])
                        for name in ("static", "medium", "large")},
             "all": progress_summary(group)}
            for (split, task), group in sorted(progress.items())
        ],
        "paired_controls": pairs,
    }


def run_actions(evaluator, paths, split: str, seeds, stream) -> list[dict]:
    rows = []
    for episode in paths:
        observed = load_prepared_episode(episode)
        qpos, frames, progress = observed
        demo_path = _episode_demo(episode)
        demo = load_prepared_episode(demo_path)
        instruction = (episode / "instruction.txt").read_text().strip()
        for seed in seeds:
            evidence = {}
            for mode in ("free", "oracle", "oracle_zero"):
                evaluator.task_window_mode = (
                    "training_dtw_predicted_frames" if mode == "free" else "training_dtw")
                evaluator.set_task_video_frames(demo[1], aligned_progress=demo[2])
                infer = evaluator.model.infer_joint
                captured = []

                def infer_with_evidence(**kwargs):
                    pair = kwargs.get("progress_override")
                    captured.append(None if pair is None else pair.detach().cpu().tolist())
                    if mode == "oracle_zero":
                        if kwargs.get("task_video") is None:
                            raise RuntimeError("Cannot zero a missing demonstration tensor")
                        kwargs["task_video"] = torch.zeros_like(kwargs["task_video"])
                    return infer(**kwargs)

                with patch.object(evaluator.model, "infer_joint", infer_with_evidence):
                    for frame in range(0, len(qpos) - 1, 24):
                        end = min(frame + 24, len(qpos) - 1)
                        estimated_start = evaluator._estimated_task_progress if mode == "free" else None
                        kwargs = {} if mode == "free" else {
                            "oracle_progress": (float(progress[frame]), float(progress[end]))}
                        prediction = evaluator.infer_real(
                            observations={view: frames[view][frame] for view in VIEWS},
                            joints=joints_dict(qpos[frame]), instruction=instruction,
                            seed=seed, num_inference_steps=1, **kwargs)
                        if len(prediction["action_raw"]) != 24:
                            raise ValueError("Expected 24 predicted actions")
                        row = action_diagnostic(prediction["action_raw"], qpos, frame)
                        pair = captured[-1]
                        indices = list(evaluator.current_video_indices)
                        if mode == "oracle":
                            evidence[frame] = (indices, pair)
                        elif mode == "oracle_zero" and evidence[frame] != (indices, pair):
                            raise RuntimeError("Oracle/zero windows or clean progress inputs differ")
                        row.update(
                            episode=str(episode), demo=str(demo_path), task=episode.parent.name,
                            split=split, seed=seed, frame=frame, mode=mode,
                            video_indices=indices, progress_override=pair,
                            true_progress=[float(progress[frame]), float(progress[end])],
                            estimated_start_progress=estimated_start,
                            estimated_end_progress=prediction.get("estimated_task_progress"),
                            predicted_local_progress=[
                                prediction["predicted_start_progress"], prediction["predicted_progress"]],
                        )
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        rows.append(row)
            logger.info("Actions split=%s episode=%s seed=%d complete", split, episode, seed)
    return rows


def run_progress(evaluator, paths, split: str, data_dir: Path, repetitions: int,
                 seed: int, stream) -> list[dict]:
    config = OmegaConf.create(OmegaConf.to_container(evaluator.config.data.train, resolve=True))
    config.data_path = str(data_dir / split / f"{DATASET}_video_paths.json")
    # Keep checkpoint normalization, including for the old step_2404 baseline.
    config.random_frame_sampling = True
    config.task_video_random_offset = True
    config.pop("fixed_samples", None)
    dataset = instantiate(config)
    source_root = Path(evaluator.config.data.train.data_path).parent.parent
    rebase_dataset_mapping_keys(dataset, source_root, data_dir)
    if len(dataset) != len(paths):
        raise ValueError("Random-sample dataset length differs from the selected split")
    collate = CustomCollator(context_len=int(config.context_len))
    allowed = set(paths)
    rows = []
    qpos_cache = {}
    for index in range(len(dataset)):
        for repetition in range(repetitions):
            sample_seed = seed + index * repetitions + repetition
            sample, captured = _capture_training_sample(dataset, index, sample_seed)
            batch = collate([sample])
            if batch is None:
                raise RuntimeError("Random progress sample was filtered by collator")
            directory = Path(batch["agent_episode_dir"][0]).resolve()
            episode = directory.parent if directory.name in VIEWS else directory
            if episode not in allowed:
                raise ValueError(f"Random sample is outside selected {split} split: {episode}")
            if episode not in qpos_cache:
                data = json.loads((episode / f"{episode.name}.json").read_text())["data"]
                qpos_cache[episode] = np.asarray([
                    np.concatenate([np.atleast_1d(row[key]) for key in KEYS]) for row in data])
            qpos = qpos_cache[episode]
            frame = int(captured["agent_frame_indices"][0])
            # A terminal-only draw has no future action target and must be visible.
            if frame + 1 >= len(qpos):
                raise ValueError(f"Terminal-only random progress sample: {episode} frame={frame}")
            group = action_diagnostic(np.repeat(qpos[frame:frame + 1], 24, axis=0), qpos, frame)["motion_group"]
            model = evaluator.model
            def tensor(key):
                return batch[key].to(device=model.device, dtype=model.torch_dtype)
            result = model.infer_joint(
                prompt=None, input_image=tensor("video")[:, :, 0],
                num_video_frames=int(batch["video"].shape[2]),
                action_horizon=evaluator.max_action_len,
                context=tensor("context"), context_mask=batch["context_mask"].to(model.device),
                proprio=tensor("proprio").squeeze(1), task_video=tensor("task_video"),
                num_inference_steps=1, seed=seed, test_action_with_infer_action=False,
                task_video_dropped=bool(batch["task_video_dropped"][0]), progress_override=None)
            row = {
                "episode": str(episode), "split": split, "task": episode.parent.name,
                "motion_group": group, "sample_seed": sample_seed, "inference_seed": seed,
                "expected": (batch["progress_gt"][0] * 2 - 1).tolist(),
                "predicted": result["progress"].detach().float().cpu().tolist(),
                "sample_metadata": captured,
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--progress-samples-per-episode", type=int, default=2)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    args = parser.parse_args()
    if (args.progress_samples_per_episode < 1 or len(args.seeds) < 2
            or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.splits)) != len(args.splits)):
        parser.error("Use positive sample count, unique splits, and at least two unique nonnegative seeds")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    splits_paths = {}
    for split in args.splits:
        paths = [Path(p).resolve() for p in json.loads(
            (args.data_dir / split / f"{DATASET}_video_paths.json").read_text())]
        expected_count = 180 if split == "train" else 20
        if (len(paths) != expected_count or len(set(paths)) != expected_count
                or any(not path.is_relative_to((args.data_dir / split).resolve()) for path in paths)):
            raise ValueError(f"Expected {expected_count} unique episodes under selected {split} split")
        splits_paths[split] = paths
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode="training_dtw_predicted_frames", task_window_anchor=3,
        task_window_initial_progress=0.0, task_window_min_advance=1)
    if evaluator.max_action_len != 24 or evaluator.frames != 2:
        raise ValueError("Stopping diagnostic requires a 24-action, two-frame checkpoint")
    evaluator.model.num_inference_steps_progress = 1
    args.output_dir.mkdir(parents=True)
    metadata = {
        "checkpoint_dir": str(args.checkpoint_dir), "data_dir": str(args.data_dir),
        "normalization_mapping_dir": evaluator.joint_action_mapping_dir,
        "normalization_low": evaluator.norm_low.tolist(),
        "normalization_high": evaluator.norm_high.tolist(),
        "checkpoint_config_sha256": hashlib.sha256(
            (args.checkpoint_dir / "config.yaml").read_bytes()).hexdigest(),
        "mapping_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in {evaluator.joint_action_mapping_dir, evaluator.cam_mapping_dir}
            for path in sorted(Path(directory).glob("*.json"))
        },
        "splits": args.splits, "seeds": args.seeds,
        "episode_counts": {split: len(paths) for split, paths in splits_paths.items()},
        "mapping_key_rebase": {
            "from": str(Path(evaluator.config.data.train.data_path).parent.parent),
            "to": str(args.data_dir.resolve()),
            "scope": "random-sample dataset caches only; original files unchanged",
        },
        "progress_samples_per_episode": args.progress_samples_per_episode,
        "action_steps": 1, "progress_steps": 1,
        "zero_demo": "zero normalized model task_video tensor; same oracle window and progress",
        "progress_units": "raw local [-1,1]; no monotonic state update",
    }
    write_json(args.output_dir / "metadata.json", metadata)
    rows, progress_rows = [], []
    with (args.output_dir / "actions.jsonl").open("x") as action_stream, (
        args.output_dir / "progress.jsonl"
    ).open("x") as progress_stream:
        for split in args.splits:
            paths = splits_paths[split]
            rows.extend(run_actions(evaluator, paths, split, args.seeds, action_stream))
            progress_rows.extend(run_progress(
                evaluator, paths, split, args.data_dir,
                args.progress_samples_per_episode, args.seeds[0], progress_stream))
    write_json(args.output_dir / "summary.json", {**metadata, **summarize_rows(rows, progress_rows)})
    logger.info("Diagnostics complete: %s", args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
