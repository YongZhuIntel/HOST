"""Compare training, seen and unseen instructions on the same expert replay states."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import zipfile

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np

from evaluate_robotwin_xpu_expert_replay import input_request
from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, chunk_metrics, joints_dict, load_prepared_episode
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from robotwin_motion_diagnostics import motion_group


def paired_inference(evaluator, observations, joints, seed, baseline, alternatives):
    """Keep the baseline's evolving window while comparing identical pre-inference windows."""
    import torch

    def infer(instruction):
        torch.manual_seed(seed)
        if torch.xpu.is_available():
            torch.xpu.manual_seed_all(seed)
        result = evaluator.infer_real(
            observations=observations, joints=joints, instruction=instruction, seed=seed,
        )
        action = np.asarray(result["action_raw"][:8], dtype=np.float32)
        if action.shape != (8, 14) or not np.isfinite(action).all():
            raise ValueError(f"Invalid action output: {action.shape}")
        return result, action

    initial_frame = evaluator.predicted_task_frame_idx
    result, baseline_action = infer(baseline)
    next_frame = evaluator.predicted_task_frame_idx
    windows = [int(index) for index in result["video_indices"]]
    comparisons = {}
    for label, instruction in alternatives.items():
        evaluator.predicted_task_frame_idx = initial_frame
        comparison, action = infer(instruction)
        if list(comparison["video_indices"]) != windows:
            raise ValueError(f"Task video window differs for {label}")
        comparisons[label] = action
    evaluator.predicted_task_frame_idx = next_frame
    return baseline_action, comparisons, windows


def summarize(rows):
    summary = {}
    for label in sorted({row["label"] for row in rows} | {"unseen_all"}):
        selected = [row for row in rows if row["label"] == label
                    or (label == "unseen_all" and row["label"].startswith("unseen_"))]
        summary[label] = {}
        for group in ("static", "medium", "large"):
            subset = [row for row in selected if row["motion_group"] == group]
            if not subset:
                continue
            summary[label][group] = {
                "count": len(subset),
                "training_mae": statistics.mean(row["training_mae"] for row in subset),
                "comparison_mae": statistics.mean(row["comparison_mae"] for row in subset),
                "mae_difference": statistics.mean(row["comparison_mae"] - row["training_mae"] for row in subset),
                "action_difference": statistics.mean(row["action_difference"] for row in subset),
                "training_offset": statistics.mean(row["training_offset"] for row in subset),
                "comparison_offset": statistics.mean(row["comparison_offset"] for row in subset),
                "fraction_worse": statistics.mean(row["comparison_mae"] > row["training_mae"] for row in subset),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--training-episode", type=int, default=0)
    parser.add_argument("--unseen-indices", type=int, nargs="+", default=[0, 33, 66])
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 8, 24, 56])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    args = parser.parse_args()
    if (args.seed < 0 or args.seed >= 2**63 or args.training_episode < 0
            or min(args.frames) < 0 or min(args.unseen_indices) < 0
            or len(set(args.frames)) != len(args.frames)
            or len(set(args.unseen_indices)) != len(args.unseen_indices)):
        parser.error("Seed, training episode, frames and unseen indices must be valid and distinct")
    manifest = json.loads((args.replay_dir / "manifest.json").read_text())
    if (Path(manifest["prepared_dir"]).resolve() != args.prepared_dir.resolve()
            or manifest["stride"] != 8 or manifest["camera_shader"] != "default"
            or manifest["camera_near"] != 0.02):
        raise ValueError("Replay manifest does not match the online raster configuration")
    train_episode = args.prepared_dir / "train" / "lift_pot" / f"episode{args.training_episode}"
    training_instruction = (train_episode / "instruction.txt").read_text().strip()
    if not training_instruction:
        raise ValueError("Training instruction is empty")
    archive_path = Path(manifest["archive"])
    episode_instructions = {}
    with zipfile.ZipFile(archive_path) as archive:
        for episode_id in manifest["episodes"]:
            episode = args.prepared_dir / "val" / "lift_pot" / f"episode{episode_id}"
            descriptions = json.loads(archive.read(
                f"aloha-agilex_clean_50/instructions/episode{episode_id}.json"
            ))
            seen = descriptions["seen"][0].strip()
            if seen != (episode / "instruction.txt").read_text().strip():
                raise ValueError(f"Prepared instruction differs from archive: {episode}")
            alternatives = {"seen_0": seen}
            for index in args.unseen_indices:
                alternatives[f"unseen_{index}"] = descriptions["unseen"][index].strip()
            if any(not value for value in alternatives.values()):
                raise ValueError(f"Empty comparison instruction: {episode}")
            episode_instructions[episode_id] = alternatives

    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(args.model_root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1",
        HF_HOME=str(args.model_root / ".cache/huggingface"),
        TORCH_HOME=str(args.model_root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    import torch
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        diffusion_steps=1, device=args.device, text_device=args.text_device,
        task_window_mode="centered_uniform",
    )
    evaluator.model.num_inference_steps_progress = 10
    rows = []
    for episode_id in manifest["episodes"]:
        episode = args.prepared_dir / "val" / "lift_pot" / f"episode{episode_id}"
        demo_path = Path(json.loads((episode / "task_paths.json").read_text())["same"][0])
        original_qpos, frames, _ = load_prepared_episode(episode)
        _, demo_frames, _ = load_prepared_episode(demo_path)
        evaluator.set_task_video_frames(demo_frames)
        with np.load(args.replay_dir / f"episode{episode_id}.npz") as replay:
            if (replay["qpos"].shape != original_qpos.shape
                    or np.max(np.abs(replay["qpos"] - original_qpos)) > 1e-4):
                raise ValueError(f"Replay qpos differs from prepared data: {episode}")
            sampled = replay["sampled_frames"].tolist()
            if not set(args.frames).issubset(sampled):
                raise ValueError(f"Requested frames are absent from replay: {episode}")
            for frame in sampled:
                if frame > max(args.frames):
                    break
                request = input_request(replay, frames, frame, "raster", training_instruction, args.seed)
                high, left, right = [
                    np.ascontiguousarray(request[key][..., ::-1]) for key in (
                        "observation.images.cam_high", "observation.images.cam_left_wrist",
                        "observation.images.cam_right_wrist",
                    )
                ]
                observations = {VIEWS[0]: high, VIEWS[1]: np.concatenate((left, right), axis=1)}
                alternatives = episode_instructions[episode_id] if frame in args.frames else {}
                base, comparisons, windows = paired_inference(
                    evaluator, observations, joints_dict(request["observation.state"]),
                    args.seed, training_instruction, alternatives,
                )
                if not comparisons:
                    continue
                qpos = replay["qpos"]
                hold24 = chunk_metrics(np.repeat(qpos[frame:frame + 1], 24, axis=0), qpos, frame)["mae_hold"]
                baseline_metrics = chunk_metrics(base, qpos, frame)
                for label, action in comparisons.items():
                    metrics = chunk_metrics(action, qpos, frame)
                    rows.append({
                        "episode": episode_id, "frame": frame, "seed": args.seed, "demo": str(demo_path),
                        "label": label, "instruction": alternatives[label], "video_indices": windows,
                        "motion_group": motion_group(hold24), "hold24": hold24,
                        "hold_mae": baseline_metrics["mae_hold"],
                        "training_mae": baseline_metrics["mae_model"], "comparison_mae": metrics["mae_model"],
                        "training_gripper_mae": baseline_metrics["gripper_mae_model"],
                        "comparison_gripper_mae": metrics["gripper_mae_model"],
                        "training_offset": float(np.abs(base[:, ARM_COLUMNS] - qpos[frame, ARM_COLUMNS]).mean()),
                        "comparison_offset": float(np.abs(action[:, ARM_COLUMNS] - qpos[frame, ARM_COLUMNS]).mean()),
                        "action_difference": float(np.abs(action[:, ARM_COLUMNS] - base[:, ARM_COLUMNS]).mean()),
                        "training_action": base.tolist(), "comparison_action": action.tolist(),
                    })
        write_json(args.output_dir / "rows.json", rows)
        logging.info("Completed episode%d: %d paired rows", episode_id, len(rows))
    write_json(args.output_dir / "summary.json", {
        "checkpoint_dir": str(args.checkpoint_dir), "replay_manifest": manifest,
        "training_episode": str(train_episode), "training_instruction": training_instruction,
        "episodes": manifest["episodes"], "frames": args.frames, "seed": args.seed,
        "unseen_indices": args.unseen_indices, "motion_groups": "24-step hold: static < .05, large >= .2",
        "task_window_mode": "centered_uniform", "diffusion_steps": 1,
        "progress_diffusion_steps": 10, "deterministic": True,
        "window_policy": "Advance using training instruction on every sampled frame; compare the same window.",
        "groups": summarize(rows),
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
