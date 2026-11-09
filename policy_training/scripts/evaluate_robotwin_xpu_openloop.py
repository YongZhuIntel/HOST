"""Open-loop RoboTwin check: compare predicted qpos chunks with expert qpos and a hold baseline.

Observations are taken from expert episodes in time order (every `max_action_len` frames)
without resetting the evaluator, so the demonstration window advances as in closed loop.
A checkpoint whose arm-joint error is not below the "hold current qpos" baseline on training
tasks has not learned usable actions and should not be evaluated in simulation yet.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time

import _ensure_project_src

_ensure_project_src.ensure()

import h5py
import numpy as np
from PIL import Image

from prepare_robotwin_xpu_data import DATASET, KEYS, TRAIN_TASKS, VIEWS, WIDTHS, resample_indices, write_json

logger = logging.getLogger(__name__)
ARM_COLUMNS = np.r_[0:6, 7:13]
GRIPPER_COLUMNS = [6, 13]


def joints_dict(qpos: np.ndarray) -> dict:
    joints, offset = {}, 0
    for key, width in zip(KEYS, WIDTHS):
        values = qpos[offset:offset + width]
        joints[key] = values.tolist() if width > 1 else float(values[0])
        offset += width
    return joints


def path_targets(qpos: np.ndarray, t: int, horizon: int, span: int) -> np.ndarray:
    """Expert chunk as built in training: `horizon` points from frame t to t+span (end-clipped)."""
    indices = np.rint(np.linspace(t, t + span, horizon)).astype(int)
    return qpos[np.minimum(indices, len(qpos) - 1)]


def best_span_mae(chunk: np.ndarray, qpos: np.ndarray, t: int, spans) -> tuple[float, int]:
    errors = [
        (float(np.abs(chunk[:, ARM_COLUMNS] - path_targets(qpos, t, len(chunk), span)[:, ARM_COLUMNS]).mean()), span)
        for span in spans
    ]
    return min(errors)


def chunk_metrics(predicted: np.ndarray, qpos: np.ndarray, t: int, spans=None) -> dict:
    """Score one predicted chunk against expert qpos[t+1 : t+1+K] (end-padded).

    With `spans`, also report a speed-invariant path error: training chunks cover a random
    span of frames, and RoboTwin executes chunks as waypoints, so only the path matters.
    Model and hold are each scored at their best-matching span.
    """
    horizon = len(predicted)
    target = qpos[t + 1:t + 1 + horizon]
    if len(target) == 0:
        raise ValueError(f"No expert frames after t={t}")
    if len(target) < horizon:
        target = np.vstack([target, np.repeat(target[-1:], horizon - len(target), axis=0)])
    hold = np.repeat(qpos[t:t + 1], horizon, axis=0)
    arm = ARM_COLUMNS
    path = {}
    if spans is not None:
        model_error, model_span = best_span_mae(predicted, qpos, t, spans)
        hold_error, _ = best_span_mae(hold, qpos, t, spans)
        path = {"path_mae_model": model_error, "path_mae_hold": hold_error, "path_span": model_span}
    return {
        **path,
        "mae_model": float(np.abs(predicted[:, arm] - target[:, arm]).mean()),
        "mae_hold": float(np.abs(hold[:, arm] - target[:, arm]).mean()),
        "pred_motion": float(np.abs(predicted[-1, arm] - qpos[t, arm]).mean()),
        "expert_motion": float(np.abs(target[-1, arm] - qpos[t, arm]).mean()),
        "gripper_mae_model": float(np.abs(predicted[:, GRIPPER_COLUMNS] - target[:, GRIPPER_COLUMNS]).mean()),
        "gripper_mae_hold": float(np.abs(hold[:, GRIPPER_COLUMNS] - target[:, GRIPPER_COLUMNS]).mean()),
    }


def summarize(cases: list[dict]) -> dict:
    groups = {}
    for case in cases:
        groups.setdefault(case["group"], []).append(case)
    summary = {}
    for group, rows in groups.items():
        mean = lambda key: statistics.mean(row[key] for row in rows)
        summary[group] = {
            "chunks": len(rows),
            "mae_model": mean("mae_model"), "mae_hold": mean("mae_hold"),
            "pred_motion": mean("pred_motion"), "expert_motion": mean("expert_motion"),
            "gripper_mae_model": mean("gripper_mae_model"), "gripper_mae_hold": mean("gripper_mae_hold"),
            "chunks_worse_than_hold": sum(row["mae_model"] > row["mae_hold"] for row in rows),
        }
        if all("path_mae_model" in row for row in rows):
            summary[group].update({
                "path_mae_model": mean("path_mae_model"), "path_mae_hold": mean("path_mae_hold"),
                "path_span": mean("path_span"),
                "path_chunks_worse_than_hold": sum(row["path_mae_model"] > row["path_mae_hold"] for row in rows),
            })
    # Same observations scored with the correct vs. an unrelated demonstration.
    correct = {(row["observed"], row["t"]): row for row in groups.get("heldout", [])}
    pairs = [(correct[key], row) for row in groups.get("wrong_demo", [])
             if (key := (row["observed"], row["t"])) in correct]
    if pairs:
        summary["wrong_demo_vs_correct"] = {
            "chunks": len(pairs),
            "mae_correct_demo": statistics.mean(right["mae_model"] for right, _ in pairs),
            "mae_wrong_demo": statistics.mean(wrong["mae_model"] for _, wrong in pairs),
        }
    seen = summary.get("seen")
    summary["beats_hold_on_seen_tasks"] = bool(seen and seen["mae_model"] < seen["mae_hold"])
    if seen and "path_mae_model" in seen:
        summary["path_beats_hold_on_seen_tasks"] = seen["path_mae_model"] < seen["path_mae_hold"]
    return summary


def load_prepared_episode(episode: Path):
    rows = json.loads((episode / f"{episode.name}.json").read_text())["data"]
    qpos = np.array([
        np.concatenate([np.atleast_1d(row[key]) for key in KEYS]) for row in rows
    ], dtype=np.float32)
    frames = {
        view: [np.array(Image.open(path).convert("RGB")) for path in sorted((episode / view).glob("*.jpg"))]
        for view in VIEWS
    }
    if any(len(view_frames) != len(qpos) for view_frames in frames.values()):
        raise ValueError(f"Frame/qpos length mismatch in {episode}")
    aligned = json.loads((episode / "info_dtw.json").read_text())["aligned_progress"]
    progress = np.array([aligned[str(index)] for index in range(len(qpos))], dtype=float)
    return qpos, frames, progress


def load_raw_episode(path: Path, source_fps: int, target_fps: int):
    """Read a RoboTwin HDF5 episode with the same resampling and view layout as training."""
    with h5py.File(path, "r") as episode:
        indices = resample_indices(len(episode["joint_action/vector"]), source_fps, target_fps)
        qpos = np.asarray(episode["joint_action/vector"], dtype=np.float32)[indices]

        def decode(camera):
            images = episode[f"observation/{camera}/rgb"]
            return [np.array(Image.open(BytesIO(bytes(images[i]))).convert("RGB")) for i in indices]

        head, left, right = decode("head_camera"), decode("left_camera"), decode("right_camera")
    wrist = [np.concatenate(pair, axis=1) for pair in zip(left, right)]
    return qpos, {VIEWS[0]: head, VIEWS[1]: wrist}, None  # no DTW progress for raw episodes


def rollout(evaluator, group, name, observed, demo, instruction, max_chunks, seed, cases,
            observed_name=None, oracle=False):
    qpos, frames, progress = observed
    train_cfg = evaluator.config.data.train
    horizon = evaluator.max_action_len
    spans = range(max(1, int(horizon * train_cfg.sampling_interval_min_mult)),
                  int(horizon * train_cfg.sampling_interval_max_mult) + 1)
    evaluator.set_task_video_frames(demo[1], aligned_progress=demo[2] if oracle else None)
    for chunk, t in enumerate(range(0, len(qpos) - 1, evaluator.max_action_len)):
        if chunk >= max_chunks:
            break
        # Oracle: DTW progress of this chunk's start and nominal end frame.
        oracle_progress = None if not oracle else (
            progress[t], progress[min(t + horizon, len(qpos) - 1)]
        )
        result = evaluator.infer_real(
            observations={view: frames[view][t] for view in VIEWS},
            joints=joints_dict(qpos[t]), instruction=instruction, seed=seed,
            oracle_progress=oracle_progress,
        )
        case = {
            "group": group, "case": name, "observed": observed_name or name, "t": t,
            "episode_frames": len(qpos),
            "true_progress": t / (len(qpos) - 1),
            "pred_progress": [result["predicted_start_progress"], result["predicted_progress"]],
            **chunk_metrics(np.asarray(result["action_raw"], dtype=np.float32), qpos, t, spans),
        }
        cases.append(case)
        logger.info("%s t=%d model=%.3f hold=%.3f path_model=%.3f path_hold=%.3f", name, t,
                    case["mae_model"], case["mae_hold"], case["path_mae_model"], case["path_mae_hold"])


def evaluate_fixed_cases(evaluator, cases_path: Path, data_dir: Path, split: str, seed: int) -> list[dict]:
    case_data = json.loads(cases_path.read_text())
    fixed_cases = case_data.get("cases") if isinstance(case_data, dict) else None
    if not isinstance(fixed_cases, list) or not fixed_cases:
        raise ValueError(f"Fixed-case file must contain a non-empty 'cases' list: {cases_path}")
    cases = []
    horizon = evaluator.max_action_len
    train_cfg = evaluator.config.data.train
    spans = range(max(1, int(horizon * train_cfg.sampling_interval_min_mult)),
                  int(horizon * train_cfg.sampling_interval_max_mult) + 1)

    for fixed_case in fixed_cases:
        task = fixed_case["task"]
        if task not in TRAIN_TASKS:
            raise ValueError(f"Unknown fixed-case task: {task}")
        episode = int(fixed_case["episode"])
        frame = int(fixed_case["frame"])
        demo_episode = int(fixed_case["demo_episode"])
        observed_dir = data_dir / split / task / f"episode{episode}"
        demo_dir = data_dir / split / task / f"episode{demo_episode}"
        observed = load_prepared_episode(observed_dir)
        demo = load_prepared_episode(demo_dir)
        qpos, frames, progress = observed
        if frame < 0 or frame + 1 >= len(qpos):
            raise ValueError(f"Fixed frame {frame} is outside {observed_dir} ({len(qpos)} frames)")
        if progress is None or demo[2] is None:
            raise ValueError(f"Fixed case requires DTW progress for {observed_dir} and {demo_dir}")
        instruction = (observed_dir / "instruction.txt").read_text().strip()
        evaluator.set_task_video_frames(demo[1], aligned_progress=demo[2])
        end_frame = min(frame + horizon, len(qpos) - 1)
        result = evaluator.infer_real(
            observations={view: frames[view][frame] for view in VIEWS},
            joints=joints_dict(qpos[frame]),
            instruction=instruction,
            seed=seed,
            oracle_progress=(progress[frame], progress[end_frame]),
        )
        action = np.asarray(result["action_raw"], dtype=np.float32)
        if not np.isfinite(action).all():
            raise FloatingPointError(f"Non-finite action prediction for {task}/episode{episode} frame {frame}")
        row = {
            "group": "fixed",
            "case": f"{task}/episode{episode}",
            "observed": f"{task}/episode{episode}",
            "demo": f"{task}/episode{demo_episode}",
            "t": frame,
            "episode_frames": len(qpos),
            "true_progress": float(progress[frame]),
            "pred_progress": [result["predicted_start_progress"], result["predicted_progress"]],
            **chunk_metrics(action, qpos, frame, spans),
        }
        cases.append(row)
        logger.info(
            "%s t=%d model=%.3f hold=%.3f gripper=%.3f",
            row["case"], frame, row["mae_model"], row["mae_hold"], row["gripper_mae_model"],
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_prepared"))
    parser.add_argument("--split", choices=["train", "val"], default="val",
                        help="Split for the 'seen' group; 'train' checks fitting of trained episodes")
    parser.add_argument("--heldout-dir", type=Path,
                        default=Path("/llm/zhuyong/RoboTwin/data/click_bell/aloha-agilex_clean"))
    parser.add_argument("--heldout-episodes", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--heldout-demo-episode", type=int, default=3)
    parser.add_argument("--source-fps", type=int, default=30)
    parser.add_argument("--target-fps", type=int, default=24)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--max-chunks", type=int, default=6, help="Chunks scored per episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-cases", type=Path,
                        help="Evaluate only the task/episode/frame cases in this JSON file")
    parser.add_argument("--oracle-progress", action="store_true",
                        help="Diagnostic: feed DTW ground-truth progress instead of predicting it "
                             "(seen group only; held-out raw episodes have no DTW labels)")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")

    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    start = time.monotonic()
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        checkpoint_step=args.checkpoint_step, device=args.device, text_device=args.text_device,
    )
    if args.fixed_cases:
        if args.oracle_progress:
            parser.error("--fixed-cases already uses the fixed case's DTW progress")
        cases = evaluate_fixed_cases(evaluator, args.fixed_cases, args.data_dir, args.split, args.seed)
    else:
        cases = []
        for task in TRAIN_TASKS:
            episodes = sorted(
                (args.data_dir / args.split / task).glob("episode*"),
                key=lambda path: int(path.name.removeprefix("episode")),
            )
            if len(episodes) < 2:
                raise ValueError(f"Need two {args.split} episodes for {task}")
            instruction = (episodes[0] / "instruction.txt").read_text().strip()
            rollout(evaluator, "seen", f"{task}/{episodes[0].name}", load_prepared_episode(episodes[0]),
                    load_prepared_episode(episodes[1]), instruction, args.max_chunks, args.seed, cases,
                    oracle=args.oracle_progress)

        heldout = lambda episode: load_raw_episode(
            args.heldout_dir / "data" / f"episode{episode}.hdf5", args.source_fps, args.target_fps,
        )
        heldout_task = args.heldout_dir.parent.name
        demo = heldout(args.heldout_demo_episode)
        for episode in [] if args.oracle_progress else args.heldout_episodes:
            instruction = json.loads(
                (args.heldout_dir / "instructions" / f"episode{episode}.json").read_text()
            )["seen"][0]
            rollout(evaluator, "heldout", f"{heldout_task}/episode{episode}", heldout(episode), demo,
                    instruction, args.max_chunks, args.seed, cases)
            if episode == args.heldout_episodes[0]:
                # Control: same observations with an unrelated task's demonstration.
                other_task = next(iter(TRAIN_TASKS))
                other = sorted((args.data_dir / "val" / other_task).glob("episode*"))[1]
                rollout(evaluator, "wrong_demo", f"{heldout_task}/episode{episode}+{other_task}_demo",
                        heldout(episode), load_prepared_episode(other), instruction,
                        args.max_chunks, args.seed, cases,
                        observed_name=f"{heldout_task}/episode{episode}")

    args.output_dir.mkdir(parents=True)
    summary = summarize(cases)
    summary["checkpoint_dir"] = str(args.checkpoint_dir)
    summary["seen_split"] = args.split
    summary["oracle_progress"] = args.oracle_progress
    summary["seconds"] = time.monotonic() - start
    write_json(args.output_dir / "cases.json", cases)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
