"""Evaluate Scheme B checkpoints against the four validation gates."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np

from diagnose_robotwin_xpu_sampling_confirmation import normalization_bounds, score, target_pair
from evaluate_robotwin_xpu_openloop import joints_dict, load_prepared_episode
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from robotwin_motion_diagnostics import action_diagnostic, summarize_motion

logger = logging.getLogger(__name__)
INFERENCE_STEPS = 1
PROGRESS_STEPS = 1
PROGRESS_INTERCEPT_LIMIT = 0.2
PROGRESS_SLOPE_MINIMUM = 0.8
FREE_ORACLE_GAP_LIMIT = 0.15


def _episode_demo(episode: Path) -> Path:
    same = json.loads((episode / "task_paths.json").read_text()).get("same", [])
    if not same:
        raise ValueError(f"No same-task demonstration recorded for {episode}")
    demo = Path(same[0]).resolve()
    if demo == episode.resolve() or not demo.is_dir():
        raise ValueError(f"Invalid demonstration path for {episode}: {demo}")
    return demo


def _predict_episode(evaluator, episode_data, demo_data, instruction: str, *, seed: int,
                     mode: str, zero_demo: bool = False) -> list[dict]:
    qpos, observations, progress = episode_data
    _, demo_frames, demo_progress = demo_data
    evaluator.task_window_mode = mode
    if zero_demo:
        video = {
            view: [np.zeros_like(frames[0]) for _ in frames]
            for view, frames in demo_frames.items()
        }
    else:
        video = demo_frames
    evaluator.set_task_video_frames(video, aligned_progress=demo_progress)
    rows = []
    for frame in range(0, len(qpos) - 1, evaluator.max_action_len):
        end = min(frame + evaluator.max_action_len, len(qpos) - 1)
        kwargs = {}
        estimated_start_progress = None
        if mode == "training_dtw":
            kwargs["oracle_progress"] = (float(progress[frame]), float(progress[end]))
        elif mode == "training_dtw_predicted_frames":
            estimated_start_progress = evaluator._estimated_task_progress
            if estimated_start_progress is None:
                raise RuntimeError("Predicted-frame evaluation has no estimated start progress")
        prediction = evaluator.infer_real(
            observations={view: observations[view][frame] for view in VIEWS},
            joints=joints_dict(qpos[frame]),
            instruction=instruction,
            seed=seed,
            num_inference_steps=INFERENCE_STEPS,
            **kwargs,
        )
        raw, clipped = target_pair(
            qpos, frame, evaluator.max_action_len,
            *normalization_bounds(evaluator),
            evaluator._qpos_delta_columns, evaluator.qpos_delta_clip,
        )
        metrics = score(prediction["action_raw"], raw, qpos[frame])
        clipped_metrics = score(prediction["action_raw"], clipped, qpos[frame])
        row = {
            **action_diagnostic(prediction["action_raw"], qpos, frame),
            "frame": frame,
            "true_start_progress": float(progress[frame]),
            "true_end_progress": float(progress[end]),
            "action_mae_arm_rad": metrics["mae_model"],
            "hold_mae_arm_rad": metrics["mae_hold"],
            "gripper_mae": metrics["gripper_mae_model"],
            "clip_aware_action_mae_arm_rad": clipped_metrics["mae_model"],
        }
        if mode == "training_dtw_predicted_frames":
            row["estimated_start_progress"] = float(estimated_start_progress)
            row["estimated_end_progress"] = float(prediction["estimated_task_progress"])
        rows.append(row)
    return rows


def _bootstrap_mean_interval(values: list[float], *, seed: int = 0) -> list[float]:
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite episode-level paired differences are required")
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(values), size=(4000, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def summarize_validation(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No validation predictions were produced")
    free = [row["free"] for row in rows]
    oracle = [row["oracle"] for row in rows]
    zero = [row["zero_demo"] for row in rows]
    free_mae = statistics.mean(row["action_mae_arm_rad"] for episode in free for row in episode["chunks"])
    oracle_mae = statistics.mean(row["action_mae_arm_rad"] for episode in oracle for row in episode["chunks"])
    hold_mae = statistics.mean(row["hold_mae_arm_rad"] for episode in free for row in episode["chunks"])
    zero_mae = statistics.mean(row["action_mae_arm_rad"] for episode in zero for row in episode["chunks"])

    progress_rows = [chunk for episode in free for chunk in episode["chunks"]]
    progress_start_mae = statistics.mean(
        abs(row["estimated_start_progress"] - row["true_start_progress"])
        for row in progress_rows
    )
    true_progress = np.asarray([row["true_end_progress"] for row in progress_rows], dtype=float)
    estimated_progress = np.asarray([row["estimated_end_progress"] for row in progress_rows], dtype=float)
    if len(true_progress) < 2 or np.ptp(true_progress) <= 0:
        raise ValueError("Validation progress values do not span a measurable range")
    slope, intercept = np.polyfit(true_progress, estimated_progress, 1)
    gap_ratio = abs(free_mae - oracle_mae) / max(oracle_mae, 1e-8)

    free_by_episode: dict[str, list[float]] = {}
    zero_by_episode: dict[str, list[float]] = {}
    for episode in free:
        free_by_episode.setdefault(episode["episode"], []).extend(
            chunk["action_mae_arm_rad"] for chunk in episode["chunks"]
        )
    for episode in zero:
        zero_by_episode.setdefault(episode["episode"], []).extend(
            chunk["action_mae_arm_rad"] for chunk in episode["chunks"]
        )
    if set(free_by_episode) != set(zero_by_episode):
        raise ValueError("Free and zero-demo validation episodes do not match")
    demo_deltas = [
        statistics.mean(zero_by_episode[name]) - statistics.mean(free_by_episode[name])
        for name in sorted(free_by_episode)
    ]
    demo_delta_ci = _bootstrap_mean_interval(demo_deltas)
    motion = summarize_motion(progress_rows)
    gates = {
        "large_motion_ratio_at_most_0_5": motion["large"]["final_pass"] is True,
        "static_offset_at_most_0_025": motion["static"]["final_pass"] is True,
        "zero_demo_increases_error": demo_delta_ci[0] > 0,
        "progress_start_mae_below_0_2": progress_start_mae < PROGRESS_INTERCEPT_LIMIT,
        "progress_slope_above_0_8": float(slope) > PROGRESS_SLOPE_MINIMUM,
        "free_oracle_gap_at_most_15_percent": gap_ratio <= FREE_ORACLE_GAP_LIMIT,
    }
    return {
        "episodes": len(free_by_episode),
        "seeds": sorted({row["seed"] for row in rows}),
        "chunks": len(progress_rows),
        "action_mae_arm_rad": free_mae,
        "hold_mae_arm_rad": hold_mae,
        "zero_demo_action_mae_arm_rad": zero_mae,
        "oracle_action_mae_arm_rad": oracle_mae,
        "free_oracle_relative_gap": gap_ratio,
        "zero_demo_minus_free_episode_mae_ci95": demo_delta_ci,
        "progress_intercept": float(intercept),
        "progress_intercept_abs": abs(float(intercept)),
        "progress_start_mae": progress_start_mae,
        "progress_slope": float(slope),
        "motion_groups": motion,
        "motion_groups_by_mode": {
            mode: summarize_motion([chunk for row in rows for chunk in row[mode]["chunks"]])
            for mode in ("free", "oracle", "zero_demo")
        },
        "action_beats_hold_overall_reference_only": free_mae < hold_mae,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    if len(args.seeds) < 2 or any(seed < 0 for seed in args.seeds) \
            or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain at least two unique nonnegative values")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    paths_file = args.data_dir / "val" / f"{DATASET}_video_paths.json"
    episode_paths = [Path(path).resolve() for path in json.loads(paths_file.read_text())]
    if len(episode_paths) != 20 or len(set(episode_paths)) != 20:
        raise ValueError(f"Expected 20 distinct validation episodes in {paths_file}")

    model_root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(model_root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(model_root / ".cache/huggingface"),
        TORCH_HOME=str(model_root / ".cache/torch"),
        XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir),
        dataset_name=DATASET,
        views=VIEWS,
        device=args.device,
        text_device=args.text_device,
        task_window_mode="training_dtw_predicted_frames",
        task_window_anchor=3,
        task_window_initial_progress=0.0,
        task_window_min_advance=1,
    )
    evaluator.model.num_inference_steps_progress = PROGRESS_STEPS
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, episode_path in enumerate(episode_paths):
        episode = load_prepared_episode(episode_path)
        demo_path = _episode_demo(episode_path)
        demo = load_prepared_episode(demo_path)
        instruction = (episode_path / "instruction.txt").read_text().strip()
        for seed in args.seeds:
            free = _predict_episode(
                evaluator, episode, demo, instruction, seed=seed,
                mode="training_dtw_predicted_frames",
            )
            oracle = _predict_episode(
                evaluator, episode, demo, instruction, seed=seed, mode="training_dtw",
            )
            zero_demo = _predict_episode(
                evaluator, episode, demo, instruction, seed=seed,
                mode="training_dtw_predicted_frames", zero_demo=True,
            )
            if ([row["frame"] for row in free] != [row["frame"] for row in oracle]
                    or [row["frame"] for row in free] != [row["frame"] for row in zero_demo]):
                raise RuntimeError(f"Paired evaluation frames differ for {episode_path}")
            rows.append({
                "episode": str(episode_path),
                "demo_episode": str(demo_path),
                "seed": seed,
                "free": {"episode": str(episode_path), "chunks": free},
                "oracle": {"episode": str(episode_path), "chunks": oracle},
                "zero_demo": {"episode": str(episode_path), "chunks": zero_demo},
            })
            write_json(args.output_dir / "rows.json", rows)
            logger.info("Evaluated validation episode %d/%d seed=%d: %s",
                        index + 1, len(episode_paths), seed, episode_path.name)

    summary = summarize_validation(rows)
    summary.update(
        checkpoint_dir=str(args.checkpoint_dir),
        data_dir=str(args.data_dir),
        action_inference_steps=INFERENCE_STEPS,
        progress_inference_steps=PROGRESS_STEPS,
        seeds=args.seeds,
        demo_zero_gate="95% episode-bootstrap CI for zero-demo minus free arm MAE is above zero",
    )
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Validation gates: %s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
