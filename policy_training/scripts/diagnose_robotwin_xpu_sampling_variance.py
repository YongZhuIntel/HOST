"""Compare 20-step, one-step, and 8-seed averaged predictions on paired segments."""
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

from evaluate_robotwin_xpu_openloop import (
    ARM_COLUMNS,
    chunk_metrics,
    joints_dict,
    load_prepared_episode,
    load_raw_episode,
)
from prepare_robotwin_xpu_data import DATASET, TRAIN_TASKS, VIEWS, write_json

logger = logging.getLogger(__name__)
STATIC_HOLD_MAE_THRESHOLD = 0.01


def load_reference_cases(path: Path) -> dict[str, dict[str, list[int]]]:
    cases = json.loads(path.read_text())
    selected: dict[str, dict[str, list[int]]] = {"seen": {}, "heldout": {}}
    for row in cases:
        group = row["group"]
        if group not in selected:
            continue
        selected[group].setdefault(row["case"], []).append(int(row["t"]))

    for group_cases in selected.values():
        for case, frames in group_cases.items():
            group_cases[case] = sorted(set(frames))
    expected = {"seen": 19, "heldout": 6}
    actual = {group: sum(len(frames) for frames in rows.values())
              for group, rows in selected.items()}
    if actual != expected:
        raise ValueError(f"Expected section 6.3 case counts {expected}, found {actual}")
    return selected


def load_seen_case(data_dir: Path, case: str):
    task, episode_name = case.split("/", maxsplit=1)
    if task not in TRAIN_TASKS:
        raise ValueError(f"Unexpected seen task in paired case: {task}")
    observed_dir = data_dir / "train" / task / episode_name
    demo_dir = data_dir / "train" / task / "episode1"
    observed = load_prepared_episode(observed_dir)
    demo = load_prepared_episode(demo_dir)
    instruction = (observed_dir / "instruction.txt").read_text().strip()
    return observed, demo, instruction


def load_heldout_case(heldout_dir: Path, case: str, source_fps: int, target_fps: int):
    _, episode_name = case.split("/", maxsplit=1)
    episode_index = int(episode_name.removeprefix("episode"))
    observed = load_raw_episode(
        heldout_dir / "data" / f"episode{episode_index}.hdf5", source_fps, target_fps,
    )
    demo = load_raw_episode(heldout_dir / "data" / "episode3.hdf5", source_fps, target_fps)
    instruction_data = json.loads(
        (heldout_dir / "instructions" / f"episode{episode_index}.json").read_text()
    )
    return observed, demo, instruction_data["seen"][0]


def infer_rollout(
    evaluator,
    observed,
    demo,
    instruction: str,
    frames: list[int],
    seed: int,
    steps: int,
    task_window_mode: str = "centered_uniform",
) -> dict[int, np.ndarray]:
    qpos, observations, progress = observed
    aligned_progress = demo[2] if task_window_mode == "training_dtw" else None
    evaluator.set_task_video_frames(demo[1], aligned_progress=aligned_progress)
    predictions = {}
    expected_frames = list(range(0, max(frames) + 1, evaluator.max_action_len))
    for frame in expected_frames:
        if frame + 1 >= len(qpos):
            raise ValueError(f"Frame {frame} is outside the observed episode")
        kwargs = {}
        if task_window_mode == "training_dtw":
            end_frame = min(frame + evaluator.max_action_len, len(progress) - 1)
            kwargs["oracle_progress"] = (progress[frame], progress[end_frame])
        prediction = evaluator.infer_real(
            observations={view: observations[view][frame] for view in VIEWS},
            joints=joints_dict(qpos[frame]),
            instruction=instruction,
            seed=seed,
            num_inference_steps=steps,
            **kwargs,
        )
        if frame in frames:
            action = np.asarray(prediction["action_raw"], dtype=np.float32)
            if not np.isfinite(action).all():
                raise ValueError(f"Non-finite action prediction for frame={frame}, seed={seed}, steps={steps}")
            predictions[frame] = action
    if set(predictions) != set(frames):
        raise ValueError(f"Rollout frames differ: expected {frames}, got {sorted(predictions)}")
    return predictions


def prediction_std(seed_predictions: list[np.ndarray]) -> dict:
    stacked = np.stack(seed_predictions)
    arm = stacked[:, :, ARM_COLUMNS]
    gripper = stacked[:, :, [6, 13]]
    return {
        "arm_std_mean_rad": float(arm.std(axis=0).mean()),
        "arm_std_max_rad": float(arm.std(axis=0).max()),
        "gripper_std_mean_rad": float(gripper.std(axis=0).mean()),
        "gripper_std_max_rad": float(gripper.std(axis=0).max()),
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for motion, cases in (
        ("static", [row for row in rows if row["motion_class"] == "static"]),
        ("moving", [row for row in rows if row["motion_class"] == "moving"]),
        ("all", rows),
    ):
        if not cases:
            summary[motion] = {"cases": 0}
            continue
        method_summary = {}
        for method in ("20step_seed0", "one_step_seed0", "20step_8seed_mean"):
            arm_mae = statistics.mean(row["metrics"][method]["mae_model"] for row in cases)
            arm_hold_mae = statistics.mean(row["metrics"][method]["mae_hold"] for row in cases)
            pred_motion = statistics.mean(row["metrics"][method]["pred_motion"] for row in cases)
            expert_motion = statistics.mean(row["metrics"][method]["expert_motion"] for row in cases)
            method_summary[method] = {
                "arm_mae_rad": arm_mae,
                "arm_hold_mae_rad": arm_hold_mae,
                "arm_mae_to_hold_ratio": arm_mae / arm_hold_mae if arm_hold_mae else None,
                "arm_pred_motion_rad": pred_motion,
                "arm_expert_motion_rad": expert_motion,
                "arm_motion_ratio": pred_motion / expert_motion if expert_motion else None,
                "gripper_mae": statistics.mean(
                    row["metrics"][method]["gripper_mae_model"] for row in cases
                ),
                "gripper_hold_mae": statistics.mean(
                    row["metrics"][method]["gripper_mae_hold"] for row in cases
                ),
                "arm_cases_worse_than_hold": sum(
                    row["metrics"][method]["mae_model"] > row["metrics"][method]["mae_hold"]
                    for row in cases
                ),
                "gripper_cases_worse_than_hold": sum(
                    row["metrics"][method]["gripper_mae_model"]
                    > row["metrics"][method]["gripper_mae_hold"]
                    for row in cases
                ),
            }
        summary[motion] = {
            "cases": len(cases),
            "methods": method_summary,
            "eight_seed_prediction_std": {
                key: statistics.mean(row["seed_prediction_std"][key] for row in cases)
                for key in (
                    "arm_std_mean_rad", "arm_std_max_rad",
                    "gripper_std_mean_rad", "gripper_std_max_rad",
                )
            },
        }
    summary["by_group"] = {
        group: {
            motion: {
                "segments": sum(
                    row["group"] == group and row["motion_class"] == motion for row in rows
                ),
                "methods": {
                    method: {
                        "arm_mae_rad": statistics.mean(
                            row["metrics"][method]["mae_model"] for row in rows
                            if row["group"] == group and row["motion_class"] == motion
                        ),
                        "arm_hold_mae_rad": statistics.mean(
                            row["metrics"][method]["mae_hold"] for row in rows
                            if row["group"] == group and row["motion_class"] == motion
                        ),
                        "arm_pred_motion_rad": statistics.mean(
                            row["metrics"][method]["pred_motion"] for row in rows
                            if row["group"] == group and row["motion_class"] == motion
                        ),
                        "arm_expert_motion_rad": statistics.mean(
                            row["metrics"][method]["expert_motion"] for row in rows
                            if row["group"] == group and row["motion_class"] == motion
                        ),
                        "arm_motion_ratio": (
                            statistics.mean(
                                row["metrics"][method]["pred_motion"] for row in rows
                                if row["group"] == group and row["motion_class"] == motion
                            )
                            / statistics.mean(
                                row["metrics"][method]["expert_motion"] for row in rows
                                if row["group"] == group and row["motion_class"] == motion
                            )
                            if statistics.mean(
                                row["metrics"][method]["expert_motion"] for row in rows
                                if row["group"] == group and row["motion_class"] == motion
                            ) else None
                        ),
                        "gripper_mae": statistics.mean(
                            row["metrics"][method]["gripper_mae_model"] for row in rows
                            if row["group"] == group and row["motion_class"] == motion
                        ),
                    }
                    for method in ("20step_seed0", "one_step_seed0", "20step_8seed_mean")
                    if any(row["group"] == group and row["motion_class"] == motion for row in rows)
                },
            }
            for motion in ("static", "moving")
        }
        for group in sorted({row["group"] for row in rows})
    }
    return summary


def infer_fixed_prediction(
    evaluator, observed, demo, instruction: str, frame: int, seed: int, steps: int,
) -> np.ndarray:
    qpos, observations, progress = observed
    evaluator.set_task_video_frames(demo[1], aligned_progress=demo[2])
    end_frame = min(frame + evaluator.max_action_len, len(qpos) - 1)
    prediction = evaluator.infer_real(
        observations={view: observations[view][frame] for view in VIEWS},
        joints=joints_dict(qpos[frame]),
        instruction=instruction,
        seed=seed,
        num_inference_steps=steps,
        oracle_progress=(progress[frame], progress[end_frame]),
    )
    action = np.asarray(prediction["action_raw"], dtype=np.float32)
    if not np.isfinite(action).all():
        raise ValueError(f"Non-finite action prediction for frame={frame}, seed={seed}, steps={steps}")
    return action


def load_fixed_cases(path: Path, data_dir: Path, static_threshold: float) -> list[dict]:
    content = json.loads(path.read_text())
    fixed_cases = content.get("cases") if isinstance(content, dict) else None
    if not isinstance(fixed_cases, list) or not fixed_cases:
        raise ValueError(f"Fixed-case file must contain a non-empty 'cases' list: {path}")
    rows = []
    episodes = {}

    def episode_data(directory):
        if directory not in episodes:
            episodes[directory] = load_prepared_episode(directory)
        return episodes[directory]

    for fixed_case in fixed_cases:
        task = fixed_case["task"]
        if task not in TRAIN_TASKS:
            raise ValueError(f"Unknown fixed-case task: {task}")
        episode = int(fixed_case["episode"])
        frame = int(fixed_case["frame"])
        demo_episode = int(fixed_case["demo_episode"])
        observed_dir = data_dir / "train" / task / f"episode{episode}"
        demo_dir = data_dir / "train" / task / f"episode{demo_episode}"
        observed = episode_data(observed_dir)
        demo = episode_data(demo_dir)
        qpos, _, progress = observed
        if frame < 0 or frame + 1 >= len(qpos):
            raise ValueError(f"Fixed frame {frame} is outside {observed_dir} ({len(qpos)} frames)")
        if progress is None or demo[2] is None:
            raise ValueError(f"Fixed case requires DTW progress for {observed_dir} and {demo_dir}")
        hold = chunk_metrics(
            np.repeat(qpos[frame:frame + 1], 24, axis=0), qpos, frame,
        )["mae_hold"]
        rows.append({
            "group": "seen",
            "case": f"{task}/episode{episode}",
            "frame": frame,
            "planned_class": fixed_case.get("class"),
            "motion_class": "static" if hold <= static_threshold else "moving",
            "static_threshold_hold_arm_mae_rad": static_threshold,
            "observed": observed,
            "demo": demo,
            "instruction": (observed_dir / "instruction.txt").read_text().strip(),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--reference-cases", type=Path,
                        help="Section 6.3 after_openloop/cases.json")
    parser.add_argument("--fixed-cases", type=Path,
                        help="Evaluate only task/episode/frame cases from a fixed-case JSON file")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--heldout-dir", type=Path,
                        default=Path("/llm/zhuyong/RoboTwin/data/click_bell/aloha-agilex_clean"))
    parser.add_argument("--source-fps", type=int, default=30)
    parser.add_argument("--target-fps", type=int, default=24)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--task-window-mode", choices=["centered_uniform", "training_dtw"],
                        default="centered_uniform")
    parser.add_argument("--static-hold-threshold", type=float, default=STATIC_HOLD_MAE_THRESHOLD)
    parser.add_argument("--resume", action="store_true",
                        help="Continue at the next fully completed episode in an existing output dir")
    args = parser.parse_args()
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    if (args.fixed_cases is None) == (args.reference_cases is None):
        parser.error("Provide exactly one of --fixed-cases or --reference-cases")
    selected_file = args.fixed_cases or args.reference_cases
    if not selected_file.is_file():
        raise FileNotFoundError(selected_file)
    if not np.isfinite(args.static_hold_threshold) or args.static_hold_threshold < 0:
        raise ValueError("--static-hold-threshold must be finite and non-negative")
    if args.resume and not (args.output_dir / "rows.json").is_file():
        raise FileNotFoundError(f"Cannot resume without rows.json in {args.output_dir}")
    if args.resume:
        prior_summary = json.loads((args.output_dir / "summary.json").read_text())
        if (prior_summary.get("checkpoint_dir") != str(args.checkpoint_dir)
                or prior_summary.get("case_file", prior_summary.get("reference_cases"))
                != str(selected_file)):
            raise ValueError("Resume checkpoint/reference paths do not match saved results")

    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"),
        XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    cases_by_group = None if args.fixed_cases else load_reference_cases(args.reference_cases)
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir),
        dataset_name=DATASET,
        views=VIEWS,
        device=args.device,
        text_device=args.text_device,
        task_window_mode=args.task_window_mode,
    )
    if evaluator.diffusion_steps != 20 or evaluator.max_action_len != 24:
        raise ValueError(
            "Section 6.3 comparison requires 20 diffusion steps and 24-action horizons; "
            f"checkpoint has {evaluator.diffusion_steps} steps and horizon {evaluator.max_action_len}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    rows = json.loads((args.output_dir / "rows.json").read_text()) if args.resume else []
    completed = set()
    if args.resume:
        if args.fixed_cases:
            completed = {
                (row["group"], row["case"], row["frame"]) for row in rows
            }
        else:
            completed = {(row["group"], row["case"]) for row in rows}
        for group, group_cases in cases_by_group.items():
            for case, frames in group_cases.items():
                if (group, case) in completed:
                    case_rows = [row for row in rows if row["group"] == group and row["case"] == case]
                    if sorted(row["frame"] for row in case_rows) != frames:
                        raise ValueError(f"Incomplete saved rows for {group}/{case}; cannot resume safely")

    if args.fixed_cases:
        fixed_cases = load_fixed_cases(args.fixed_cases, args.data_dir, args.static_hold_threshold)
        for case in fixed_cases:
            key = (case["group"], case["case"], case["frame"])
            if key in completed:
                logger.info("Skipping completed %s frame=%d", case["case"], case["frame"])
                continue
            observed, demo, instruction = case["observed"], case["demo"], case["instruction"]
            qpos, _, _ = observed
            frame = case["frame"]
            seed_zero = infer_fixed_prediction(
                evaluator, observed, demo, instruction, frame, 0, evaluator.diffusion_steps,
            )
            one_step = infer_fixed_prediction(evaluator, observed, demo, instruction, frame, 0, 1)
            seed_predictions = [seed_zero]
            for seed in range(1, 8):
                seed_predictions.append(infer_fixed_prediction(
                    evaluator, observed, demo, instruction, frame, seed, evaluator.diffusion_steps,
                ))
            averaged_action = np.mean(np.stack(seed_predictions), axis=0)
            row = {
                "group": case["group"],
                "case": case["case"],
                "frame": frame,
                "planned_class": case["planned_class"],
                "motion_class": case["motion_class"],
                "static_threshold_hold_arm_mae_rad": args.static_hold_threshold,
                "seed_prediction_std": prediction_std(seed_predictions),
                "metrics": {
                    "20step_seed0": chunk_metrics(seed_zero, qpos, frame),
                    "one_step_seed0": chunk_metrics(one_step, qpos, frame),
                    "20step_8seed_mean": chunk_metrics(averaged_action, qpos, frame),
                },
            }
            rows.append(row)
            completed.add(key)
            write_json(args.output_dir / "rows.json", rows)
            write_json(args.output_dir / "summary.json", {
                "checkpoint_dir": str(args.checkpoint_dir),
                "case_file": str(selected_file),
                "static_hold_threshold_rad": args.static_hold_threshold,
                "seed0": 0,
                "ensemble_seeds": list(range(8)),
                "one_step_inference_steps": 1,
                "twenty_step_inference_steps": evaluator.diffusion_steps,
                "completed_segments": len(rows),
                "expected_segments": len(fixed_cases),
                "results": summarize(rows),
            })
            logger.info("Completed %s frame=%d (%d/%d)", case["case"], frame, len(rows), len(fixed_cases))
        if len(rows) != len(fixed_cases):
            raise ValueError(f"Expected {len(fixed_cases)} fixed segments, completed {len(rows)}")
    else:
        for group, group_cases in cases_by_group.items():
            for case, frames in group_cases.items():
                if (group, case) in completed:
                    logger.info("Skipping completed %s/%s", group, case)
                    continue
                if group == "seen":
                    observed, demo, instruction = load_seen_case(args.data_dir, case)
                else:
                    observed, demo, instruction = load_heldout_case(
                        args.heldout_dir, case, args.source_fps, args.target_fps,
                    )
                qpos = observed[0]
                hold_by_frame = {
                    frame: chunk_metrics(
                        np.repeat(qpos[frame:frame + 1], evaluator.max_action_len, axis=0),
                        qpos, frame,
                    )
                    for frame in frames
                }

                seed_predictions = []
                seed_zero = infer_rollout(
                    evaluator, observed, demo, instruction, frames, seed=0,
                    steps=evaluator.diffusion_steps, task_window_mode=args.task_window_mode,
                )
                seed_predictions.append(seed_zero)
                one_step = infer_rollout(
                    evaluator, observed, demo, instruction, frames, seed=0, steps=1,
                    task_window_mode=args.task_window_mode,
                )
                for seed in range(1, 8):
                    seed_predictions.append(infer_rollout(
                        evaluator, observed, demo, instruction, frames, seed=seed,
                        steps=evaluator.diffusion_steps, task_window_mode=args.task_window_mode,
                    ))

                episode_rows = []
                for frame in frames:
                    actions_by_seed = [predictions[frame] for predictions in seed_predictions]
                    averaged_action = np.mean(np.stack(actions_by_seed), axis=0)
                    hold_mae = hold_by_frame[frame]["mae_hold"]
                    motion_class = "static" if hold_mae <= args.static_hold_threshold else "moving"
                    metrics = {
                        "20step_seed0": chunk_metrics(seed_zero[frame], qpos, frame),
                        "one_step_seed0": chunk_metrics(one_step[frame], qpos, frame),
                        "20step_8seed_mean": chunk_metrics(averaged_action, qpos, frame),
                    }
                    episode_rows.append({
                        "group": group,
                        "case": case,
                        "frame": frame,
                        "motion_class": motion_class,
                        "static_threshold_hold_arm_mae_rad": args.static_hold_threshold,
                        "seed_prediction_std": prediction_std(actions_by_seed),
                        "metrics": metrics,
                    })
                rows.extend(episode_rows)
                completed.add((group, case))
                write_json(args.output_dir / "rows.json", rows)
                write_json(args.output_dir / "summary.json", {
                    "checkpoint_dir": str(args.checkpoint_dir),
                    "case_file": str(selected_file),
                    "task_window_mode": args.task_window_mode,
                    "seed0": 0,
                    "ensemble_seeds": list(range(8)),
                    "one_step_inference_steps": 1,
                    "twenty_step_inference_steps": evaluator.diffusion_steps,
                    "completed_segments": len(rows),
                    "completed_episodes": len(completed),
                    "expected_segments": 25,
                    "results": summarize(rows),
                })
                logger.info(
                    "Completed %s/%s frames=%s (%d/%d cases)",
                    group, case, frames, len(rows), 25,
                )

        if len(rows) != 25:
            raise ValueError(f"Expected 25 paired segments, completed {len(rows)}")
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "case_file": str(selected_file),
        "task_window_mode": args.task_window_mode,
        "seed0": 0,
        "ensemble_seeds": list(range(8)),
        "one_step_inference_steps": 1,
        "twenty_step_inference_steps": evaluator.diffusion_steps,
        "static_hold_threshold_rad": args.static_hold_threshold,
        "completed_segments": len(rows),
        "completed_episodes": len(completed),
        "results": summarize(rows),
    }
    write_json(args.output_dir / "rows.json", rows)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
