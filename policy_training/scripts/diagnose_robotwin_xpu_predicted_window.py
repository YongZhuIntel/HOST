"""Evaluate training-aligned demo windows driven only by prior model progress predictions."""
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
from diagnose_robotwin_xpu_sampling_variance import load_fixed_cases
from evaluate_robotwin_xpu_openloop import joints_dict
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-cases", type=Path,
                        default=Path(__file__).resolve().parents[1]
                        / "configs/robotwin_xpu_memory_test_cases.json")
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--initial-progress", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if not np.isfinite(args.initial_progress) or not 0 <= args.initial_progress <= 1:
        parser.error("--initial-progress must be finite and in [0, 1]")
    if args.steps < 1 or not args.seeds or any(seed < 0 for seed in args.seeds):
        parser.error("--steps and seeds must be positive / nonnegative")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"),
        XFORMERS_DISABLED="1",
    )
    cases = load_fixed_cases(args.fixed_cases, args.data_dir, 0.05)
    if len(cases) != 8:
        parser.error("Expected the eight fixed memory-test cases")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir),
        dataset_name=DATASET,
        views=VIEWS,
        device=args.device,
        text_device=args.text_device,
        task_window_mode="training_dtw_predicted",
        task_window_anchor=3,
        task_window_initial_progress=args.initial_progress,
    )
    if (evaluator.frames != 2 or evaluator.max_action_len != 24
            or evaluator.task_max_frames[len(VIEWS)][1] != 6):
        raise ValueError("This diagnostic requires the step_404 two-frame, 24-action, six-keyframe setup")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    rows = []
    for sample_index, case in enumerate(cases):
        qpos, observations, observed_progress = case["observed"]
        demo_frames, demo_progress = case["demo"][1], case["demo"][2]
        for seed in args.seeds:
            evaluator.set_task_video_frames(demo_frames, aligned_progress=demo_progress)
            for frame in range(0, case["frame"] + 1, evaluator.max_action_len):
                if frame + 1 >= len(qpos):
                    raise ValueError(f"{case['case']} has no action target after frame {frame}")
                prediction = evaluator.infer_real(
                    observations={view: observations[view][frame] for view in VIEWS},
                    joints=joints_dict(qpos[frame]),
                    instruction=case["instruction"],
                    seed=seed,
                    num_inference_steps=args.steps,
                )
                video_indices = list(evaluator.current_video_indices)
                expected_progress = float(observed_progress[
                    min(frame + evaluator.max_action_len, len(observed_progress) - 1)
                ])
                row = {
                    "sample_index": sample_index,
                    "case": case["case"],
                    "target_frame": case["frame"],
                    "frame": frame,
                    "seed": seed,
                    "window_progress_pair": prediction["task_window_progress_pair"],
                    "video_index_start": video_indices[0],
                    "video_index_end": video_indices[-1],
                    "predicted_local_start": prediction["predicted_start_progress"],
                    "predicted_local_end": prediction["predicted_progress"],
                    "estimated_next_progress": prediction["estimated_task_progress"],
                    "expected_next_progress": expected_progress,
                    "progress_abs_error": abs(
                        prediction["estimated_task_progress"] - expected_progress
                    ),
                }
                if frame == case["frame"]:
                    raw_target, clipped_target = target_pair(
                        qpos, frame, evaluator.max_action_len,
                        *normalization_bounds(evaluator), evaluator._qpos_delta_columns,
                        evaluator.qpos_delta_clip,
                    )
                    row["raw_qpos"] = score(
                        prediction["action_raw"], raw_target, qpos[frame]
                    )
                    row["clip_aware"] = score(
                        prediction["action_raw"], clipped_target, qpos[frame]
                    )
                rows.append(row)
                write_json(args.output_dir / "rows.json", rows)
                logger.info("%s frame=%d estimated_progress=%.4f target=%.4f",
                            case["case"], frame, row["estimated_next_progress"],
                            row["expected_next_progress"])

    targets = [row for row in rows if "raw_qpos" in row]
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "case_file": str(args.fixed_cases),
        "task_window_mode": "training_dtw_predicted",
        "initial_progress": args.initial_progress,
        "anchor": 3,
        "steps": args.steps,
        "seeds": args.seeds,
        "sequential_window_calls": len(rows),
        "scored_target_chunks": len(targets),
        "progress_abs_error_mean": statistics.mean(row["progress_abs_error"] for row in rows),
        "progress_abs_error_max": max(row["progress_abs_error"] for row in rows),
        "target_arm_mae_raw_mean_rad": statistics.mean(
            row["raw_qpos"]["mae_model"] for row in targets
        ),
        "target_arm_mae_clip_aware_mean_rad": statistics.mean(
            row["clip_aware"]["mae_model"] for row in targets
        ),
        "target_gripper_mae_mean": statistics.mean(
            row["raw_qpos"]["gripper_mae_model"] for row in targets
        ),
    }
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
