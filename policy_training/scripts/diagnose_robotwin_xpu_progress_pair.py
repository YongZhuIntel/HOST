"""Pair monotonic frame-state progress against oracle progress on the same observations."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from diagnose_robotwin_xpu_sampling_confirmation import normalization_bounds, score, target_pair
from diagnose_robotwin_xpu_sampling_variance import load_fixed_cases
from evaluate_robotwin_xpu_openloop import joints_dict
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-cases", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs/robotwin_xpu_memory_test_cases.json")
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--progress-steps", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--min-advance", type=int, default=1)
    args = parser.parse_args()
    if (args.steps < 1 or (args.progress_steps is not None and args.progress_steps < 1)
            or len(args.seeds) < 2 or any(seed < 0 for seed in args.seeds)):
        parser.error("Step counts must be positive and --seeds must contain at least two nonnegative values")
    if len(set(args.seeds)) != len(args.seeds) or args.min_advance < 0:
        parser.error("--seeds must be unique and --min-advance must be nonnegative")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1",
        HF_HOME=str(root / ".cache/huggingface"), TORCH_HOME=str(root / ".cache/torch"),
        XFORMERS_DISABLED="1",
    )
    cases = load_fixed_cases(args.fixed_cases, args.data_dir, 0.05)
    if len(cases) != 8:
        parser.error("Expected the eight fixed memory-test cases")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode="training_dtw_predicted_frames", task_window_anchor=3,
        task_window_initial_progress=0.0, task_window_min_advance=args.min_advance,
    )
    if args.progress_steps is not None:
        evaluator.model.num_inference_steps_progress = args.progress_steps
    if (evaluator.frames != 2 or evaluator.max_action_len != 24
            or evaluator.task_max_frames[len(VIEWS)][1] != 6):
        raise ValueError("This diagnostic requires a two-frame, 24-action, six-keyframe setup")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample_index, case in enumerate(cases):
        qpos, observations, observed_progress = case["observed"]
        for seed in args.seeds:
            paths = {}
            for mode in ("training_dtw_predicted_frames", "training_dtw"):
                evaluator.task_window_mode = mode
                evaluator.set_task_video_frames(case["demo"][1], aligned_progress=case["demo"][2])
                path = []
                for frame in range(0, case["frame"] + 1, evaluator.max_action_len):
                    end = min(frame + evaluator.max_action_len, len(observed_progress) - 1)
                    oracle = (float(observed_progress[frame]), float(observed_progress[end]))
                    kwargs = {"oracle_progress": oracle} if mode == "training_dtw" else {}
                    prediction = evaluator.infer_real(
                        observations={view: observations[view][frame] for view in VIEWS},
                        joints=joints_dict(qpos[frame]), instruction=case["instruction"],
                        seed=seed, num_inference_steps=args.steps, **kwargs,
                    )
                    item = {
                        "frame": frame, "oracle_progress_pair": oracle,
                        "video_indices": list(evaluator.current_video_indices),
                        "predicted_local_progress": [
                            prediction["predicted_start_progress"], prediction["predicted_progress"]],
                    }
                    if mode == "training_dtw_predicted_frames":
                        item["estimated_next_frame"] = prediction["estimated_task_frame"]
                        item["estimated_next_progress"] = prediction["estimated_task_progress"]
                        item["progress_abs_error"] = abs(prediction["estimated_task_progress"] - oracle[1])
                    if frame == case["frame"]:
                        raw, clipped = target_pair(
                            qpos, frame, evaluator.max_action_len,
                            *normalization_bounds(evaluator), evaluator._qpos_delta_columns,
                            evaluator.qpos_delta_clip)
                        item["raw_qpos"] = score(prediction["action_raw"], raw, qpos[frame])
                        item["clip_aware"] = score(prediction["action_raw"], clipped, qpos[frame])
                    path.append(item)
                paths[mode] = path
            if [x["frame"] for x in paths["training_dtw"]] != [
                    x["frame"] for x in paths["training_dtw_predicted_frames"]]:
                raise RuntimeError("Predicted and oracle frame sequences differ")
            rows.append({"sample_index": sample_index, "case": case["case"],
                         "target_frame": case["frame"], "motion_class": case["motion_class"],
                         "seed": seed, "predicted": paths["training_dtw_predicted_frames"],
                         "oracle": paths["training_dtw"]})
            write_json(args.output_dir / "rows.json", rows)
            logger.info("case=%s frame=%d seed=%d paired", case["case"], case["frame"], seed)
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir), "case_file": str(args.fixed_cases),
        "anchor": 3, "steps": args.steps, "seeds": args.seeds,
        "progress_steps": evaluator.model.num_inference_steps_progress,
        "min_advance": args.min_advance, "initial_progress": 0.0,
        "paired_cases": len(rows),
        "predicted_target_arm_mae_rad": statistics.mean(
            row["predicted"][-1]["raw_qpos"]["mae_model"] for row in rows),
        "oracle_target_arm_mae_rad": statistics.mean(
            row["oracle"][-1]["raw_qpos"]["mae_model"] for row in rows),
        "predicted_target_gripper_mae": statistics.mean(
            row["predicted"][-1]["raw_qpos"]["gripper_mae_model"] for row in rows),
        "oracle_target_gripper_mae": statistics.mean(
            row["oracle"][-1]["raw_qpos"]["gripper_mae_model"] for row in rows),
        "predicted_progress_abs_error_mean": statistics.mean(
            item["progress_abs_error"] for row in rows for item in row["predicted"]),
    }
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
