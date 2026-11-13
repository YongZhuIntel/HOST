"""Measure predicted progress with an oracle-aligned window but no progress override."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from diagnose_robotwin_xpu_sampling_variance import load_fixed_cases
from evaluate_robotwin_xpu_openloop import joints_dict
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from self_grounded_prediction.datasets.custom.task_video_alignment import map_window_progress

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
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if args.steps < 1 or not args.seeds or any(seed < 0 for seed in args.seeds):
        parser.error("--steps and seeds must be positive / nonnegative")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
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
        task_window_mode="training_dtw", task_window_anchor=3,
    )
    if (evaluator.frames != 2 or evaluator.max_action_len != 24
            or evaluator.task_max_frames[len(VIEWS)][1] != 6):
        raise ValueError("This diagnostic requires the step_404 two-frame, 24-action, six-keyframe setup")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample_index, case in enumerate(cases):
        qpos, observations, observed_progress = case["observed"]
        demo_progress = case["demo"][2]
        for seed in args.seeds:
            evaluator.set_task_video_frames(case["demo"][1], aligned_progress=demo_progress)
            for frame in range(0, case["frame"] + 1, evaluator.max_action_len):
                if frame + 1 >= len(qpos):
                    raise ValueError(f"{case['case']} has no action target after frame {frame}")
                end = min(frame + evaluator.max_action_len, len(observed_progress) - 1)
                oracle = (float(observed_progress[frame]), float(observed_progress[end]))
                prediction = evaluator.infer_real(
                    observations={view: observations[view][frame] for view in VIEWS},
                    joints=joints_dict(qpos[frame]), instruction=case["instruction"],
                    seed=seed, num_inference_steps=args.steps, oracle_progress=oracle,
                    predict_progress_with_oracle_window=True,
                )
                expected_local = evaluator._training_window_progress.tolist()
                predicted_local = [prediction["predicted_start_progress"], prediction["predicted_progress"]]
                mapped = map_window_progress(demo_progress, evaluator.current_video_indices, predicted_local)
                row = {
                    "sample_index": sample_index, "case": case["case"],
                    "target_frame": case["frame"], "frame": frame, "seed": seed,
                    "oracle_progress_pair": oracle, "expected_local_progress": expected_local,
                    "predicted_local_progress": predicted_local,
                    "local_start_abs_error": abs(predicted_local[0] - expected_local[0]),
                    "local_end_abs_error": abs(predicted_local[1] - expected_local[1]),
                    "mapped_demo_progress": mapped,
                    "global_end_abs_error": abs(mapped[1] - oracle[1]),
                    "video_indices": list(evaluator.current_video_indices),
                }
                rows.append(row)
                write_json(args.output_dir / "rows.json", rows)
                logger.info("%s frame=%d predicted=%s target=%s",
                            case["case"], frame, predicted_local, expected_local)
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir), "case_file": str(args.fixed_cases),
        "task_window_mode": "training_dtw", "progress_override": None,
        "anchor": 3, "steps": args.steps, "seeds": args.seeds,
        "window_calls": len(rows),
        "local_start_mae": statistics.mean(row["local_start_abs_error"] for row in rows),
        "local_end_mae": statistics.mean(row["local_end_abs_error"] for row in rows),
        "global_end_mae": statistics.mean(row["global_end_abs_error"] for row in rows),
    }
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
