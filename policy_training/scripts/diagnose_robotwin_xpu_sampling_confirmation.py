"""Confirm few-step sampling through the standard evaluator on fixed RoboTwin cases."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np
import torch

from diagnose_robotwin_xpu_sampling_variance import infer_fixed_prediction, load_fixed_cases
from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, chunk_metrics
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json

logger = logging.getLogger(__name__)
SETTINGS = (("1step_shift5", 1, 5.0), ("2step_shift3", 2, 3.0),
            ("2step_shift5", 2, 5.0), ("20step_shift5", 20, 5.0))


def action_bounds(width: int, delta_columns: list, clip: float) -> np.ndarray:
    bounds = np.ones(width, dtype=np.float32)
    for start, dim in delta_columns:
        bounds[start:start + dim] = clip
    return bounds


def normalization_bounds(evaluator) -> tuple[np.ndarray, np.ndarray]:
    low_by_horizon = getattr(evaluator, "norm_low_by_horizon", None)
    if low_by_horizon is not None:
        return low_by_horizon, evaluator.norm_high_by_horizon
    return evaluator.norm_low, evaluator.norm_high


def target_pair(qpos: np.ndarray, frame: int, horizon: int, low: np.ndarray,
                high: np.ndarray, delta_columns: list, clip: float) -> tuple[np.ndarray, np.ndarray]:
    if frame < 0 or frame + 1 >= len(qpos) or horizon <= 0:
        raise ValueError("Invalid target frame or horizon")
    low, high = np.asarray(low), np.asarray(high)
    if low.ndim == 2:
        if low.shape[0] < horizon or high.shape != low.shape:
            raise ValueError("Per-horizon normalization bounds do not cover the action horizon")
        low, high = low[:horizon], high[:horizon]
    if not np.isfinite(qpos).all() or not np.isfinite(low).all() or not np.all(high > low):
        raise ValueError("Non-finite qpos or invalid normalization bounds")
    indices = np.minimum(np.arange(frame + 1, frame + 1 + horizon), len(qpos) - 1)
    raw = qpos[indices].copy()
    offsets = raw.copy()
    for start, dim in delta_columns:
        offsets[:, start:start + dim] -= qpos[frame, start:start + dim]
    normalized = 2.0 * (offsets - low) / (high - low) - 1.0
    bounds = action_bounds(raw.shape[1], delta_columns, clip)
    if low.ndim == 2:
        bounds = np.broadcast_to(bounds, low.shape)
    clipped = 0.5 * (np.clip(normalized, -bounds, bounds) + 1.0) * (high - low) + low
    for start, dim in delta_columns:
        clipped[:, start:start + dim] += qpos[frame, start:start + dim]
    return raw, clipped


def score(prediction: np.ndarray, target: np.ndarray, reference: np.ndarray) -> dict:
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("Non-finite prediction or mismatched target shape")
    metrics = chunk_metrics(prediction, np.vstack([reference[None], target]), 0)
    hold = metrics["mae_hold"]
    metrics["strict_static_pass"] = metrics["mae_model"] < 0.01
    metrics["near_static_hold_pass"] = 0.03 <= hold <= 0.05 and metrics["mae_model"] < hold
    metrics["relaxed_static_pass"] = (
        metrics["strict_static_pass"] or metrics["near_static_hold_pass"])
    metrics["moving_error_pass"] = metrics["mae_model"] < 0.5 * hold
    expert = metrics["expert_motion"]
    metrics["motion_ratio"] = metrics["pred_motion"] / expert if expert else None
    metrics["moving_motion_pass"] = (
        metrics["motion_ratio"] is not None and 0.8 <= metrics["motion_ratio"] <= 1.2)
    return metrics


def run_prediction(evaluator, case: dict, steps: int, shift: float, seed: int):
    captured = []
    infer = evaluator.model.infer_joint

    def capture(**kwargs):
        torch.xpu.synchronize(evaluator.model.device)
        start = time.perf_counter()
        result = infer(**kwargs, sigma_shift=shift)
        torch.xpu.synchronize(evaluator.model.device)
        seconds = time.perf_counter() - start
        normalized = result["action"].detach().float().cpu().numpy()[:, :len(evaluator.norm_low)]
        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized model output")
        captured.append({
            "model_seconds": seconds,
            "normalized_output": normalized,
            "oracle_progress_override": kwargs["progress_override"].detach().float().cpu().tolist(),
        })
        return result

    torch.xpu.synchronize(evaluator.model.device)
    start = time.perf_counter()
    with patch.object(evaluator.model, "infer_joint", capture):
        prediction = infer_fixed_prediction(
            evaluator, case["observed"], case["demo"], case["instruction"],
            case["frame"], seed, steps)
    torch.xpu.synchronize(evaluator.model.device)
    seconds = time.perf_counter() - start
    if len(captured) != 1:
        raise RuntimeError(f"Expected one infer_joint call, got {len(captured)}")
    info = captured[0]
    normalized = info.pop("normalized_output")
    bounds = action_bounds(len(evaluator.norm_low), evaluator._qpos_delta_columns,
                           evaluator.qpos_delta_clip)
    clipped = np.abs(normalized) > bounds
    info.update(
        evaluator_seconds=seconds,
        output_clipped_values=int(clipped.sum()),
        output_clipped_arm_values=int(clipped[:, ARM_COLUMNS].sum()),
        output_clipped_gripper_values=int(clipped[:, [6, 13]].sum()),
        normalized_output_absmax=float(np.abs(normalized).max()),
    )
    return prediction, info


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for setting, _, _ in SETTINGS:
        for motion in ("static", "moving", "all"):
            cases = [row for row in rows if row["setting"] == setting
                     and (motion == "all" or row["motion_class"] == motion)]
            if not cases:
                continue
            result = {
                "setting": setting, "motion_class": motion, "runs": len(cases),
                "cases": len({row["sample_index"] for row in cases}),
                "model_seconds_mean": statistics.mean(row["model_seconds"] for row in cases),
                "evaluator_seconds_mean": statistics.mean(row["evaluator_seconds"] for row in cases),
                "output_clipped_values": sum(row["output_clipped_values"] for row in cases),
                "runs_with_output_clipping": sum(row["output_clipped_values"] > 0 for row in cases),
            }
            for target in ("raw_qpos", "clip_aware"):
                metrics = [row[target] for row in cases]
                expert = statistics.mean(m["expert_motion"] for m in metrics)
                result[target] = {
                    "arm_mae_rad": statistics.mean(m["mae_model"] for m in metrics),
                    "arm_hold_mae_rad": statistics.mean(m["mae_hold"] for m in metrics),
                    "gripper_mae": statistics.mean(m["gripper_mae_model"] for m in metrics),
                    "arm_motion_ratio": (
                        statistics.mean(m["pred_motion"] for m in metrics) / expert if expert else None),
                    "strict_static_pass_runs": sum(m["strict_static_pass"] for m in metrics),
                    "relaxed_static_pass_runs": sum(m["relaxed_static_pass"] for m in metrics),
                    "moving_error_pass_runs": sum(m["moving_error_pass"] for m in metrics),
                    "moving_motion_pass_runs": sum(m["moving_motion_pass"] for m in metrics),
                    "by_seed": {
                        str(seed): statistics.mean(
                            row[target]["mae_model"] for row in cases if row["seed"] == seed)
                        for seed in sorted({row["seed"] for row in cases})
                    },
                }
            summaries.append(result)
    return summaries


def paired_results(rows: list[dict]) -> list[dict]:
    baseline = {(row["sample_index"], row["seed"]): row
                for row in rows if row["setting"] == "20step_shift5"}
    pairs = []
    for row in rows:
        key = (row["sample_index"], row["seed"])
        if row["setting"] == "20step_shift5" or key not in baseline:
            continue
        base = baseline[key]
        pairs.append({
            "setting": row["setting"], "sample_index": key[0], "seed": key[1],
            "raw_arm_mae_delta": row["raw_qpos"]["mae_model"] - base["raw_qpos"]["mae_model"],
            "clip_aware_arm_mae_delta": (
                row["clip_aware"]["mae_model"] - base["clip_aware"]["mae_model"]),
            "gripper_mae_delta": (
                row["raw_qpos"]["gripper_mae_model"] - base["raw_qpos"]["gripper_mae_model"]),
            "model_speedup": base["model_seconds"] / row["model_seconds"],
        })
    return pairs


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
    parser.add_argument("--task-window-mode", choices=["centered_uniform", "training_dtw"],
                        default="centered_uniform")
    parser.add_argument("--task-window-anchor", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--sample-indices", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    cases = load_fixed_cases(args.fixed_cases, args.data_dir, 0.05)
    if len(cases) != 8 or any(index < 0 or index >= 8 for index in args.sample_indices):
        parser.error("Requires eight fixed cases and sample indices in [0, 8)")
    indices = list(dict.fromkeys(args.sample_indices))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode=args.task_window_mode, task_window_anchor=args.task_window_anchor)
    columns = evaluator._qpos_delta_columns
    if (len(evaluator.norm_low) != 14 or evaluator.use_relative_action
            or evaluator.use_6d_rotation
            or sorted(i for start, dim in columns for i in range(start, start + dim))
            != sorted(ARM_COLUMNS)):
        raise ValueError("Requires RoboTwin arm qpos offsets and absolute grippers")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # Exclude first-use kernel and cache initialization from reported timings.
    run_prediction(evaluator, cases[indices[0]], 20, 5.0, args.seeds[0])
    rows = []
    for index in indices:
        case = cases[index]
        frame = case["frame"]
        qpos = case["observed"][0]
        raw, clipped = target_pair(
            qpos, frame, evaluator.max_action_len, evaluator.norm_low, evaluator.norm_high,
            columns, evaluator.qpos_delta_clip)
        for seed in args.seeds:
            # Rotate settings to reduce systematic first/last timing bias.
            offset = (index + seed) % len(SETTINGS)
            for setting, steps, shift in SETTINGS[offset:] + SETTINGS[:offset]:
                prediction, info = run_prediction(evaluator, case, steps, shift, seed)
                rows.append({
                    "sample_index": index, "case": case["case"], "frame": frame,
                    "motion_class": case["motion_class"], "seed": seed,
                    "setting": setting, "steps": steps, "shift": shift,
                    "raw_qpos": score(prediction, raw, qpos[frame]),
                    "clip_aware": score(prediction, clipped, qpos[frame]),
                    "target_clipped_values": int((np.abs(raw - clipped) > 1e-6).sum()),
                    "target_clip_arm_mae_rad": float(np.abs(
                        raw[:, ARM_COLUMNS] - clipped[:, ARM_COLUMNS]).mean()),
                    **info,
                })
                write_json(args.output_dir / "rows.json", rows)
                write_json(args.output_dir / "summary.json", {
                    "checkpoint_dir": str(args.checkpoint_dir),
                    "case_file": str(args.fixed_cases),
                    "conditioning": "standard_evaluator_fixed_demo_oracle_progress",
                    "task_window_mode": args.task_window_mode,
                    "task_window_anchor": args.task_window_anchor,
                    "progress_denoising": "bypassed_by_oracle_override",
                    "seeds": args.seeds, "sample_indices": indices,
                    "warmup_runs_excluded": 1,
                    "completed_runs": len(rows),
                    "expected_runs": len(indices) * len(args.seeds) * len(SETTINGS),
                    "results": summarize(rows), "paired_vs_20step_shift5": paired_results(rows),
                })
                logger.info("case=%s f=%d seed=%d %s raw_mae=%.6f model_seconds=%.3f",
                            case["case"], frame, seed, setting,
                            rows[-1]["raw_qpos"]["mae_model"], info["model_seconds"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
