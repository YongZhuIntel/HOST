"""Trace fixed-sample action x0 predictions across step-count and shift sweeps."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import random
import statistics
import sys
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
import torch

from diagnose_robotwin_xpu_noise_levels import fixed_timestep
from evaluate_robotwin_xpu_openloop import ARM_COLUMNS
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

logger = logging.getLogger(__name__)


def action_metrics(prediction: np.ndarray, target: np.ndarray,
                   low: np.ndarray, high: np.ndarray) -> dict:
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError(f"Action shapes differ: {prediction.shape}, {target.shape}")
    if len(low) != 14 or len(high) != 14 or prediction.shape[1] < 14:
        raise ValueError("This diagnostic requires the 14-column RoboTwin qpos layout")
    if not all(np.isfinite(value).all() for value in (prediction, target, low, high)):
        raise ValueError("Non-finite action or normalization bounds")
    # Arm values are offsets; the reference qpos cancels in errors and motion.
    pred = 0.5 * (prediction[:, :14] + 1.0) * (high - low) + low
    truth = 0.5 * (target[:, :14] + 1.0) * (high - low) + low
    hold = float(np.abs(truth[:, ARM_COLUMNS]).mean())
    motion = float(np.abs(pred[-1, ARM_COLUMNS]).mean())
    expert_motion = float(np.abs(truth[-1, ARM_COLUMNS]).mean())
    return {
        "arm_mae_rad": float(np.abs(pred[:, ARM_COLUMNS] - truth[:, ARM_COLUMNS]).mean()),
        "arm_hold_mae_rad": hold,
        "arm_pred_motion_rad": motion,
        "arm_expert_motion_rad": expert_motion,
        "arm_motion_ratio": motion / expert_motion if expert_motion else None,
        "gripper_mae": float(np.abs(pred[:, [6, 13]] - truth[:, [6, 13]]).mean()),
    }


def trace_sampling(model, batch: dict, steps: int, shift: float, seed: int,
                   horizon: int) -> tuple[torch.Tensor, list[dict]]:
    trace = []
    predict = model._predict_joint_noise

    def capture(**kwargs):
        outputs = predict(**kwargs)
        trace.append({
            "step": len(trace) + 1,
            "action_sigma": float(kwargs["timestep_action"].float().item()
                                  / model.infer_action_scheduler.num_train_timesteps),
            "video_sigma": float(kwargs["timestep_video"].float().item()
                                 / model.infer_video_scheduler.num_train_timesteps),
            "action_x0": outputs[1][0].detach().float().cpu(),
        })
        return outputs

    with patch.object(model, "_predict_joint_noise", capture):
        result = model.infer_joint(
            prompt=None, input_image=batch["video"][:, :, 0].to(model.device),
            num_video_frames=max(5, batch["video"].shape[2]),
            action_horizon=horizon, context=batch["context"].to(model.device),
            context_mask=batch["context_mask"].to(model.device),
            proprio=batch["proprio"].reshape(1, -1), task_video=batch["task_video"][0],
            progress_override=batch["progress_gt"][0] * 2.0 - 1.0,
            num_inference_steps=steps, sigma_shift=shift, seed=seed,
            test_action_with_infer_action=False, task_video_dropped=False,
        )
    if len(trace) != steps:
        raise RuntimeError(f"Expected {steps} action predictions, captured {len(trace)}")
    final = result["action"].detach().float().cpu()
    if not torch.equal(final, trace[-1]["action_x0"]):
        raise RuntimeError("Last sample-prediction step did not return the captured x0")
    return final, trace


def teacher_prediction(model, batch: dict, action_sigma: float,
                       video_sigma: float, seed: int) -> torch.Tensor:
    captured = []
    post_dit = model.action_expert.post_dit

    def capture(*args, **kwargs):
        output = post_dit(*args, **kwargs)
        captured.append(output[0].detach().float().cpu())
        return output

    torch.manual_seed(seed)
    with (
        patch.object(model.train_action_scheduler, "sample_training_t", fixed_timestep(
            action_sigma, model.train_action_scheduler.num_train_timesteps)),
        patch.object(model.train_video_scheduler, "sample_training_t", fixed_timestep(
            video_sigma, model.train_video_scheduler.num_train_timesteps)),
        patch.object(model.action_expert, "post_dit", capture),
        torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16),
    ):
        model.training_loss(batch)
    if len(captured) != 1:
        raise RuntimeError(f"Expected one training action prediction, got {len(captured)}")
    return captured[0]


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    settings = sorted({(row["steps"], row["shift"]) for row in rows})
    for steps, shift in settings:
        for motion in ("static", "moving", "all"):
            cases = [row for row in rows if row["steps"] == steps and row["shift"] == shift
                     and (motion == "all" or row["motion_class"] == motion)]
            if not cases:
                continue
            metrics = [row["final"] for row in cases]
            pred_motion = statistics.mean(m["arm_pred_motion_rad"] for m in metrics)
            expert_motion = statistics.mean(m["arm_expert_motion_rad"] for m in metrics)
            summaries.append({
                "steps": steps, "shift": shift, "motion_class": motion, "cases": len(cases),
                "arm_mae_rad": statistics.mean(m["arm_mae_rad"] for m in metrics),
                "arm_hold_mae_rad": statistics.mean(m["arm_hold_mae_rad"] for m in metrics),
                "arm_motion_ratio": pred_motion / expert_motion if expert_motion else None,
                "gripper_mae": statistics.mean(m["gripper_mae"] for m in metrics),
            })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--sample-indices", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    parser.add_argument("--shifts", type=float, nargs="+", default=[1.0, 3.0, 5.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--teacher-noise-seeds", type=int, default=4,
                        help="True-target-plus-noise draws per matched sigma, on 20-step traces")
    args = parser.parse_args()
    if any(n <= 0 for n in args.steps) or any(
        not np.isfinite(shift) or shift <= 0 for shift in args.shifts
    ):
        parser.error("Steps and finite shifts must be positive")
    if args.teacher_noise_seeds <= 0 or any(seed < 0 for seed in args.seeds):
        parser.error("Teacher noise seed count must be positive; sampling seeds nonnegative")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
    )
    model = evaluator.model
    if model.action_prediction_type != "sample" or not evaluator.qpos_delta_keys:
        raise ValueError("Requires sample (x0) prediction and qpos-delta actions")
    delta_columns = [
        column for start, width in evaluator._qpos_delta_columns
        for column in range(start, start + width)
    ]
    if sorted(delta_columns) != sorted(ARM_COLUMNS):
        raise ValueError("Requires arm offsets and absolute grippers in the RoboTwin layout")
    if model.noise_to_progress_token:
        raise ValueError("Matched clean-progress comparison requires noise_to_progress_token=False")
    model.eval()
    model.noise_clean_progress_token = False
    dataset = instantiate(evaluator.config.data.train)
    if not dataset.fixed_samples or len(dataset) != 8:
        raise ValueError("Checkpoint must contain the eight fixed memory-test samples")
    if any(index < 0 or index >= len(dataset) for index in args.sample_indices):
        parser.error("Sample index must be in [0, 8)")
    collator = CustomCollator(512)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in dict.fromkeys(args.sample_indices):
        random.seed(index)
        np.random.seed(index)
        torch.manual_seed(index)
        batch = collator([dataset._get_single_item(index)])
        if any(batch["task_video_dropped"]) or not batch["context_mask"].any():
            raise RuntimeError("Fixed conditioning unexpectedly dropped demo or text")
        target = batch["action"][0].numpy()
        target_metrics = action_metrics(target, target, evaluator.norm_low, evaluator.norm_high)
        motion = "static" if target_metrics["arm_hold_mae_rad"] <= 0.05 else "moving"
        teacher_cache = {}
        for steps in dict.fromkeys(args.steps):
            for shift in dict.fromkeys(args.shifts):
                for seed in dict.fromkeys(args.seeds):
                    final, trace = trace_sampling(model, batch, steps, shift, seed,
                                                  evaluator.max_action_len)
                    for point in trace:
                        prediction = point.pop("action_x0").numpy()
                        point["rollout_x0"] = action_metrics(
                            prediction, target, evaluator.norm_low, evaluator.norm_high)
                        if steps == 20:
                            key = (point["action_sigma"], point["video_sigma"])
                            if key not in teacher_cache:
                                controls = [
                                    action_metrics(
                                        teacher_prediction(model, batch, *key, noise_seed).numpy(),
                                        target, evaluator.norm_low, evaluator.norm_high)
                                    for noise_seed in range(args.teacher_noise_seeds)
                                ]
                                teacher_cache[key] = controls
                            controls = teacher_cache[key]
                            point["teacher_forced_draws"] = controls
                            point["teacher_arm_mae_mean_rad"] = statistics.mean(
                                value["arm_mae_rad"] for value in controls)
                            point["rollout_minus_teacher_arm_mae_rad"] = (
                                point["rollout_x0"]["arm_mae_rad"]
                                - point["teacher_arm_mae_mean_rad"])
                    rows.append({
                        "sample_index": index, "episode": batch["agent_episode_dir"][0],
                        "fixed_sample": dataset.fixed_samples[index], "motion_class": motion,
                        "steps": steps, "shift": shift, "seed": seed, "trajectory": trace,
                        "final": action_metrics(final.numpy(), target,
                                                evaluator.norm_low, evaluator.norm_high),
                    })
                    write_json(args.output_dir / "rows.json", rows)
                    write_json(args.output_dir / "summary.json", {
                        "checkpoint_dir": str(args.checkpoint_dir),
                        "conditioning": "dataset_inputs_fixed_demo_and_oracle_clean_progress",
                        "score": "unclipped_x0_against_normalized_training_target_in_radians",
                        "teacher_control": "both_action_and_future_video_true_target_plus_noise",
                        "teacher_noise_seeds": args.teacher_noise_seeds,
                        "completed_runs": len(rows),
                        "expected_runs": (len(set(args.sample_indices)) * len(set(args.steps))
                                          * len(set(args.shifts)) * len(set(args.seeds))),
                        "results": summarize(rows),
                    })
                    logger.info("sample=%d steps=%d shift=%g seed=%d arm_mae=%.6f",
                                index, steps, shift, seed, rows[-1]["final"]["arm_mae_rad"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
