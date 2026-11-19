"""Causally replace demo windows and progress on the standard evaluator path."""
from __future__ import annotations

import argparse
import json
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

from compare_robotwin_xpu_train_infer import tensor_diff
from diagnose_robotwin_xpu_sampling_confirmation import (
    normalization_bounds, run_prediction, score, target_pair,
)
from diagnose_robotwin_xpu_sampling_variance import load_fixed_cases
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

logger = logging.getLogger(__name__)
VARIANTS = ("standard", "training_window", "training_window_progress", "dataset_reference")
SETTINGS = (("1step_shift5", 1, 5.0), ("2step_shift3", 2, 3.0),
            ("20step_shift5", 20, 5.0))


def replaced_inputs(kwargs: dict, batch: dict, variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown replacement variant: {variant}")
    inputs = dict(kwargs)
    if variant != "standard":
        inputs["task_video"] = batch["task_video"][0]
    if variant in ("training_window_progress", "dataset_reference"):
        inputs["progress_override"] = batch["progress_gt"][0] * 2.0 - 1.0
    if variant == "dataset_reference":
        inputs.update(
            input_image=batch["video"][:, :, 0], proprio=batch["proprio"].reshape(1, -1),
            context=batch["context"], context_mask=batch["context_mask"],
        )
    return inputs


def run_variant(evaluator, case: dict, batch: dict, variant: str,
                steps: int, shift: float, seed: int):
    original = evaluator.model.infer_joint
    evidence = []

    def replace(**kwargs):
        actual = replaced_inputs(kwargs, batch, variant)
        evidence.append({
            "standard_progress": kwargs["progress_override"].detach().float().cpu().tolist(),
            "actual_progress": actual["progress_override"].detach().float().cpu().tolist(),
            "task_video_diff": tensor_diff(batch["task_video"][0], kwargs["task_video"]),
            "image_diff": tensor_diff(batch["video"][:, :, 0], kwargs["input_image"]),
            "proprio_diff": tensor_diff(batch["proprio"].reshape(1, -1), kwargs["proprio"]),
            "context_diff": tensor_diff(batch["context"], kwargs["context"]),
            "context_mask_diff": tensor_diff(batch["context_mask"], kwargs["context_mask"]),
        })
        return original(**actual)

    with patch.object(evaluator.model, "infer_joint", replace):
        prediction, info = run_prediction(evaluator, case, steps, shift, seed)
    if len(evidence) != 1:
        raise RuntimeError(f"Expected one replacement, got {len(evidence)}")
    info["oracle_progress_override"] = evidence[0]["actual_progress"]
    return prediction, info, evidence[0]


def summarize(rows: list[dict]) -> list[dict]:
    output = []
    for setting, _, _ in SETTINGS:
        for variant in VARIANTS:
            for motion in ("static", "moving", "all"):
                selected = [r for r in rows if r["setting"] == setting and r["variant"] == variant
                            and (motion == "all" or r["motion_class"] == motion)]
                if selected:
                    output.append({
                        "setting": setting, "variant": variant, "motion_class": motion,
                        "runs": len(selected),
                        "raw_arm_mae_rad": statistics.mean(r["raw_qpos"]["mae_model"] for r in selected),
                        "clip_aware_arm_mae_rad": statistics.mean(
                            r["clip_aware"]["mae_model"] for r in selected),
                        "gripper_mae": statistics.mean(
                            r["raw_qpos"]["gripper_mae_model"] for r in selected),
                    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-cases", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs/robotwin_xpu_memory_test_cases.json")
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--sample-indices", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    if len(set(args.sample_indices)) != len(args.sample_indices):
        parser.error("Sample indices must be unique")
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

    cases = load_fixed_cases(args.fixed_cases, args.data_dir, 0.05)
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device)
    dataset = instantiate(evaluator.config.data.train)
    if (len(cases) != 8 or not dataset.fixed_samples or len(dataset) != 8
            or any(i < 0 or i >= 8 for i in args.sample_indices)):
        raise ValueError("Requires the eight fixed training and evaluation samples")
    if len(evaluator.norm_low) != 14 or not evaluator.qpos_delta_keys:
        raise ValueError("Requires the RoboTwin qpos-delta checkpoint")
    manifest = json.loads(args.fixed_cases.read_text())["cases"]
    for index, specification in enumerate(evaluator.config.data.train.fixed_samples):
        case = manifest[index]
        episode = args.data_dir / "train" / case["task"] / f"episode{case['episode']}"
        demo = episode.parent / f"episode{case['demo_episode']}"
        if (Path(specification.episode_path).resolve() != episode.resolve()
                or Path(specification.demo_episode_path).resolve() != demo.resolve()
                or int(specification.frame) != case["frame"]
                or int(specification.demo_window_anchor) != case["demo_window_anchor"]):
            raise ValueError(f"Training/evaluation fixed case {index} does not match")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    collator = CustomCollator(512)
    rows = []
    for index in args.sample_indices:
        random.seed(index)
        np.random.seed(index)
        torch.manual_seed(index)
        batch = collator([dataset._get_single_item(index)])
        if any(batch["task_video_dropped"]) or not batch["context_mask"].any():
            raise RuntimeError("Fixed conditioning unexpectedly dropped demo or text")
        case = cases[index]
        qpos, _, _ = case["observed"]
        raw, clipped = target_pair(
            qpos, case["frame"], evaluator.max_action_len,
            *normalization_bounds(evaluator), evaluator._qpos_delta_columns,
            evaluator.qpos_delta_clip)
        for setting, steps, shift in SETTINGS:
            for seed in args.seeds:
                predictions = {}
                for variant in VARIANTS:
                    prediction, info, evidence = run_variant(
                        evaluator, case, batch, variant, steps, shift, seed)
                    predictions[variant] = prediction
                    rows.append({
                        "sample_index": index, "case": case["case"], "frame": case["frame"],
                        "motion_class": case["motion_class"], "setting": setting,
                        "steps": steps, "shift": shift, "seed": seed, "variant": variant,
                        "raw_qpos": score(prediction, raw, qpos[case["frame"]]),
                        "clip_aware": score(prediction, clipped, qpos[case["frame"]]),
                        "input_evidence": evidence, **info,
                    })
                    if variant == "dataset_reference":
                        rows[-1]["vs_both_replaced_action_max_abs"] = float(np.abs(
                            prediction - predictions["training_window_progress"]).max())
                    write_json(args.output_dir / "rows.json", rows)
                    write_json(args.output_dir / "summary.json", {
                        "checkpoint_dir": str(args.checkpoint_dir),
                        "case_file": str(args.fixed_cases),
                        "score": "standard_output_clamp_raw_and_clip_aware_targets",
                        "window_only_progress": "unchanged_original_standard_window_progress",
                        "seeds": args.seeds, "sample_indices": args.sample_indices,
                        "completed_runs": len(rows),
                        "expected_runs": len(args.sample_indices) * len(SETTINGS)
                        * len(args.seeds) * len(VARIANTS),
                        "results": summarize(rows),
                    })
                    logger.info("sample=%d %s seed=%d %s raw_mae=%.6f",
                                index, setting, seed, variant, rows[-1]["raw_qpos"]["mae_model"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
