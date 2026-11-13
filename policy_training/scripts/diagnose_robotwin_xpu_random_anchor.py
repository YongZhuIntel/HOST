"""Paired open-loop and demo-zero evaluation on fixed and reproducible random frames."""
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

import numpy as np
import torch

from diagnose_robotwin_xpu_sampling_confirmation import run_prediction, score, target_pair
from diagnose_robotwin_xpu_sampling_variance import load_fixed_cases
from evaluate_robotwin_xpu_openloop import ARM_COLUMNS
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json


def make_cases(fixed_path: Path, data_dir: Path, seed: int, per_episode: int) -> dict:
    fixed = json.loads(fixed_path.read_text())["cases"]
    if len(fixed) != 8 or per_episode < 1:
        raise ValueError("Expected eight fixed cases and at least one random frame per episode")
    rng = random.Random(seed)
    paths = json.loads((data_dir / "train/robotwin_aloha_joint_video_paths.json").read_text())
    if len(paths) != 8 or len(set(paths)) != 8:
        raise ValueError("Expected eight distinct training episodes")
    result = [dict(case, selection="fixed") for case in fixed]
    for path in sorted(map(Path, paths)):
        episodes = json.loads((path / "task_paths.json").read_text())["same"]
        if len(episodes) != 1:
            raise ValueError(f"Expected one same-task demo for {path}")
        demo = Path(episodes[0])
        if demo.parent != path.parent or not demo.name.startswith("episode"):
            raise ValueError(f"Unexpected demonstration for {path}: {demo}")
        frames = json.loads((path / f"{path.name}.json").read_text())["data"]
        eligible = list(range(len(frames) - 24))
        if len(eligible) < per_episode:
            raise ValueError(f"Not enough full action windows in {path}")
        for frame in rng.sample(eligible, per_episode):
            result.append({"selection": "random", "task": path.parent.name,
                           "episode": int(path.name.removeprefix("episode")),
                           "demo_episode": int(demo.name.removeprefix("episode")), "frame": frame})
    return {"description": "Fixed cases plus reproducible random full-window frames",
            "random_seed": seed, "random_per_episode": per_episode, "cases": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-cases", action="store_true")
    parser.add_argument("--fixed-cases", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs/robotwin_xpu_memory_test_cases.json")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--frame-seed", type=int, default=42)
    parser.add_argument("--per-episode", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--sample-indices", type=int, nargs="+",
                        help="Evaluate only these indices from the case file")
    args = parser.parse_args()
    if args.make_cases:
        if args.cases.exists():
            raise FileExistsError(args.cases)
        write_json(args.cases, make_cases(args.fixed_cases, args.data_dir, args.frame_seed, args.per_episode))
        return
    if args.checkpoint_dir is None or args.output_dir is None:
        parser.error("--checkpoint-dir and --output-dir are required for evaluation")
    if not args.seeds or any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique nonnegative integers")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(args.model_root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1",
        HF_HOME=str(args.model_root / ".cache/huggingface"),
        TORCH_HOME=str(args.model_root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    specs = json.loads(args.cases.read_text())["cases"]
    cases = load_fixed_cases(args.cases, args.data_dir, 0.05)
    indices = args.sample_indices if args.sample_indices is not None else list(range(len(cases)))
    if len(set(indices)) != len(indices) or any(index < 0 or index >= len(cases) for index in indices):
        parser.error("--sample-indices must be unique valid case indices")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode="training_dtw", task_window_anchor=3)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in indices:
        spec, case = specs[index], cases[index]
        frame = case["frame"]
        qpos = case["observed"][0]
        raw, clipped = target_pair(qpos, frame, evaluator.max_action_len, evaluator.norm_low,
                                   evaluator.norm_high, evaluator._qpos_delta_columns,
                                   evaluator.qpos_delta_clip)
        for seed in args.seeds:
            for steps in (1, 2):
                normal, _ = run_prediction(evaluator, case, steps, 5.0, seed)
                infer = evaluator.model.infer_joint

                def zero_demo(**kwargs):
                    kwargs["task_video"] = torch.zeros_like(kwargs["task_video"])
                    return infer(**kwargs)

                with patch.object(evaluator.model, "infer_joint", zero_demo):
                    zero, _ = run_prediction(evaluator, case, steps, 5.0, seed)
                rows.append({
                    "sample_index": index, "selection": spec["selection"], "case": case["case"],
                    "frame": frame, "seed": seed, "steps": steps, "shift": 5.0,
                    "normal": score(normal, raw, qpos[frame]),
                    "zero_demo": score(zero, raw, qpos[frame]),
                    "normal_clip_aware": score(normal, clipped, qpos[frame]),
                    "zero_clip_aware": score(zero, clipped, qpos[frame]),
                    "arm_output_change": float(np.abs(normal[:, ARM_COLUMNS] - zero[:, ARM_COLUMNS]).mean()),
                })
                write_json(args.output_dir / "rows.json", rows)
                logging.info("%s frame=%d seed=%d steps=%d paired", case["case"], frame, seed, steps)
    summaries = []
    for selection in ("fixed", "random"):
        for steps in (1, 2):
            selected = [r for r in rows if r["selection"] == selection and r["steps"] == steps]
            if not selected:
                continue
            summaries.append({
                "selection": selection, "steps": steps, "runs": len(selected),
                "normal_arm_mae": statistics.mean(r["normal"]["mae_model"] for r in selected),
                "zero_demo_arm_mae": statistics.mean(r["zero_demo"]["mae_model"] for r in selected),
                "paired_arm_mae_delta": statistics.mean(
                    r["zero_demo"]["mae_model"] - r["normal"]["mae_model"] for r in selected),
                "zero_demo_worse_runs": sum(
                    r["zero_demo"]["mae_model"] > r["normal"]["mae_model"] for r in selected),
                "arm_output_change": statistics.mean(r["arm_output_change"] for r in selected),
                "normal_gripper_mae": statistics.mean(r["normal"]["gripper_mae_model"] for r in selected),
                "zero_demo_gripper_mae": statistics.mean(r["zero_demo"]["gripper_mae_model"] for r in selected),
            })
    write_json(args.output_dir / "summary.json", {
        "checkpoint_dir": str(args.checkpoint_dir), "case_file": str(args.cases),
        "seeds": args.seeds, "sample_indices": indices, "results": summaries})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
