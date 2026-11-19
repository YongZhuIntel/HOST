"""Test seed-dependent action modes across denoising step counts, without training."""
from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
import logging
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np
import torch

from diagnose_robotwin_xpu_sampling_variance import prediction_std
from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, joints_dict, load_prepared_episode
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from robotwin_motion_diagnostics import action_diagnostic, summarize_motion
from self_grounded_prediction.utils.stage1_checkpoint import file_sha256

logger = logging.getLogger(__name__)
STEPS = (1, 2, 5, 20)
SEEDS = (0, 1, 2, 3)
GROUPS = ("static", "medium", "large")


def select_cases(reference: Path, train_per_group: int = 20, selection_seed: int = 0) -> list[dict]:
    if train_per_group < 1:
        raise ValueError("train_per_group must be positive")
    cases = {}
    with reference.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["mode"] != "oracle" or row["seed"] != 0:
                continue
            key = (row["split"], row["episode"], row["frame"])
            if key in cases or row["motion_group"] not in GROUPS:
                raise ValueError(f"Duplicate or invalid reference case: {key}")
            cases[key] = {
                name: row[name] for name in
                ("split", "episode", "demo", "task", "frame", "motion_group", "mae_hold")
            }
    val = [row for key, row in sorted(cases.items()) if key[0] == "val"]
    if len(val) != 120 or len({row["episode"] for row in val}) != 20:
        raise ValueError("Expected 120 unique validation positions from 20 episodes")
    rng = np.random.default_rng(selection_seed)
    selected = list(val)
    for group in GROUPS:
        candidates = [row for key, row in sorted(cases.items())
                      if key[0] == "train" and row["motion_group"] == group]
        if len(candidates) < train_per_group:
            raise ValueError(f"Not enough training positions in {group}")
        selected.extend(candidates[int(index)] for index in
                        sorted(rng.choice(len(candidates), train_per_group, replace=False)))
    return sorted(selected, key=lambda row: (row["split"], row["episode"], row["frame"]))


def distribution(values) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite scalar measurements")
    return {
        "mean": float(values.mean()),
        **{f"p{q:02d}": float(np.percentile(values, q)) for q in (10, 25, 50, 75, 90)},
    }


def case_statistics(rows: list[dict]) -> dict:
    if len(rows) != len(SEEDS) or {row["seed"] for row in rows} != set(SEEDS):
        raise ValueError("Each case/step must have exactly four distinct seeds 0..3")
    if len({(row["split"], row["episode"], row["frame"], row["steps"]) for row in rows}) != 1:
        raise ValueError("Case statistics require one position and one step count")
    ordered = sorted(rows, key=lambda row: row["seed"])
    predictions = [np.asarray(row["prediction"]) for row in ordered]
    offsets = np.asarray([row["predicted_offset"] for row in ordered])
    ref = np.asarray(ordered[0]["reference_qpos"])[ARM_COLUMNS]
    pairwise = [float(np.abs(a[:, ARM_COLUMNS] - b[:, ARM_COLUMNS]).mean())
                for a, b in itertools.combinations(predictions, 2)]
    return {
        **{key: ordered[0][key] for key in ("split", "episode", "task", "frame", "steps", "motion_group")},
        "seed_offsets": offsets.tolist(),
        "offset_distribution": distribution(offsets),
        "offset_range": float(np.ptp(offsets)),
        "offset_std": float(offsets.std()),
        "seeds_stopped_at_0_025": int(np.count_nonzero(offsets <= 0.025)),
        "seeds_within_0_04": int(np.count_nonzero(offsets <= 0.04)),
        "seeds_moving_above_0_05": int(np.count_nonzero(offsets > 0.05)),
        "stop_move_coexist": bool(np.any(offsets <= 0.025) and np.any(offsets > 0.05)),
        "pairwise_action_mae": float(np.mean(pairwise)),
        "seed_mean_action_offset": float(np.abs(
            np.mean(predictions, axis=0)[:, ARM_COLUMNS] - ref).mean()),
        **prediction_std(predictions),
    }


def summarize(rows: list[dict]) -> dict:
    by_case = defaultdict(list)
    for row in rows:
        by_case[(row["split"], row["episode"], row["frame"], row["steps"])].append(row)
    if not by_case:
        raise ValueError("No experiment predictions")
    position_steps = defaultdict(set)
    for split, episode, frame, steps in by_case:
        position_steps[(split, episode, frame)].add(steps)
    if any(steps != set(STEPS) for steps in position_steps.values()):
        raise ValueError("Each position must have all 1/2/5/20 step settings")
    cases = [case_statistics(group) for _, group in sorted(by_case.items())]
    groups = []
    for split in sorted({row["split"] for row in rows}):
        for task in ("all", *sorted({row["task"] for row in rows if row["split"] == split})):
            for steps in STEPS:
                selected = [row for row in rows if row["split"] == split and row["steps"] == steps
                            and (task == "all" or row["task"] == task)]
                motion = summarize_motion(selected)
                for name in GROUPS:
                    subset = [row for row in selected if row["motion_group"] == name]
                    case_subset = [row for row in cases if row["split"] == split
                                   and row["steps"] == steps and row["motion_group"] == name
                                   and (task == "all" or row["task"] == task)]
                    entry = {"split": split, "task": task, "steps": steps, "motion_group": name,
                             "positions": len(case_subset), **motion[name]}
                    if subset:
                        entry.update(
                            offset_distribution=distribution([row["predicted_offset"] for row in subset]),
                            per_position_offset_median=distribution([
                                row["offset_distribution"]["p50"] for row in case_subset]),
                            per_position_offset_std=distribution([row["offset_std"] for row in case_subset]),
                            pairwise_action_mae=distribution([row["pairwise_action_mae"] for row in case_subset]),
                            arm_seed_std=distribution([row["arm_std_mean_rad"] for row in case_subset]),
                            stop_move_coexist_fraction=float(np.mean([row["stop_move_coexist"] for row in case_subset])),
                            stopped_seed_count_histogram={
                                str(count): sum(row["seeds_stopped_at_0_025"] == count for row in case_subset)
                                for count in range(5)},
                            moving_seed_count_histogram={
                                str(count): sum(row["seeds_moving_above_0_05"] == count for row in case_subset)
                                for count in range(5)},
                            offset_expert_ratio=float(np.mean([row["predicted_offset"] for row in subset])
                                                      / np.mean([row["mae_hold"] for row in subset]))
                            if np.mean([row["mae_hold"] for row in subset]) > 0 else None,
                            absolute_offset_expert_gap=distribution([
                                abs(row["predicted_offset"] - row["mae_hold"]) for row in subset]),
                        )
                    groups.append(entry)
    # Pair by physical observation and seed, never compare unrelated group averages.
    indexed = {(row["split"], row["episode"], row["frame"], row["seed"], row["steps"]): row for row in rows}
    deltas = []
    for split in sorted({row["split"] for row in rows}):
        for name in GROUPS:
            for steps in STEPS[1:]:
                subset = [row for row in rows if row["split"] == split
                          and row["motion_group"] == name and row["steps"] == steps]
                if not subset:
                    continue
                paired = [(row, indexed[(split, row["episode"], row["frame"], row["seed"], 1)])
                          for row in subset]
                deltas.append({
                    "split": split, "motion_group": name, "steps": steps,
                    "offset_minus_1step": distribution([a["predicted_offset"] - b["predicted_offset"] for a, b in paired]),
                    "mae_minus_1step": distribution([a["mae_model"] - b["mae_model"] for a, b in paired]),
                })
    return {"groups": groups, "case_seed_statistics": cases, "paired_vs_1step": deltas}


def run_case(evaluator, case: dict, observed, instruction: str, stream) -> list[dict]:
    qpos, frames, progress = observed
    frame = case["frame"]
    evidence = []
    original = evaluator.model.infer_joint

    def capture(**kwargs):
        override = kwargs.get("progress_override")
        if override is None:
            raise RuntimeError("Experiment requires fixed clean oracle progress")
        evidence.append((tuple(evaluator.current_video_indices), override.detach().cpu().tolist()))
        return original(**kwargs)

    rows = []
    with patch.object(evaluator.model, "infer_joint", capture):
        for steps in STEPS:
            for seed in SEEDS:
                end = min(frame + 24, len(qpos) - 1)
                before = len(evidence)
                start = time.monotonic()
                prediction = evaluator.infer_real(
                    observations={view: frames[view][frame] for view in VIEWS},
                    joints=joints_dict(qpos[frame]), instruction=instruction,
                    seed=seed, num_inference_steps=steps,
                    oracle_progress=(float(progress[frame]), float(progress[end])))
                if len(evidence) != before + 1 or evidence[-1] != evidence[0]:
                    raise RuntimeError("Window/progress inputs differ across settings or seeds")
                if np.shape(prediction["action_raw"]) != (24, 14):
                    raise ValueError("Expected 24x14 decoded actions")
                row = action_diagnostic(prediction["action_raw"], qpos, frame)
                if row["motion_group"] != case["motion_group"] or not np.isclose(
                        row["mae_hold"], case["mae_hold"], rtol=0, atol=1e-7):
                    raise ValueError("Reference group or expert target no longer matches dataset")
                row.update(
                    **{key: case[key] for key in ("split", "episode", "demo", "task", "frame")},
                    steps=steps, seed=seed, video_indices=list(evidence[-1][0]),
                    progress_override=evidence[-1][1], seconds=time.monotonic() - start)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--reference-actions", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-group", type=int, default=20)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    args = parser.parse_args()
    if args.train_per_group < 1 or args.selection_seed < 0:
        parser.error("Use positive train-per-group and nonnegative selection-seed")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if json.loads((args.checkpoint_dir / "complete.json").read_text())["step"] != 4154:
        raise ValueError("This experiment requires step_4154")
    cases = select_cases(args.reference_actions, args.train_per_group, args.selection_seed)
    for row in cases:
        for key in ("episode", "demo"):
            if not Path(row[key]).resolve().is_relative_to((args.data_dir / row["split"]).resolve()):
                raise ValueError(f"Reference {key} is outside the requested data split")
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode="training_dtw", task_window_anchor=3)
    if evaluator.max_action_len != 24 or evaluator.frames != 2:
        raise ValueError("Expected a two-frame, 24-action checkpoint")
    evaluator.model.num_inference_steps_progress = 1
    args.output_dir.mkdir(parents=True)
    metadata = {
        "checkpoint_dir": str(args.checkpoint_dir), "data_dir": str(args.data_dir),
        "checkpoint_config_sha256": file_sha256(args.checkpoint_dir / "config.yaml"),
        "reference_actions": str(args.reference_actions),
        "reference_actions_sha256": file_sha256(args.reference_actions),
        "steps": list(STEPS), "seeds": list(SEEDS), "selection_seed": args.selection_seed,
        "positions": len(cases), "expected_predictions": len(cases) * len(STEPS) * len(SEEDS),
        "conditioning": "fixed oracle window and clean progress; action/video steps vary together",
        "action_scheduler": dict(evaluator.config.model.action_scheduler),
        "normalization_mapping_dir": evaluator.joint_action_mapping_dir,
        "mapping_sha256": {
            str(path): file_sha256(path)
            for directory in {evaluator.joint_action_mapping_dir, evaluator.cam_mapping_dir}
            for path in sorted(Path(directory).glob("*.json"))
        },
        "cases": cases,
    }
    write_json(args.output_dir / "metadata.json", metadata)
    rows = []
    episodes = defaultdict(list)
    for case in cases:
        episodes[case["episode"]].append(case)
    with (args.output_dir / "actions.jsonl").open("x") as stream:
        for episode, selected in episodes.items():
            path = Path(episode)
            observed = load_prepared_episode(path)
            instruction = (path / "instruction.txt").read_text().strip()
            demo_path = None
            demo = None
            for case in selected:
                if case["demo"] != demo_path:
                    demo_path = case["demo"]
                    demo = load_prepared_episode(Path(demo_path))
                evaluator.set_task_video_frames(demo[1], aligned_progress=demo[2])
                rows.extend(run_case(evaluator, case, observed, instruction, stream))
                logger.info("Completed %d/%d predictions: %s frame=%d",
                            len(rows), metadata["expected_predictions"], episode, case["frame"])
    if len(rows) != metadata["expected_predictions"]:
        raise RuntimeError("Incomplete experiment prediction count")
    write_json(args.output_dir / "summary.json", {**metadata, **summarize(rows)})
    logger.info("Sampling-mixture experiment complete: %s", args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
