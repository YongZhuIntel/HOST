"""Diagnose progress prediction on frame-grid episodes and real training samples."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import os
from pathlib import Path
import random
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np
import torch
from hydra.utils import instantiate

from evaluate_robotwin_xpu_openloop import joints_dict, load_prepared_episode
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator
from self_grounded_prediction.datasets.custom.task_video_alignment import map_window_progress

logger = logging.getLogger(__name__)
PROGRESS_STEPS = (1, 10)


def frame_grid(frame_count: int, stride: int) -> list[int]:
    if frame_count < 1 or stride < 1:
        raise ValueError("frame_count and stride must be positive")
    return list(range(0, frame_count, stride))


def leading_boundary_fill_frames(video_indices: list[int]) -> int:
    if not video_indices or video_indices[0] != 0:
        return 0
    leading_zeros = 0
    for index in video_indices:
        if index != 0:
            break
        leading_zeros += 1
    return max(leading_zeros - 1, 0)


def progress_errors(predicted: list[float], expected: list[float]) -> tuple[float, float]:
    if len(predicted) != 2 or len(expected) != 2:
        raise ValueError("Progress predictions and targets must each contain two values")
    if not np.isfinite(predicted).all() or not np.isfinite(expected).all():
        raise ValueError("Progress predictions and targets must be finite")
    return abs(predicted[0] - expected[0]), abs(predicted[1] - expected[1])


def _write_jsonl(stream, row: dict) -> None:
    stream.write(json.dumps(row, sort_keys=True) + "\n")
    stream.flush()


def _summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(
            row["source"], row["frame"], row["anchor"],
            row["leading_boundary_fill_frames"], row["progress_steps"],
        )].append(row)
    result = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(
            -1 if value is None else value for value in item[0])):
        result.append({
            "source": key[0],
            "frame": key[1],
            "anchor": key[2],
            "leading_boundary_fill_frames": key[3],
            "progress_steps": key[4],
            "samples": len(group),
            "local_start_mae": statistics.mean(row["local_start_abs_error"] for row in group),
            "local_end_mae": statistics.mean(row["local_end_abs_error"] for row in group),
            "global_end_mae": statistics.mean(
                row["global_end_abs_error"] for row in group if "global_end_abs_error" in row
            ) if any("global_end_abs_error" in row for row in group) else None,
        })
    return result


def _paired_step_summary(rows: list[dict]) -> list[dict]:
    pairs: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        identity = (
            row["source"], row.get("sample_index", row.get("episode")), row["frame"],
            row["anchor"], row["leading_boundary_fill_frames"],
        )
        pairs[identity][row["progress_steps"]] = row
    result = []
    for source in sorted({identity[0] for identity in pairs}):
        complete = [
            pair for identity, pair in pairs.items()
            if identity[0] == source and all(steps in pair for steps in PROGRESS_STEPS)
        ]
        if not complete:
            continue
        summary = {"source": source, "paired_samples": len(complete)}
        for field in ("local_start_abs_error", "local_end_abs_error"):
            one = statistics.mean(pair[1][field] for pair in complete)
            ten = statistics.mean(pair[10][field] for pair in complete)
            summary[f"{field}_1_step"] = one
            summary[f"{field}_10_steps"] = ten
            summary[f"{field}_10_minus_1"] = ten - one
        result.append(summary)
    return result


def _load_training_episodes(data_dir: Path):
    paths_file = data_dir / "train" / f"{DATASET}_video_paths.json"
    paths = json.loads(paths_file.read_text())
    if len(paths) != 8 or len(set(paths)) != 8:
        raise ValueError(f"Expected eight distinct training episodes in {paths_file}")
    episodes = {}
    for path in sorted(map(Path, paths)):
        episodes[path.resolve()] = load_prepared_episode(path)
    return episodes


def _load_case_metadata(episode: Path):
    peers = json.loads((episode / "task_paths.json").read_text()).get("same", [])
    if len(peers) != 1:
        raise ValueError(f"Expected one same-task demonstration for {episode}, got {peers}")
    demo = Path(peers[0]).resolve()
    instruction = (episode / "instruction.txt").read_text().strip()
    return demo, instruction


def _run_oracle_grid(evaluator, episodes, output_stream, anchors: list[int], seed: int):
    rows = []
    for episode_path, observed in episodes.items():
        qpos, observations, observed_progress = observed
        demo_path, instruction = _load_case_metadata(episode_path)
        if demo_path not in episodes:
            raise ValueError(f"Demonstration is not in the loaded training episodes: {demo_path}")
        demo_progress = episodes[demo_path][2]
        evaluator.set_task_video_frames(episodes[demo_path][1], aligned_progress=demo_progress)
        for frame in frame_grid(len(qpos), evaluator.max_action_len):
            end_frame = min(frame + evaluator.max_action_len, len(observed_progress) - 1)
            oracle = (float(observed_progress[frame]), float(observed_progress[end_frame]))
            for anchor in anchors:
                evaluator.task_window_anchor = anchor
                for steps in PROGRESS_STEPS:
                    evaluator.model.num_inference_steps_progress = steps
                    prediction = evaluator.infer_real(
                        observations={view: observations[view][frame] for view in VIEWS},
                        joints=joints_dict(qpos[frame]), instruction=instruction,
                        seed=seed, num_inference_steps=1, oracle_progress=oracle,
                        predict_progress_with_oracle_window=True,
                    )
                    expected = evaluator._training_window_progress.tolist()
                    predicted = [
                        prediction["predicted_start_progress"],
                        prediction["predicted_progress"],
                    ]
                    start_error, end_error = progress_errors(predicted, expected)
                    mapped = map_window_progress(
                        demo_progress, evaluator.current_video_indices, predicted,
                    )
                    row = {
                        "source": "oracle_eval",
                        "episode": str(episode_path),
                        "demo_episode": str(demo_path),
                        "frame": frame,
                        "observed_progress": oracle,
                        "anchor": anchor,
                        "progress_steps": steps,
                        "expected_local_progress": expected,
                        "predicted_local_progress": predicted,
                        "local_start_abs_error": start_error,
                        "local_end_abs_error": end_error,
                        "global_end_abs_error": abs(mapped[1] - oracle[1]),
                        "video_indices": list(evaluator.current_video_indices),
                        "leading_boundary_fill_frames": leading_boundary_fill_frames(
                            list(evaluator.current_video_indices)
                        ),
                        "seed": seed,
                    }
                    rows.append(row)
                    _write_jsonl(output_stream, row)
                logger.info("%s frame=%d anchor=%d done", episode_path.name, frame, anchor)
    return rows


def _capture_training_sample(dataset, index: int, sample_seed: int):
    random.seed(sample_seed)
    np.random.seed(sample_seed)
    torch.manual_seed(sample_seed)
    captured = {}
    original_random_frames = dataset.random_frames_to_tensor
    original_task_frames = dataset.load_task_video_frames

    def capture_random_frames(*args, **kwargs):
        result = original_random_frames(*args, **kwargs)
        captured["agent_start_idx"] = int(result[1])
        captured["agent_frame_indices"] = list(map(int, result[2]))
        return result

    def capture_task_frames(*args, **kwargs):
        result = original_task_frames(*args, **kwargs)
        captured.update({
            "anchor": int(kwargs["anchor_frame"]),
            "max_frames": int(kwargs["max_frames"]),
            "task_episode": result[2],
            "sampled_keyframes": list(map(int, result[3])),
            "video_indices": list(map(int, result[7])),
            "frame_start_progress": float(result[8]),
            "frame_end_progress": float(result[9]),
        })
        return result

    dataset.random_frames_to_tensor = capture_random_frames
    dataset.load_task_video_frames = capture_task_frames
    try:
        sample = dataset[index]
    finally:
        dataset.random_frames_to_tensor = original_random_frames
        dataset.load_task_video_frames = original_task_frames
    if not captured or sample is None:
        raise RuntimeError(f"Could not capture a valid training sample at dataset index {index}")
    return sample, captured


def _run_training_samples(evaluator, data_dir: Path, output_stream, samples_per_episode: int,
                         seed: int):
    dataset = instantiate(evaluator.config.data.train)
    if len(dataset) != 8:
        raise ValueError(f"Expected eight training episodes in the checkpoint dataset, got {len(dataset)}")
    configured_data_path = Path(evaluator.config.data.train.data_path)
    if configured_data_path.resolve() != (data_dir / "train" / f"{DATASET}_video_paths.json").resolve():
        raise ValueError(
            "The supplied data directory must match the step_2404 training dataset; "
            f"config has {configured_data_path}, CLI selected {data_dir}"
        )
    collate = CustomCollator(context_len=int(evaluator.config.data.train.context_len))
    rows = []
    sample_number = 0
    for episode_index in range(len(dataset)):
        for repetition in range(samples_per_episode):
            sample_seed = seed + sample_number
            sample, captured = _capture_training_sample(dataset, episode_index, sample_seed)
            batch = collate([sample])
            if batch is None:
                raise RuntimeError(f"Training sample {sample_number} was filtered by its collator")
            ground_truth = (batch["progress_gt"][0] * 2.0 - 1.0).tolist()
            for steps in PROGRESS_STEPS:
                evaluator.model.num_inference_steps_progress = steps
                result = evaluator.model.infer_joint(
                    prompt=None,
                    input_image=batch["video"][:, :, 0].to(
                        device=evaluator.model.device, dtype=evaluator.model.torch_dtype,
                    ),
                    num_video_frames=int(batch["video"].shape[2]),
                    action_horizon=evaluator.max_action_len,
                    context=batch["context"].to(
                        device=evaluator.model.device, dtype=evaluator.model.torch_dtype,
                    ),
                    context_mask=batch["context_mask"].to(device=evaluator.model.device),
                    proprio=batch["proprio"].to(
                        device=evaluator.model.device, dtype=evaluator.model.torch_dtype,
                    ).squeeze(1),
                    task_video=batch["task_video"].to(
                        device=evaluator.model.device, dtype=evaluator.model.torch_dtype,
                    ),
                    num_inference_steps=1,
                    seed=seed,
                    test_action_with_infer_action=False,
                    task_video_dropped=bool(batch["task_video_dropped"][0]),
                    progress_override=None,
                )
                predicted = result["progress"].tolist()
                start_error, end_error = progress_errors(predicted, ground_truth)
                agent_image_dir = Path(batch["agent_episode_dir"][0])
                episode_dir = (
                    agent_image_dir.parent if agent_image_dir.name in VIEWS else agent_image_dir
                )
                row = {
                    "source": "training_sample",
                    "sample_index": sample_number,
                    "episode": str(episode_dir),
                    "agent_image_dir": str(agent_image_dir),
                    "task_episode": captured["task_episode"],
                    "frame": captured["agent_frame_indices"][0],
                    "agent_start_idx": captured["agent_start_idx"],
                    "agent_frame_indices": captured["agent_frame_indices"],
                    "anchor": captured["anchor"],
                    "max_frames": captured["max_frames"],
                    "sampled_keyframes": captured["sampled_keyframes"],
                    "progress_steps": steps,
                    "expected_local_progress": ground_truth,
                    "predicted_local_progress": predicted,
                    "local_start_abs_error": start_error,
                    "local_end_abs_error": end_error,
                    "video_indices": captured["video_indices"],
                    "leading_boundary_fill_frames": leading_boundary_fill_frames(
                        captured["video_indices"]
                    ),
                    "sample_seed": sample_seed,
                    "inference_seed": seed,
                }
                rows.append(row)
                _write_jsonl(output_stream, row)
            sample_number += 1
            logger.info("training sample %d/%d done", sample_number, len(dataset) * samples_per_episode)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_overfit4_rms"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--anchors", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--samples-per-episode", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--training-only", action="store_true",
        help="Append training-sample results to an existing oracle-only rows.jsonl",
    )
    args = parser.parse_args()
    if args.device != "xpu:0" or args.text_device != "xpu:1":
        parser.error("This diagnostic reserves xpu:0 for inference and xpu:1 for text encoding")
    rows_path = args.output_dir / "rows.jsonl"
    prior_oracle_rows = []
    if args.training_only:
        if not args.output_dir.is_dir() or not rows_path.is_file():
            parser.error("--training-only requires an existing output directory with rows.jsonl")
        with rows_path.open() as stream:
            prior_oracle_rows = [json.loads(line) for line in stream if line.strip()]
        if not prior_oracle_rows or any(row.get("source") != "oracle_eval"
                                        for row in prior_oracle_rows):
            parser.error("--training-only requires rows.jsonl to contain only completed oracle rows")
    elif args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if (not args.anchors or len(set(args.anchors)) != len(args.anchors)
            or any(anchor < 1 for anchor in args.anchors)):
        parser.error("--anchors must contain unique positive integers")
    if args.samples_per_episode < 1 or args.seed < 0:
        parser.error("--samples-per-episode must be positive and --seed nonnegative")
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(args.model_root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1",
        HF_HOME=str(args.model_root / ".cache/huggingface"),
        TORCH_HOME=str(args.model_root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    episodes = {} if args.training_only else _load_training_episodes(args.data_dir)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
        task_window_mode="training_dtw", task_window_anchor=args.anchors[0],
    )
    if (evaluator.frames != 2 or evaluator.max_action_len != 24
            or evaluator.task_max_frames[len(VIEWS)][1] != 6
            or not evaluator.model.use_noisy_progress_group):
        raise ValueError("Checkpoint does not match the step_2404 progress-diagnostic setup")
    if any(anchor > evaluator.task_max_frames[len(VIEWS)][1] - evaluator.frames
           for anchor in args.anchors):
        raise ValueError("Every anchor must fit the configured six-keyframe window")

    if not args.training_only:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    with rows_path.open("a" if args.training_only else "x") as output_stream:
        oracle_rows = prior_oracle_rows
        if not args.training_only:
            oracle_rows = _run_oracle_grid(evaluator, episodes, output_stream, args.anchors, args.seed)
        training_rows = _run_training_samples(
            evaluator, args.data_dir, output_stream, args.samples_per_episode, args.seed,
        )
    summaries = _summarize(oracle_rows + training_rows)
    write_json(args.output_dir / "summary.json", {
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_dir": str(args.data_dir),
        "data_config_path": str(evaluator.config.data.train.data_path),
        "oracle_frames": "every 24 frames, including the final position before episode end",
        "anchors": args.anchors,
        "progress_steps": list(PROGRESS_STEPS),
        "action_video_inference_steps": 1,
        "training_samples_per_episode": args.samples_per_episode,
        "training_sample_count": len(training_rows) // len(PROGRESS_STEPS),
        "oracle_call_count": len(oracle_rows),
        "oracle_position_count": len({
            (row["episode"], row["frame"]) for row in oracle_rows
        }),
        "training_call_count": len(training_rows),
        "grouped_results": summaries,
        "paired_step_comparison": _paired_step_summary(oracle_rows + training_rows),
    })
    logger.info("Wrote %d oracle and %d training-sample rows to %s",
                len(oracle_rows), len(training_rows), args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
