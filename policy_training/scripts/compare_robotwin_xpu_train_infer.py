"""Compare training-time and evaluator-built inputs for the same RoboTwin frames.

Training losses keep falling while open-loop error on the very same training episodes does
not, which points at a train/inference mismatch. For several training samples this script:
  1. runs inference on the dataset's own inputs (the exact tensors training uses) and scores
     the predicted chunk against the training target (arm joints, radians);
  2. rebuilds the current image, qpos proprio and text context with the evaluator's
     preprocessing for the same episode frame and reports the tensor differences;
  3. swaps one evaluator-built input at a time into the dataset inputs and re-scores, plus
     controls: another sampling seed and ground-truth progress.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
from PIL import Image
import torch

from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, joints_dict, path_targets
from prepare_robotwin_xpu_data import DATASET, KEYS, VIEWS, write_json
import self_grounded_prediction.datasets.custom.mydatasets as mydatasets

logger = logging.getLogger(__name__)


def tensor_diff(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    reference, candidate = reference.detach().float().cpu(), candidate.detach().float().cpu()
    if reference.shape != candidate.shape:
        return {"shape_mismatch": [list(reference.shape), list(candidate.shape)]}
    error = (reference - candidate).abs()
    return {"max_abs": error.max().item(), "mean_abs": error.mean().item(),
            "reference_absmean": reference.abs().mean().item()}


def source_frame_index(path: str, fallback: int) -> int:
    if path.startswith("video://"):
        parts = path.split("::")
        if len(parts) > 1:
            return int(parts[1])
    try:
        return int(Path(path).stem)
    except ValueError:
        return fallback


def masked_mse(targets: np.ndarray, prediction: np.ndarray, dimension_mask: np.ndarray) -> float:
    if targets.shape[-1] != dimension_mask.size or prediction.shape != targets.shape:
        raise ValueError(
            f"Baseline shapes do not match: targets={targets.shape}, prediction={prediction.shape}, "
            f"dimension_mask={dimension_mask.shape}"
        )
    valid = np.broadcast_to(dimension_mask.astype(bool), targets.shape)
    if not valid.any():
        raise ValueError("Action dimension mask contains no valid dimensions")
    return float(np.square(targets[valid] - prediction[valid]).mean())


def training_action_targets(dataset, horizon: int, span: int) -> np.ndarray:
    """Enumerate all valid fixed-span training targets without decoding video frames."""
    rows = []
    for index in range(len(dataset)):
        scene = dataset._construct_json_item(index, forced_views=VIEWS)
        actions = scene.get("action")
        ep_raw = scene.get("_ep_raw")
        if actions is None or ep_raw is None:
            raise RuntimeError(f"Training episode {index} has no raw actions or normalization metadata")
        window_frames = span * int(dataset.T)
        if len(actions) < window_frames:
            raise ValueError(
                f"Training episode {index} has {len(actions)} frames, not enough for "
                f"sampling window={window_frames}"
            )
        for start in range(len(actions) - window_frames + 1):
            target = path_targets(actions, start, horizon, span)
            normalized = dataset._normalize_qpos_delta_actions(target, actions[start], ep_raw)
            rows.append(normalized)
    if not rows:
        raise ValueError("No valid fixed-span action targets were found")
    return np.stack(rows)


def task_video_alignment(dataset, evaluator, task_call, training_tensor, progress_start):
    task_views, _, selected_path, sampled_indices, _, _, _, video_indices, _, _ = task_call
    if task_views is None or selected_path is None or len(video_indices) == 0:
        raise RuntimeError("Dataset task-video loader did not return a usable demo window")

    rebuilt_views = [[np.asarray(frame) for frame in view_frames] for view_frames in task_views]
    reconstructed = dataset._frames_to_video_tensor(rebuilt_views)
    reconstruction_diff = tensor_diff(training_tensor, reconstructed)

    video_info = dataset._parse_video_path(selected_path, dataset_name=DATASET)
    frames_by_view = {}
    for view in VIEWS:
        files = dataset._get_files(video_info, view)
        if not files:
            raise RuntimeError(f"Could not resolve evaluation demo frames for {selected_path!r}, view={view}")
        loaded, _ = dataset._load_task_frames(
            files, list(range(len(files))), dataset_name=DATASET,
        )
        if loaded is None:
            raise RuntimeError(f"Could not load evaluation demo frames for {selected_path!r}, view={view}")
        frames_by_view[view] = [np.asarray(frame) for frame in loaded]

    progress_info = dataset.load_progress_info(
        dataset._get_files(video_info, VIEWS[0]), dataset_name=DATASET,
    )
    if progress_info is None:
        raise RuntimeError(f"No DTW progress metadata for demo episode {selected_path!r}")
    ordered_progress = [
        float(progress_info[key])
        for key in sorted(progress_info, key=int)
    ]
    if len(ordered_progress) != len(frames_by_view[VIEWS[0]]):
        raise ValueError(
            f"Demo has {len(frames_by_view[VIEWS[0]])} frames but "
            f"{len(ordered_progress)} aligned progress values"
        )
    evaluator.set_task_video_frames(frames_by_view, aligned_progress=ordered_progress)
    sampled_progress_idx = int(round(float(progress_start) * max(len(video_indices) - 1, 1)))
    selected_source_frame = int(video_indices[sampled_progress_idx])
    if not 0 <= selected_source_frame < len(ordered_progress):
        raise ValueError(
            f"Aligned task frame {selected_source_frame} is outside progress metadata "
            f"of length {len(ordered_progress)}"
        )
    selected_global_progress = ordered_progress[selected_source_frame]
    evaluator.predicted_task_frame_idx = evaluator._nearest_task_frame(selected_global_progress)
    eval_window = evaluator._get_task_video_window(evaluator.task_max_frames[len(VIEWS)][1])
    if eval_window is None:
        raise RuntimeError("Evaluator did not produce a task-video window")
    eval_indices = list(evaluator.current_video_indices)
    train_indices = [int(index) for index in video_indices]
    return {
        "selected_path": str(selected_path),
        "selected_source_frame": selected_source_frame,
        "selected_global_progress": selected_global_progress,
        "sampled_keyframe_indices": [int(index) for index in sampled_indices],
        "dataset_video_indices": train_indices,
        "evaluator_video_indices": eval_indices,
        "indices_match": train_indices == eval_indices,
        "dataset_tensor_reconstruction": reconstruction_diff,
        "evaluator_window_tensor": tensor_diff(training_tensor, eval_window),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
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
    dataset = instantiate(evaluator.config.data.train)
    collator = mydatasets.CustomCollator(512)

    picked = []
    task_video_calls = []
    original_random_frames = mydatasets.CustomDataset.random_frames_to_tensor

    def frame_spy(self, *spy_args, **spy_kwargs):
        result = original_random_frames(self, *spy_args, **spy_kwargs)
        views_paths = spy_kwargs.get("views_paths", spy_args[0] if spy_args else None)
        if views_paths is None:
            raise RuntimeError("Could not capture the sampled agent-frame paths")
        positions = [int(value) for value in result[2]]
        primary_paths = views_paths[0]
        picked.append({
            "positions": positions,
            "paths": [primary_paths[position] for position in positions],
            "all_frame_ids": [
                source_frame_index(str(path), position)
                for position, path in enumerate(primary_paths)
            ],
        })
        return result

    mydatasets.CustomDataset.random_frames_to_tensor = frame_spy
    original_task_loader = dataset.load_task_video_frames

    def task_video_spy(*spy_args, **spy_kwargs):
        result = original_task_loader(*spy_args, **spy_kwargs)
        task_video_calls.append(result)
        return result

    dataset.load_task_video_frames = task_video_spy
    action_chunks = []
    original_normalizer = dataset._normalize_qpos_delta_actions

    def action_spy(action_chunk, reference, ep_raw):
        action_chunks.append(np.asarray(action_chunk).copy())
        return original_normalizer(action_chunk, reference, ep_raw)

    dataset._normalize_qpos_delta_actions = action_spy
    low, high = evaluator.norm_low, evaluator.norm_high

    def to_radians(normalized: np.ndarray) -> np.ndarray:
        return 0.5 * (normalized[:, :len(low)] + 1.0) * (high - low) + low

    def infer(image, proprio, context, mask, task_video, seed, progress=None):
        result = model.infer_joint(
            prompt=None, input_image=image.to(model.device), num_video_frames=5,
            action_horizon=evaluator.max_action_len, context=context.to(model.device),
            context_mask=mask.to(model.device), proprio=proprio, task_video=task_video,
            num_inference_steps=evaluator.diffusion_steps, seed=seed,
            test_action_with_infer_action=False, task_video_dropped=False, progress_override=progress,
        )
        return result["action"].numpy(), result["progress"].numpy()

    rows = []
    sampled_action_targets = []
    for index in range(args.samples):
        random.seed(args.seed + index)
        np.random.seed(args.seed + index)
        torch.manual_seed(args.seed + index)
        picked.clear()
        task_video_calls.clear()
        action_chunks.clear()
        batch = collator([dataset._get_single_item(index % len(dataset))])
        frame_positions = picked[-1]["positions"]
        frame_ids = [source_frame_index(path, position)
                     for position, path in zip(frame_positions, picked[-1]["paths"])]
        if len(frame_positions) < 2:
            raise RuntimeError(f"Expected at least two sampled agent frames, got {frame_positions}")
        if not action_chunks:
            raise RuntimeError("Dataset did not normalize a qpos-delta action target")
        frame = frame_ids[0]
        episode = Path(batch["agent_episode_dir"][0]).parent
        target = batch["action"][0].numpy()
        sampled_action_targets.append(target.copy())
        target_rad = to_radians(target)[:, ARM_COLUMNS]
        hold_mae = float(np.abs(target_rad).mean())   # predicting zero offset = holding the pose
        span = frame_positions[-1] - frame_positions[0]

        image = batch["video"][:, :, 0]
        proprio = batch["proprio"].reshape(1, -1)
        context, mask = batch["context"], batch["context_mask"]
        task_video = batch["task_video"][0]

        def score(prediction):
            return float(np.abs(to_radians(prediction)[:, ARM_COLUMNS] - target_rad).mean())

        # Evaluator-built inputs for the same frame.
        rows_json = json.loads((episode / f"{episode.name}.json").read_text())["data"]
        qpos = np.stack([
            np.concatenate([np.atleast_1d(row[key]) for key in KEYS]).astype(np.float32)
            for row in rows_json
        ])
        filtered_qpos = qpos[np.asarray(picked[-1]["all_frame_ids"], dtype=int)]
        dataset_gt = path_targets(
            filtered_qpos, frame_positions[0], target.shape[0], span,
        )
        openloop_gt = path_targets(
            qpos, frame, target.shape[0], frame_ids[-1] - frame_ids[0],
        )
        raw_training_target = action_chunks[-1]
        if raw_training_target.shape != dataset_gt.shape:
            raise ValueError(
                f"Training target shape {raw_training_target.shape} does not match dataset "
                f"target shape {dataset_gt.shape}"
            )
        target_normalized_clipped = target[:, :len(low)].copy()
        expected_normalized = np.empty_like(openloop_gt)
        delta_columns = set()
        for start, dim in evaluator._qpos_delta_columns:
            columns = slice(start, start + dim)
            delta_columns.update(range(start, start + dim))
            delta = openloop_gt[:, columns] - qpos[frame, columns]
            expected_normalized[:, columns] = 2.0 * (delta - low[columns]) / (
                high[columns] - low[columns]
            ) - 1.0
            expected_normalized[:, columns] = np.clip(
                expected_normalized[:, columns], -evaluator.qpos_delta_clip,
                evaluator.qpos_delta_clip,
            )
        absolute_columns = [column for column in range(len(low)) if column not in delta_columns]
        if absolute_columns:
            expected_normalized[:, absolute_columns] = 2.0 * (
                openloop_gt[:, absolute_columns] - low[absolute_columns]
            ) / (high[absolute_columns] - low[absolute_columns]) - 1.0
            expected_normalized[:, absolute_columns] = np.clip(
                expected_normalized[:, absolute_columns], -1.0, 1.0,
            )
        for start, dim in evaluator._qpos_delta_columns:
            target_normalized_clipped[:, start:start + dim] = np.clip(
                target_normalized_clipped[:, start:start + dim],
                -evaluator.qpos_delta_clip, evaluator.qpos_delta_clip,
            )
        if absolute_columns:
            target_normalized_clipped[:, absolute_columns] = np.clip(
                target_normalized_clipped[:, absolute_columns], -1.0, 1.0,
            )
        target_denormalized = 0.5 * (target_normalized_clipped + 1.0) * (high - low) + low
        expected_denormalized = 0.5 * (expected_normalized + 1.0) * (high - low) + low
        for start, dim in evaluator._qpos_delta_columns:
            expected_denormalized[:, start:start + dim] += qpos[frame, start:start + dim]
        for start, dim in evaluator._qpos_delta_columns:
            target_denormalized[:, start:start + dim] += qpos[frame, start:start + dim]
        clipping_delta = np.abs(expected_denormalized - openloop_gt)
        clipping_location = np.unravel_index(np.argmax(clipping_delta), clipping_delta.shape)
        action_dim_mask = batch.get("action_dim_mask")
        if action_dim_mask is None:
            dim_mask = np.ones(target.shape[1], dtype=bool)
        else:
            dim_mask = action_dim_mask[0].cpu().numpy().astype(bool)
        pad_count = int(batch["action_is_pad"][0].sum().item())
        if pad_count:
            raise ValueError(f"Fixed-span sample unexpectedly has {pad_count} padded action tokens")

        task_video = batch["task_video"][0]
        task_video_calls_found = [call for call in task_video_calls if call[0] is not None]
        if not task_video_calls_found:
            raise RuntimeError(f"No task-video window was loaded for {episode} frame {frame}")
        task_alignment = task_video_alignment(
            dataset, evaluator, task_video_calls_found[-1], task_video,
            float(batch["progress_gt"][0, 0]),
        )

        observations = {view: np.array(Image.open(episode / view / f"{frame:06d}.jpg").convert("RGB"))
                        for view in VIEWS}
        eval_image = evaluator._preprocess_image(observations)
        eval_proprio = evaluator._normalize_joints(joints_dict(qpos[frame]))
        instruction = (episode / "instruction.txt").read_text().strip()
        eval_context, eval_mask = model.encode_prompt(instruction)
        eval_context, eval_mask = eval_context.cpu(), eval_mask.cpu()

        variants = {
            "dataset_inputs": infer(image, proprio, context, mask, task_video, args.seed),
            "dataset_inputs_seed+1": infer(image, proprio, context, mask, task_video, args.seed + 1),
            "dataset_inputs_gt_progress": infer(
                image, proprio, context, mask, task_video, args.seed,
                progress=batch["progress_gt"][0] * 2.0 - 1.0,
            ),
            "swap_eval_image": infer(eval_image, proprio, context, mask, task_video, args.seed),
            "swap_eval_proprio": infer(image, eval_proprio, context, mask, task_video, args.seed),
            "swap_eval_context": infer(image, proprio, eval_context, eval_mask, task_video, args.seed),
            "zero_proprio": infer(image, torch.zeros_like(proprio), context, mask, task_video, args.seed),
            "zero_task_video": infer(image, proprio, context, mask, torch.zeros_like(task_video), args.seed),
        }
        row = {
            "episode": str(episode), "frame": frame, "hold_mae": hold_mae,
            "agent_frame_indices": frame_ids,
            "action_alignment": {
                "span_frames": span,
                "training_raw_target_vs_dataset_gt_max_abs": float(
                    np.abs(raw_training_target - dataset_gt).max()
                ),
                "training_raw_target_vs_openloop_gt_max_abs": float(
                    np.abs(raw_training_target - openloop_gt).max()
                ),
                "clipped_action_vs_unclipped_openloop_gt_max_abs": float(
                    np.abs(target_denormalized - openloop_gt).max()
                ),
                "clipped_action_vs_unclipped_dataset_gt_max_abs": float(
                    np.abs(target_denormalized - dataset_gt).max()
                ),
                "clipped_action_vs_unclipped_openloop_gt_arm_max_abs": float(
                    np.abs(target_denormalized[:, ARM_COLUMNS] - openloop_gt[:, ARM_COLUMNS]).max()
                ),
                "clip_aware_action_vs_clipped_openloop_gt_max_abs": float(
                    np.abs(target_denormalized - expected_denormalized).max()
                ),
                "clipping_effect_max_abs": float(clipping_delta.max()),
                "clipping_effect_max_location": [int(value) for value in clipping_location],
                "clipping_effect_max_column": int(clipping_location[1]),
                "clipping_effect_max_token": int(clipping_location[0]),
            },
            "task_video_alignment": task_alignment,
            "target_motion": float(np.abs(target_rad[-1]).mean()),
            "progress_gt": (batch["progress_gt"][0] * 2.0 - 1.0).tolist(),
            "mae": {name: score(action) for name, (action, _) in variants.items()},
            "pred_progress": {name: progress.tolist() for name, (_, progress) in variants.items()},
            "input_diff": {
                "image": tensor_diff(image, eval_image),
                "proprio": tensor_diff(proprio, eval_proprio),
                "context": tensor_diff(context[:, :int(mask.sum())], eval_context[:, :int(eval_mask.sum())]),
                "context_tokens": [int(mask.sum()), int(eval_mask.sum())],
            },
            "action_dim_mask": dim_mask.tolist(),
            "action_is_pad_count": pad_count,
        }
        rows.append(row)
        logger.info("%s frame %d hold %.3f %s", episode.name, frame, hold_mae,
                    {name: round(value, 3) for name, value in row["mae"].items()})
        logger.info("  input diffs %s", json.dumps(row["input_diff"]))

    all_targets = training_action_targets(
        dataset, horizon=target.shape[0], span=span,
    )
    dimension_mask = np.asarray(rows[0]["action_dim_mask"], dtype=bool)
    sampled_targets = np.stack(sampled_action_targets)
    sample_action_targets = sampled_targets[:, :, dimension_mask]
    sample_mean_prediction = np.broadcast_to(
        sample_action_targets.mean(axis=(0, 1)),
        sample_action_targets.shape,
    )
    physical_mean_prediction = np.broadcast_to(
        all_targets.mean(axis=(0, 1)),
        all_targets.shape,
    )
    baselines = {
        "loss_definition": (
            "physical qpos action channels only: clean normalized x0 MSE over valid qpos "
            "dimensions and non-padding tokens; excludes progress/mask auxiliary channels "
            "and diffusion timestep weight"
        ),
        "training_episodes": len(dataset),
        "padding_tokens": 0,
        "all_fixed_span_qpos_windows": {
            "windows": int(all_targets.shape[0]),
            "physical_action_dimensions": int(all_targets.shape[-1]),
            "constant_zero_mse": masked_mse(
                all_targets, np.zeros_like(all_targets),
                np.ones(all_targets.shape[-1], dtype=bool),
            ),
            "training_dimension_mean_mse": masked_mse(
                all_targets, physical_mean_prediction,
                np.ones(all_targets.shape[-1], dtype=bool),
            ),
        },
        "full_action_vector_sampled_windows": {
            "windows": int(sampled_targets.shape[0]),
            "valid_dimensions": int(dimension_mask.sum()),
            "constant_zero_mse": masked_mse(
                sample_action_targets, np.zeros_like(sample_action_targets),
                np.ones(sample_action_targets.shape[-1], dtype=bool),
            ),
            "sample_dimension_mean_mse": masked_mse(
                sample_action_targets, sample_mean_prediction,
                np.ones(sample_action_targets.shape[-1], dtype=bool),
            ),
        },
    }
    summary = {
        "hold_mae": statistics.mean(row["hold_mae"] for row in rows),
        "mae": {name: statistics.mean(row["mae"][name] for row in rows) for name in rows[0]["mae"]},
        "samples": len(rows), "checkpoint_dir": str(args.checkpoint_dir),
        "baselines": baselines,
        "alignment": {
            "max_raw_action_target_diff": max(
                row["action_alignment"]["training_raw_target_vs_openloop_gt_max_abs"]
                for row in rows
            ),
            "max_clip_aware_action_target_diff": max(
                row["action_alignment"]["clip_aware_action_vs_clipped_openloop_gt_max_abs"]
                for row in rows
            ),
            "max_action_clipping_effect": max(
                row["action_alignment"]["clipping_effect_max_abs"]
                for row in rows
            ),
            "max_task_video_reconstruction_diff": max(
                row["task_video_alignment"]["dataset_tensor_reconstruction"]["max_abs"]
                for row in rows
            ),
            "all_task_video_indices_match": all(
                row["task_video_alignment"]["indices_match"] for row in rows
            ),
            "max_task_video_eval_tensor_diff": max(
                row["task_video_alignment"]["evaluator_window_tensor"]["max_abs"]
                for row in rows
            ),
        },
    }
    write_json(args.output_dir / "rows.json", rows)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
