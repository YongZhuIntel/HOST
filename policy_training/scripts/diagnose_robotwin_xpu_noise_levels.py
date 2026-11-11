"""Where does action prediction fail: noise level, or missing ground-truth future video?

Training draws the action and video noise levels independently (sigma = phi(u), shift 5),
so the action expert often sees an almost clean ground-truth future video. Inference instead
denoises both from pure noise and the action reads the model's own predicted video.

For training samples this script runs one training forward per (action sigma, video sigma)
pair with both noise levels forced, takes the predicted clean action chunk, and scores it in
radians (arm joints) against the target:
  video sigma 0.0  -> action expert sees the ground-truth future frames
  video sigma 1.0  -> no future information, only the current frame
A full 20-step sampling run on the same inputs and a hold-the-pose baseline are reported too.
"""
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

from hydra.utils import instantiate
import numpy as np
import torch

from evaluate_robotwin_xpu_openloop import ARM_COLUMNS
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
import self_grounded_prediction.datasets.custom.mydatasets as mydatasets

logger = logging.getLogger(__name__)
ACTION_SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
VIDEO_SIGMAS = (0.0, 0.5, 1.0)


def fixed_timestep(sigma: float, num_train_timesteps: int):
    def sample(batch_size, device, dtype, shift_override=None):
        del shift_override
        return torch.full((batch_size,), sigma * num_train_timesteps, device=device, dtype=dtype)
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--noise-seeds", type=int, default=2, help="Noise draws averaged per grid cell")
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--task-window-mode", choices=["centered_uniform", "training_dtw"],
                        default="centered_uniform")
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
        task_window_mode=args.task_window_mode,
    )
    model = evaluator.model
    model.eval()  # training mode only toggles checkpointing / attention logging, not numerics
    model.noise_clean_progress_token = False   # deterministic clean progress conditioning
    dataset = instantiate(evaluator.config.data.train)
    collator = mydatasets.CustomCollator(512)
    low, high = evaluator.norm_low, evaluator.norm_high

    def to_radians(normalized: np.ndarray) -> np.ndarray:
        # Arm columns are qpos offsets; denormalize without adding the reference qpos.
        return (0.5 * (normalized[:, :len(low)] + 1.0) * (high - low) + low)[:, ARM_COLUMNS]

    captured = {}
    post_dit = model.action_expert.post_dit

    def capture(*capture_args, **capture_kwargs):
        captured["action"] = post_dit(*capture_args, **capture_kwargs)
        return captured["action"]

    model.action_expert.post_dit = capture
    steps = model.train_action_scheduler.num_train_timesteps

    rows = []
    for index in range(args.samples):
        batch = collator([dataset._get_single_item(index % len(dataset))])
        target = to_radians(batch["action"][0].numpy())
        row = {"episode": batch["agent_episode_dir"][0], "hold": float(np.abs(target).mean()), "grid": {}}
        for video_sigma in VIDEO_SIGMAS:
            for action_sigma in ACTION_SIGMAS:
                model.train_video_scheduler.sample_training_t = fixed_timestep(video_sigma, steps)
                model.train_action_scheduler.sample_training_t = fixed_timestep(action_sigma, steps)
                errors = []
                for seed in range(args.noise_seeds):
                    torch.manual_seed(seed)
                    with torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16):
                        model.training_loss(batch)
                    prediction = captured["action"][0].float().cpu().numpy()
                    errors.append(float(np.abs(to_radians(prediction) - target).mean()))
                row["grid"][f"video{video_sigma}_action{action_sigma}"] = statistics.mean(errors)
        result = model.infer_joint(
            prompt=None, input_image=batch["video"][:, :, 0].to(model.device), num_video_frames=5,
            action_horizon=evaluator.max_action_len, context=batch["context"].to(model.device),
            context_mask=batch["context_mask"].to(model.device), proprio=batch["proprio"].reshape(1, -1),
            task_video=batch["task_video"][0], num_inference_steps=evaluator.diffusion_steps, seed=0,
            test_action_with_infer_action=False, task_video_dropped=False,
            progress_override=(
                batch["progress_gt"][0] * 2.0 - 1.0
                if args.task_window_mode == "training_dtw" else None
            ),
        )
        row["full_sampling"] = float(np.abs(to_radians(result["action"].numpy()) - target).mean())
        rows.append(row)
        logger.info("sample %d hold %.3f sampling %.3f grid %s", index, row["hold"], row["full_sampling"],
                    {key: round(value, 3) for key, value in row["grid"].items()})

    summary = {
        "hold": statistics.mean(row["hold"] for row in rows),
        "full_sampling": statistics.mean(row["full_sampling"] for row in rows),
        "grid": {key: statistics.mean(row["grid"][key] for row in rows) for key in rows[0]["grid"]},
        "samples": len(rows), "checkpoint_dir": str(args.checkpoint_dir),
        "task_window_mode": args.task_window_mode,
    }
    write_json(args.output_dir / "rows.json", rows)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
