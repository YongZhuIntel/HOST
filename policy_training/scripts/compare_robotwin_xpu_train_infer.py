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
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
from PIL import Image
import torch

from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, joints_dict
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

    # Capture which agent frames the dataset samples (not part of the sample dict).
    picked = []
    original = mydatasets.CustomDataset.random_frames_to_tensor

    def spy(self, *spy_args, **spy_kwargs):
        result = original(self, *spy_args, **spy_kwargs)
        picked.append(result[2])
        return result

    mydatasets.CustomDataset.random_frames_to_tensor = spy
    low, high = evaluator.norm_low, evaluator.norm_high

    def to_radians(normalized: np.ndarray) -> np.ndarray:
        # Arm columns are qpos offsets (qpos_delta); denormalize without adding the reference.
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
    for index in range(args.samples):
        picked.clear()
        batch = collator([dataset._get_single_item(index % len(dataset))])
        frame = int(picked[-1][0])
        episode = Path(batch["agent_episode_dir"][0]).parent
        target = batch["action"][0].numpy()
        target_rad = to_radians(target)[:, ARM_COLUMNS]
        hold_mae = float(np.abs(target_rad).mean())   # predicting zero offset = holding the pose

        image = batch["video"][:, :, 0]
        proprio = batch["proprio"].reshape(1, -1)
        context, mask = batch["context"], batch["context_mask"]
        task_video = batch["task_video"][0]

        def score(prediction):
            return float(np.abs(to_radians(prediction)[:, ARM_COLUMNS] - target_rad).mean())

        # Evaluator-built inputs for the same frame.
        rows_json = json.loads((episode / f"{episode.name}.json").read_text())["data"]
        qpos = np.concatenate([np.atleast_1d(rows_json[frame][key]) for key in KEYS]).astype(np.float32)
        observations = {view: np.array(Image.open(episode / view / f"{frame:06d}.jpg").convert("RGB"))
                        for view in VIEWS}
        eval_image = evaluator._preprocess_image(observations)
        eval_proprio = evaluator._normalize_joints(joints_dict(qpos))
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
        }
        rows.append(row)
        logger.info("%s frame %d hold %.3f %s", episode.name, frame, hold_mae,
                    {name: round(value, 3) for name, value in row["mae"].items()})
        logger.info("  input diffs %s", json.dumps(row["input_diff"]))

    summary = {
        "hold_mae": statistics.mean(row["hold_mae"] for row in rows),
        "mae": {name: statistics.mean(row["mae"][name] for row in rows) for name in rows[0]["mae"]},
        "samples": len(rows), "checkpoint_dir": str(args.checkpoint_dir),
    }
    write_json(args.output_dir / "rows.json", rows)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
