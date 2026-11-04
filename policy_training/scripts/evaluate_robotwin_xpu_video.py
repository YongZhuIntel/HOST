"""Check the quality of the future frames HOST predicts on RoboTwin (before deriving actions).

For each chunk (same time-ordered walk as evaluate_robotwin_xpu_openloop.py) the 5 predicted
frames are compared with the expert's frames. Training builds them by spreading 5 frames over
one action span, so predicted frame k corresponds to t + k * span / 4. Reported PSNR (dB),
per view (head / wrist pair):
  recon       frame 0 vs the current frame (VAE round trip, an upper bound)
  pred_span24 frames 1-4 vs expert frames at the nominal 24-frame span
  pred_best   frames 1-4 at the best-matching span in [12, 48] (training samples spans randomly)
  copy_*      the current frame repeated, scored the same way (a "nothing moves" baseline)
Predictions that do not beat copy_* carry no usable information about the future.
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

import numpy as np
from PIL import Image

from evaluate_robotwin_xpu_openloop import joints_dict, load_prepared_episode, load_raw_episode
from prepare_robotwin_xpu_data import DATASET, TRAIN_TASKS, VIEWS, write_json

logger = logging.getLogger(__name__)
SPANS = (12, 24, 36, 48)


def psnr(predicted: np.ndarray, target: np.ndarray) -> float:
    error = np.mean((predicted.astype(np.float64) - target.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(error, 1e-10)))


def stacked_frame(frames: dict, index: int, size: tuple[int, int]) -> np.ndarray:
    """Model layout: views resized to `size` (W, H) and stacked top to bottom."""
    return np.concatenate([
        np.array(Image.fromarray(frames[view][index]).resize(size, Image.BILINEAR)) for view in VIEWS
    ], axis=0)


def view_psnr(predicted: list[np.ndarray], targets: list[np.ndarray], height: int) -> dict:
    """Mean PSNR per view over paired frames; views are stacked along height."""
    return {
        view: statistics.mean(psnr(p[v * height:(v + 1) * height], g[v * height:(v + 1) * height])
                              for p, g in zip(predicted, targets))
        for v, view in enumerate(VIEWS)
    }


def score_chunk(predicted: list[np.ndarray], frames: dict, t: int, size: tuple[int, int]) -> dict:
    last = len(frames[VIEWS[0]]) - 1
    height = size[1]
    current = stacked_frame(frames, t, size)
    by_span = {}
    for span in SPANS:
        targets = [stacked_frame(frames, min(t + round(k * span / 4), last), size) for k in range(1, 5)]
        by_span[span] = {
            "pred": view_psnr(predicted[1:5], targets, height),
            "copy": view_psnr([current] * 4, targets, height),
        }
    best = max(SPANS, key=lambda span: statistics.mean(by_span[span]["pred"].values()))
    return {
        "recon": view_psnr([predicted[0]], [current], height),
        "pred_span24": by_span[24]["pred"], "copy_span24": by_span[24]["copy"],
        "pred_best": by_span[best]["pred"], "copy_best": by_span[best]["copy"], "best_span": best,
    }


def save_strip(path: Path, predicted: list[np.ndarray], frames: dict, t: int, size: tuple[int, int]) -> None:
    """Top row: expert frames at t + k*6 (24-frame span); bottom row: predicted frames."""
    last = len(frames[VIEWS[0]]) - 1
    expert = [stacked_frame(frames, min(t + 6 * k, last), size) for k in range(5)]
    Image.fromarray(np.concatenate([np.concatenate(expert, axis=1),
                                    np.concatenate(predicted[:5], axis=1)], axis=0)).save(path)


def rollout(evaluator, group, name, observed, demo, instruction, args, cases):
    qpos, frames, _ = observed
    size = evaluator.image_target_size
    evaluator.set_task_video_frames(demo[1])
    for chunk, t in enumerate(range(0, len(qpos) - 1, evaluator.max_action_len)):
        if chunk >= args.max_chunks:
            break
        result = evaluator.infer_real(
            observations={view: frames[view][t] for view in VIEWS},
            joints=joints_dict(qpos[t]), instruction=instruction, seed=args.seed,
            save_intermediates=True,
        )
        predicted = [np.array(frame.convert("RGB")) for frame in result["predicted_video"]]
        if len(predicted) < 5 or predicted[0].shape != (size[1] * len(VIEWS), size[0], 3):
            raise ValueError(f"Unexpected predicted video: {len(predicted)} x {predicted[0].shape}")
        case = {"group": group, "case": name, "t": t, **score_chunk(predicted, frames, t, size)}
        cases.append(case)
        if chunk < args.strips_per_episode:
            save_strip(args.output_dir / f"{name.replace('/', '_')}_t{t:03d}.png", predicted, frames, t, size)
        logger.info("%s t=%d recon=%s pred24=%s copy24=%s", name, t,
                    *({k: round(v, 1) for k, v in case[key].items()} for key in ("recon", "pred_span24", "copy_span24")))


def summarize(cases: list[dict]) -> dict:
    summary = {}
    for group in dict.fromkeys(case["group"] for case in cases):
        rows = [case for case in cases if case["group"] == group]
        summary[group] = {"chunks": len(rows)}
        for key in ("recon", "pred_span24", "copy_span24", "pred_best", "copy_best"):
            summary[group][key] = {view: statistics.mean(row[key][view] for row in rows) for view in VIEWS}
        summary[group]["pred_beats_copy_span24"] = {
            view: sum(row["pred_span24"][view] > row["copy_span24"][view] for row in rows) for view in VIEWS
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_prepared"))
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--heldout-dir", type=Path,
                        default=Path("/llm/zhuyong/RoboTwin/data/click_bell/aloha-agilex_clean"))
    parser.add_argument("--heldout-episode", type=int, default=10)
    parser.add_argument("--heldout-demo-episode", type=int, default=3)
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--max-chunks", type=int, default=6)
    parser.add_argument("--strips-per-episode", type=int, default=2)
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
    cases = []
    for task in TRAIN_TASKS:
        episodes = sorted((args.data_dir / args.split / task).glob("episode*"),
                          key=lambda path: int(path.name.removeprefix("episode")))
        instruction = (episodes[0] / "instruction.txt").read_text().strip()
        rollout(evaluator, "seen", f"{task}/{episodes[0].name}", load_prepared_episode(episodes[0]),
                load_prepared_episode(episodes[1]), instruction, args, cases)
    load = lambda episode: load_raw_episode(args.heldout_dir / "data" / f"episode{episode}.hdf5", 30, 24)
    instruction = json.loads(
        (args.heldout_dir / "instructions" / f"episode{args.heldout_episode}.json").read_text()
    )["seen"][0]
    rollout(evaluator, "heldout", f"{args.heldout_dir.parent.name}/episode{args.heldout_episode}",
            load(args.heldout_episode), load(args.heldout_demo_episode), instruction, args, cases)

    summary = summarize(cases)
    summary.update(checkpoint_dir=str(args.checkpoint_dir), seen_split=args.split)
    write_json(args.output_dir / "cases.json", cases)
    write_json(args.output_dir / "summary.json", summary)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
