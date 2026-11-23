"""Measure actual CustomDataset sample indices with the saved training configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--samples-per-episode", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-episode-tail", action="store_true")
    args = parser.parse_args()
    if args.samples_per_episode < 1 or min(args.episodes) < 0 or len(set(args.episodes)) != len(args.episodes):
        parser.error("Episodes must be distinct and nonnegative; samples must be positive")
    config = OmegaConf.load(args.checkpoint_dir / "config.yaml")
    if args.sample_episode_tail:
        config.data.train.sample_episode_tail = True
    sample_tail = bool(config.data.train.get("sample_episode_tail", False))
    dataset = instantiate(config.data.train)
    episode_indices = {}
    for index, item in enumerate(dataset.data):
        episode = Path(item["video_dir"])
        if episode.parent.name == "lift_pot":
            episode_indices[int(episode.name.removeprefix("episode"))] = index
    if not set(args.episodes).issubset(episode_indices):
        raise ValueError(f"Training dataset is missing requested lift_pot episodes: {args.episodes}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    code = dataset._get_single_item.__func__.__code__
    captured = []

    def trace(frame, event, arg):
        if frame.f_code is code:
            if event == "return" and arg is not None:
                loc = frame.f_locals
                indices = np.asarray(loc["action_sample_indices"])
                if arg["action_is_pad"].any():
                    raise AssertionError("Training action positions must not be masked")
                if sample_tail:
                    end = loc["start_idx"] + sum(loc["action_frames_per_step"][:-1])
                    expected = np.round(np.linspace(loc["start_idx"], end, len(indices))).astype(int)
                    expected = expected.clip(0, loc["raw_action_len"] - 1)
                    np.testing.assert_array_equal(indices, expected)
                    np.testing.assert_array_equal(
                        loc["action_chunk"], loc["scene"]["action"][expected]
                    )
                    at_end = np.flatnonzero(indices == loc["raw_action_len"] - 1)
                    if end >= loc["raw_action_len"] and len(at_end) > 1:
                        progress = np.asarray(loc["action_progress"])[at_end]
                        np.testing.assert_allclose(progress, progress[0])
                captured.append({
                    "start": int(loc["start_idx"]), "frame_count": len(loc["image_tokens_path"]),
                    "agent_frames": list(map(int, loc["agent_frame_indices"])),
                    "action_frames": list(map(int, indices)),
                })
            return trace
        return None

    def sample(index):
        sys.settrace(trace)
        try:
            result = dataset._get_single_item(index)
        finally:
            sys.settrace(None)
        if result is None or not captured:
            raise RuntimeError(f"Dataset returned no traced sample for index {index}")
        return captured.pop()

    for episode in args.episodes:
        sample(episode_indices[episode])

    # Frame decoding does not affect temporal sampling; replace it after the real-data smoke samples.
    dataset._get_target_size = lambda dataset_name: (4, 4)
    dataset._load_frame = lambda paths, target_size=None: [Image.new("RGB", (4, 4)) for _ in paths]
    rows = []
    for episode in args.episodes:
        for _ in range(args.samples_per_episode):
            rows.append({"episode": episode, **sample(episode_indices[episode])})
        print(f"episode{episode}: {args.samples_per_episode} samples", flush=True)
    groups = {}
    for episode in args.episodes:
        subset = [row for row in rows if row["episode"] == episode]
        counts = {row["frame_count"] for row in subset}
        if len(counts) != 1:
            raise ValueError(f"Unexpected varying frame count for episode{episode}")
        n = counts.pop()
        groups[str(episode)] = {
            "frame_count": n, "samples": len(subset),
            "max_observed_start": max(row["start"] for row in subset),
            "max_observed_target": max(max(row["action_frames"]) for row in subset),
            "start_limit_legacy": n - 48, "target_limit_legacy": n - 24,
            "last_frame_starts": sum(row["start"] == n - 1 for row in subset),
            "samples_with_repeated_end_targets": sum(
                row["action_frames"].count(n - 1) > 1 for row in subset
            ),
        }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "checkpoint_dir": str(args.checkpoint_dir), "seed": args.seed, "episodes": groups,
        "sample_episode_tail": sample_tail,
        "real_decoding_smoke_samples": len(args.episodes),
        "note": "Recorded actual _get_single_item locals; main sampling replaced only image decoding/size.",
    }, indent=2) + "\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
