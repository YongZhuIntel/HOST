"""Compare paired gripper predictions with fixed or recorded demo-window pointers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np

from diagnose_robotwin_xpu_gripper_position import FRAMES, OFFSETS_CM

MODES = ("native", "frame56", "frame66")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def predict(args):
    import torch

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "deploy"), str(root / "policy_training/eval/real_openloop"),
                    str(root / "policy_training")]
    from host_robotwin_policy import HostRobotwinPolicy
    from policy.host_wrapper import _load_demo_frames
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    source = args.source_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"predictions_{args.label}.json"
    if target.exists():
        raise FileExistsError(target)
    capture = json.loads((source / "capture.json").read_text())
    old_path = source / f"predictions_{args.label}.json"
    previous = json.loads(old_path.read_text())
    checkpoint = Path(previous["checkpoint"]).resolve(strict=True)
    expected = {(e, f, d, seed) for e in capture["episodes"] for f in FRAMES
                for d in OFFSETS_CM for seed in args.seeds}
    old = {(r["episode"], r["frame"], r["offset_cm"], r["seed"]): r for r in previous["rows"]}
    if len(old) != len(previous["rows"]) or set(old) != expected:
        raise ValueError("Original predictions do not match the requested cases")
    files = [source / "capture.json", old_path, checkpoint / "config.yaml",
             *sorted((checkpoint / "checkpoints/weights").glob("*.pt"))]
    if len(files) != 4:
        raise ValueError("Expected exactly one checkpoint weight file")
    files += [source / f"episode{e}.npz" for e in capture["episodes"]]
    files += [Path(capture["prepared_dir"]) / "train/lift_pot" / f"episode{e}" / "instruction.txt"
              for e in capture["episodes"]]
    hashes = {str(path): sha256(path) for path in files}
    torch.use_deterministic_algorithms(True)
    with zipfile.ZipFile(capture["archive"]) as archive, tempfile.TemporaryDirectory() as temp:
        demo = Path(temp) / "episode3.hdf5"
        demo.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
        demo_sha = sha256(demo)
        reset = {"reset": True, "demo_frames": _load_demo_frames(demo, 30, 24)}
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(checkpoint), dataset_name="robotwin_aloha_joint",
        views=["head_camera", "wrist_camera"], diffusion_steps=1, device="xpu:0", text_device="cpu",
        task_window_mode="centered_uniform",
    )
    evaluator.model.num_inference_steps_progress = 10
    policy = HostRobotwinPolicy(evaluator, ["head_camera", "wrist_camera"], execute_steps=8,
                               deterministic_seed=True)
    rows = []
    for episode in capture["episodes"]:
        instruction = (Path(capture["prepared_dir"]) / "train/lift_pot" / f"episode{episode}"
                       / "instruction.txt").read_text().strip()
        with np.load(source / f"episode{episode}.npz") as arrays:
            for seed in args.seeds:
                policy.infer(reset)
                for frame in FRAMES:
                    for offset in OFFSETS_CM:
                        previous_row = old[(episode, frame, offset, seed)]
                        pointers = (previous_row["initial_demo_frame"], 56, 66)
                        key = f"f{frame}_d{offset}"
                        request = {"observation.state": arrays[f"{key}_state"],
                                   "observation.images.cam_high": arrays[f"{key}_head_camera"],
                                   "observation.images.cam_left_wrist": arrays[f"{key}_left_camera"],
                                   "observation.images.cam_right_wrist": arrays[f"{key}_right_camera"],
                                   "task": instruction, "seed": seed}
                        for mode, pointer in zip(MODES, pointers):
                            if not isinstance(pointer, int) or not 0 <= pointer < evaluator.task_total_frames:
                                raise ValueError(f"Invalid demonstration pointer: {pointer}")
                            evaluator.predicted_task_frame_idx = pointer
                            action = policy.infer(request)["action"]
                            indices = list(evaluator.current_video_indices)
                            if mode == "native":
                                np.testing.assert_array_equal(indices, previous_row["demo_indices"])
                                np.testing.assert_allclose(action, previous_row["action"], rtol=0, atol=1e-6,
                                                           err_msg=f"Prior native prediction mismatch: {key}/{seed}")
                            rows.append({
                                "episode": episode, "frame": frame, "offset_cm": offset, "seed": seed,
                                "mode": mode, "pointer": pointer, "demo_indices": indices,
                                "next_demo_frame": evaluator.predicted_task_frame_idx, "action": action.tolist(),
                            })
        print(f"{args.label}: episode {episode} complete", flush=True)
    with target.open("x") as stream:
        json.dump({"source": str(source), "checkpoint": str(checkpoint), "input_sha256": hashes,
                   "demo_hdf5_sha256": demo_sha, "rows": rows}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def summarize(args):
    source, output = args.source_dir.resolve(strict=True), args.output_dir.resolve(strict=True)
    capture = json.loads((source / "capture.json").read_text())
    with zipfile.ZipFile(capture["archive"]) as archive:
        demo_sha = hashlib.sha256(archive.read("aloha-agilex_clean_50/data/episode3.hdf5")).hexdigest()
    expected = {(e, f, d, seed, mode) for e in capture["episodes"] for f in FRAMES
                for d in OFFSETS_CM for seed in args.seeds for mode in MODES}
    result = {}
    for branch in ("control", "recovery"):
        prediction = json.loads((output / f"predictions_{branch}.json").read_text())
        indexed = {(x["episode"], x["frame"], x["offset_cm"], x["seed"], x["mode"]): x
                   for x in prediction["rows"]}
        if len(indexed) != len(prediction["rows"]) or set(indexed) != expected:
            raise ValueError(f"Incomplete or duplicated predictions: {branch}")
        if prediction["source"] != str(source):
            raise ValueError(f"Unexpected source for {branch}")
        if prediction["demo_hdf5_sha256"] != demo_sha:
            raise ValueError(f"Demonstration archive changed: {branch}")
        for path, digest in prediction["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Changed input: {path}")
        groups = {}
        window_equal, prediction_equal, max_action_difference = 0, 0, 0.0
        for frame in FRAMES:
            for offset in OFFSETS_CM:
                values = {mode: [] for mode in MODES}
                initials = []
                records = {(r["episode"], r["frame"], r["offset_cm"]): r for r in capture["records"]}
                for episode in capture["episodes"]:
                    for seed in args.seeds:
                        initials.append(np.asarray(records[(episode, frame, offset)]["input_state"]["qpos"])[[6, 13]])
                        reference = indexed[(episode, frame, offset, seed, "native")]
                        for mode in MODES:
                            row = indexed[(episode, frame, offset, seed, mode)]
                            action = np.asarray(row["action"])
                            if action.shape != (8, 14) or not np.isfinite(action).all():
                                raise ValueError("Invalid prediction")
                            values[mode].append(action[:, [6, 13]])
                            if mode != "native":
                                if row["pointer"] != int(mode.removeprefix("frame")):
                                    raise ValueError("Incorrect fixed demo pointer")
                                window_equal += row["demo_indices"] == reference["demo_indices"]
                                delta = float(np.max(np.abs(action - np.asarray(reference["action"]))))
                                prediction_equal += delta <= 1e-6
                                max_action_difference = max(max_action_difference, delta)
                initial = np.asarray(initials)
                for mode in MODES:
                    a = np.asarray(values[mode])
                    groups[f"frame{frame}_offset{offset}_{mode}"] = {
                        "count": len(a), "mean_initial_left_right": initial.mean(axis=0).tolist(),
                        "mean_eighth_left_right": a[:, -1, :].mean(axis=0).tolist(),
                        "eighth_less_than_initial_minus_0_05": (a[:, -1, :] < initial - 0.05).sum(axis=0).tolist(),
                        "any_first_eight_below_0_2": (a.min(axis=1) < 0.2).sum(axis=0).tolist(),
                    }
        result[branch] = {
            "checkpoint": prediction["checkpoint"], "groups": groups,
            "paired_fixed_vs_native": len(expected) // len(MODES) * 2,
            "identical_demo_windows": window_equal, "identical_predictions_atol_1e-6": prediction_equal,
            "max_action_absolute_difference": max_action_difference,
            "native_pointer_values": sorted({x["pointer"] for x in prediction["rows"] if x["mode"] == "native"}),
        }
    with (output / "summary.json").open("x") as stream:
        json.dump({"source": str(source), "results": result}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for branch, row in result.items():
        print(branch, {k: v for k, v in row.items() if k != "groups"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "summarize"))
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", choices=("control", "recovery"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct and nonnegative")
    if args.mode == "predict":
        if args.label is None:
            parser.error("predict requires --label")
        predict(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
