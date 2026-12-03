"""Compare paired gripper predictions across deployment and DTW demo windows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np

from diagnose_robotwin_xpu_gripper_position import FRAMES, OFFSETS_CM, PREFIX
from diagnose_robotwin_xpu_gripper_window import sha256

MODES = ("centered_uniform", "training_dtw_predicted_frames",
         "training_dtw_window_predicted_progress", "training_dtw_oracle_progress")


def load_progress(path):
    data = json.loads(path.read_text())
    values = data["aligned_progress"]
    if not isinstance(values, dict) or set(values) != {str(i) for i in range(len(values))}:
        raise ValueError(f"Invalid frame-indexed progress in {path}")
    progress = np.asarray([values[str(i)] for i in range(len(values))], dtype=float)
    if (len(progress) < 2 or not np.isfinite(progress).all() or np.any((progress < 0) | (progress > 1))
            or np.any(np.diff(progress) < 0)):
        raise ValueError(f"Invalid or nonmonotonic progress in {path}")
    return data["ref_path"], progress


def oracle_pair(progress, frame, horizon):
    if not 0 <= frame < len(progress) or horizon <= 0:
        raise ValueError("Invalid oracle frame or horizon")
    return [float(progress[frame]), float(progress[min(frame + horizon, len(progress) - 1)])]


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
    old = json.loads(old_path.read_text())
    checkpoint = Path(old["checkpoint"]).resolve(strict=True)
    existing = {(r["episode"], r["frame"], r["offset_cm"], r["seed"]): r for r in old["rows"]}
    expected = {(e, f, d, seed) for e in capture["episodes"] for f in FRAMES
                for d in OFFSETS_CM for seed in args.seeds}
    if len(existing) != len(old["rows"]) or set(existing) != expected:
        raise ValueError("Original predictions do not match requested paired cases")

    prepared = Path(capture["prepared_dir"])
    info_paths = {e: prepared / "train/lift_pot" / f"episode{e}" / "info_dtw.json"
                  for e in set(capture["episodes"] + [3])}
    progress = {e: load_progress(path) for e, path in info_paths.items()}
    if len({ref for ref, _ in progress.values()}) != 1:
        raise ValueError("Expert and demo DTW metadata use different reference episodes")
    files = [source / "capture.json", old_path, checkpoint / "config.yaml",
             *sorted((checkpoint / "checkpoints/weights").glob("*.pt"))]
    if len(files) != 4:
        raise ValueError("Expected exactly one checkpoint weight file")
    files += list(info_paths.values())
    files += [source / f"episode{e}.npz" for e in capture["episodes"]]
    files += [prepared / "train/lift_pot" / f"episode{e}" / "instruction.txt"
              for e in capture["episodes"]]
    hashes = {str(path): sha256(path) for path in files}
    torch.use_deterministic_algorithms(True)
    with zipfile.ZipFile(capture["archive"]) as archive, tempfile.TemporaryDirectory() as temp:
        demo = Path(temp) / "episode3.hdf5"
        demo.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
        demo_sha = sha256(demo)
        reset = {"reset": True, "demo_frames": _load_demo_frames(demo, 30, 24)}
    if len(progress[3][1]) != len(reset["demo_frames"]["head_camera"]):
        raise ValueError("Demo progress metadata and resampled demo video differ in length")
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(checkpoint), dataset_name="robotwin_aloha_joint",
        views=["head_camera", "wrist_camera"], diffusion_steps=1, device="xpu:0", text_device="cpu",
        task_window_mode="centered_uniform", task_window_anchor=3,
        task_window_initial_progress=0.0, task_window_min_advance=1,
    )
    evaluator.model.num_inference_steps_progress = 10
    policy = HostRobotwinPolicy(evaluator, ["head_camera", "wrist_camera"], execute_steps=8,
                               deterministic_seed=True)
    original_set_frames = evaluator.set_task_video_frames
    original_infer = evaluator.infer_real
    rows = []
    for episode in capture["episodes"]:
        instruction = (prepared / "train/lift_pot" / f"episode{episode}" / "instruction.txt").read_text().strip()
        observed_progress = progress[episode][1]
        with np.load(source / f"episode{episode}.npz") as arrays:
            def request(frame, offset, seed):
                key = f"f{frame}_d{offset}"
                return {"observation.state": arrays[f"{key}_state"],
                        "observation.images.cam_high": arrays[f"{key}_head_camera"],
                        "observation.images.cam_left_wrist": arrays[f"{key}_left_camera"],
                        "observation.images.cam_right_wrist": arrays[f"{key}_right_camera"],
                        "task": instruction, "seed": seed}

            for seed in args.seeds:
                evaluator.task_window_mode = "training_dtw_predicted_frames"
                with patch.object(evaluator, "set_task_video_frames",
                                  side_effect=lambda frames: original_set_frames(frames, progress[3][1])):
                    policy.infer(reset)
                for frame in PREFIX:
                    policy.infer(request(frame, 0, seed))
                initial_frame, initial_progress = evaluator._estimated_task_frame, evaluator._estimated_task_progress
                if initial_frame is None or initial_progress is None:
                    raise ValueError("Missing predicted DTW state after expert prefix")
                for frame in FRAMES:
                    aligned = oracle_pair(observed_progress, frame, evaluator.action_frames)
                    for offset in OFFSETS_CM:
                        previous = existing[(episode, frame, offset, seed)]
                        rows.append({**previous, "mode": "centered_uniform", "oracle_progress_pair": aligned})
                        evaluator.task_window_mode = "training_dtw_predicted_frames"
                        evaluator._estimated_task_frame = initial_frame
                        evaluator._estimated_task_progress = initial_progress
                        action = policy.infer(request(frame, offset, seed))["action"]
                        rows.append({
                            "episode": episode, "frame": frame, "offset_cm": offset, "seed": seed,
                            "mode": "training_dtw_predicted_frames", "oracle_progress_pair": aligned,
                            "initial_demo_frame": initial_frame, "next_demo_frame": evaluator._estimated_task_frame,
                            "demo_indices": list(evaluator.current_video_indices), "action": action.tolist(),
                        })
                        evaluator.task_window_mode = "training_dtw"
                        for mode, predicted_progress in (
                                ("training_dtw_window_predicted_progress", True),
                                ("training_dtw_oracle_progress", False)):
                            def infer_with_oracle(*a, **kwargs):
                                return original_infer(*a, **kwargs, oracle_progress=aligned,
                                                      predict_progress_with_oracle_window=predicted_progress)

                            with patch.object(evaluator, "infer_real", side_effect=infer_with_oracle):
                                action = policy.infer(request(frame, offset, seed))["action"]
                            rows.append({
                                "episode": episode, "frame": frame, "offset_cm": offset, "seed": seed,
                                "mode": mode, "oracle_progress_pair": aligned,
                                "demo_indices": list(evaluator.current_video_indices), "action": action.tolist(),
                            })
        print(f"{args.label}: episode {episode} complete", flush=True)
    with target.open("x") as stream:
        json.dump({"source": str(source), "checkpoint": str(checkpoint), "input_sha256": hashes,
                   "demo_hdf5_sha256": demo_sha, "progress_reference": progress[3][0],
                   "anchor": 3, "minimum_advance": 1, "rows": rows}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def summarize(args):
    source, output = args.source_dir.resolve(strict=True), args.output_dir.resolve(strict=True)
    capture = json.loads((source / "capture.json").read_text())
    with zipfile.ZipFile(capture["archive"]) as archive:
        demo_sha = hashlib.sha256(archive.read("aloha-agilex_clean_50/data/episode3.hdf5")).hexdigest()
    expected = {(e, f, d, seed, mode) for e in capture["episodes"] for f in FRAMES
                for d in OFFSETS_CM for seed in args.seeds for mode in MODES}
    records = {(r["episode"], r["frame"], r["offset_cm"]): r for r in capture["records"]}
    result = {}
    for branch in ("control", "recovery"):
        prediction = json.loads((output / f"predictions_{branch}.json").read_text())
        rows = prediction["rows"]
        indexed = {(x["episode"], x["frame"], x["offset_cm"], x["seed"], x["mode"]): x for x in rows}
        if len(indexed) != len(rows) or set(indexed) != expected:
            raise ValueError(f"Incomplete or duplicated predictions: {branch}")
        if prediction["source"] != str(source) or prediction["demo_hdf5_sha256"] != demo_sha:
            raise ValueError(f"Unexpected source or changed demonstration: {branch}")
        for path, digest in prediction["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Changed input: {path}")
        groups = {}
        for frame in FRAMES:
            for offset in OFFSETS_CM:
                for mode in MODES:
                    actions, baselines, initials, deltas, window_differs = [], [], [], [], 0
                    for episode in capture["episodes"]:
                        initial = np.asarray(records[(episode, frame, offset)]["input_state"]["qpos"])[[6, 13]]
                        for seed in args.seeds:
                            row = indexed[(episode, frame, offset, seed, mode)]
                            baseline = indexed[(episode, frame, offset, seed, "centered_uniform")]
                            action, ref = np.asarray(row["action"]), np.asarray(baseline["action"])
                            if action.shape != (8, 14) or not np.isfinite(action).all():
                                raise ValueError("Invalid prediction")
                            actions.append(action[:, [6, 13]])
                            baselines.append(ref[:, [6, 13]])
                            initials.append(initial)
                            deltas.append(action[-1, [6, 13]] - ref[-1, [6, 13]])
                            window_differs += row["demo_indices"] != baseline["demo_indices"]
                    actions, baselines, initials, deltas = map(np.asarray, (actions, baselines, initials, deltas))
                    end = actions[:, -1]
                    groups[f"frame{frame}_offset{offset}_{mode}"] = {
                        "count": len(end), "mean_initial_left_right": initials.mean(axis=0).tolist(),
                        "mean_eighth_left_right": end.mean(axis=0).tolist(),
                        "mean_abs_eighth_minus_initial": np.abs(end - initials).mean(axis=0).tolist(),
                        "mean_eighth_minus_centered": deltas.mean(axis=0).tolist(),
                        "mean_abs_eighth_difference_from_centered": np.abs(deltas).mean(axis=0).tolist(),
                        "mean_abs_first_eight_difference_from_centered": np.abs(actions - baselines).mean(axis=(0, 1)).tolist(),
                        "eighth_closer_to_initial_than_centered": (
                            np.abs(end - initials) < np.abs(baselines[:, -1] - initials)
                        ).sum(axis=0).tolist(),
                        "eighth_less_than_initial_minus_0_05": (end < initials - 0.05).sum(axis=0).tolist(),
                        "any_first_eight_below_0_2": (actions.min(axis=1) < 0.2).sum(axis=0).tolist(),
                        "different_windows_from_centered": window_differs,
                    }
        result[branch] = {"checkpoint": prediction["checkpoint"], "groups": groups}
    with (output / "summary.json").open("x") as stream:
        json.dump({"source": str(source), "results": result}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for branch, values in result.items():
        for offset in OFFSETS_CM:
            print(branch, "frame60", offset, {
                mode: [round(x, 3) for x in values["groups"][f"frame60_offset{offset}_{mode}"]["mean_eighth_left_right"]]
                for mode in MODES
            })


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
