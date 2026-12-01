"""Append successful lift_pot recovery segments without changing original episodes or scales."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.distance import cdist

from prepare_robotwin_xpu_data import DATASET, KEYS, VIEWS, dtw_progress, write_json
from validate_robotwin_xpu_data import episode_paths, validate


def read_json(path):
    return json.loads(path.read_text())


def action_rows(qpos):
    return [
        dict(zip(KEYS, (row[:6].tolist(), float(row[6]), row[7:13].tolist(), float(row[13]))))
        for row in qpos
    ]


def partial_progress(source_progress, frames, stages, frame):
    frames = np.asarray(frames)
    suffix = np.flatnonzero(stages == "expert_suffix")
    if (frames.shape != stages.shape or not np.issubdtype(frames.dtype, np.integer)
            or not 24 <= len(suffix) <= 48 or suffix[0] < 2
            or np.any(frames[:suffix[0]] != frame)
            or not np.array_equal(frames[suffix], np.arange(frame + 1, frame + 1 + len(suffix)))
            or frames[-1] >= len(source_progress)):
        raise ValueError("Invalid partial recovery source-frame coverage")
    return source_progress[frames]


def write_candidate(path, source, candidate, frame, low, scale, *, partial=False):
    source_info = read_json(source / "info_dtw.json")
    source_rows = read_json(source / f"{source.name}.json")["data"]
    source_qpos = np.asarray([
        row["left_arm"] + [row["left_gripper"]] + row["right_arm"] + [row["right_gripper"]]
        for row in source_rows
    ])
    if not 0 < frame < len(source_rows) - 1:
        raise ValueError(f"Invalid expert recovery target: {source}/{frame}")
    with np.load(candidate, allow_pickle=False) as arrays:
        qpos, stages = arrays["qpos"], arrays["stage"]
        n = len(qpos)
        if qpos.shape != (n, 14) or n < 12 or not np.isfinite(qpos).all() or stages.shape != (n,):
            raise ValueError(f"Invalid recovery qpos/stages: {candidate}")
        ticks, dt = arrays["physics_step"], float(arrays["physics_dt"])
        if (ticks.shape != (n,) or not 0 < dt < 1 / 24
                or not np.array_equal(np.floor(ticks * dt * 24 + 1e-8), np.arange(n))):
            raise ValueError(f"Recovery samples do not cover consecutive 24 fps ticks: {candidate}")
        suffix = np.flatnonzero(stages == "expert_suffix")
        if len(suffix) < 2 or stages[0] != "recovery_start" or suffix[0] < 2 or not (
            np.all(stages[1:suffix[0]] == "recovery") and np.all(stages[suffix[0]:] == "expert_suffix")
        ):
            raise ValueError(f"Invalid recovery/suffix boundary: {candidate}")
        head, left, right = (arrays[f"{view}_camera"] for view in ("head", "left", "right"))
        if left.shape != right.shape or any(
            a.ndim != 4 or a.shape[0] != n or a.shape[-1] != 3 or a.dtype != np.uint8
            for a in (head, left, right)
        ):
            raise ValueError(f"Invalid RGB arrays: {candidate}")
        source_progress = np.array([source_info["aligned_progress"][str(i)] for i in range(len(source_rows))])
        if partial:
            frames = arrays["expert_frame"]
            progress = partial_progress(source_progress, frames, stages, frame)
            np.testing.assert_allclose(qpos[suffix], source_qpos[frames[suffix]], atol=1e-6, rtol=0)
        else:
            cost = cdist((qpos[suffix] - low) / scale, (source_qpos[frame:] - low) / scale, "sqeuclidean")
            suffix_progress = np.interp(
                frame + dtw_progress(cost) * (len(source_rows) - 1 - frame),
                np.arange(len(source_rows)), source_progress,
            )
            progress = np.concatenate((np.full(suffix[0], source_progress[frame]), suffix_progress))
        path.mkdir()
        for view in VIEWS:
            (path / view).mkdir()
        for i, (head_frame, left_frame, right_frame) in enumerate(zip(head, left, right)):
            for view, pixels in zip(VIEWS, (head_frame, np.concatenate((left_frame, right_frame), axis=1))):
                Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR).save(
                    path / view / f"{i:06d}.jpg", quality=95,
                )
        write_json(path / f"{path.name}.json", {"data": action_rows(qpos)})
    write_json(path / "info_dtw.json", {
        "ref_path": source_info["ref_path"],
        "method": ("partial_recovery_source_expert_frames" if partial
                   else "recovery_hold_then_dtw_to_source_expert_suffix"),
        "aligned_progress": dict(enumerate(progress.tolist())),
    })
    metadata = {
        "source_episode": str(source), "target_frame": frame, "candidate": str(candidate), "target_fps": 24,
    }
    if partial:
        metadata["expert_frames"] = frames.tolist()
        metadata["suffix_start"] = int(suffix[0])
        write_json(path / "partial_segment.json", {"kind": "recovery_partial_v1"})
    write_json(path / "source.json", metadata)
    write_json(path / "task_paths.json", {"same": [str(source), *read_json(source / "task_paths.json")["same"]]})
    for name in ("instruction.txt", "instruction.pt"):
        copyfile(source / name, path / name)


def prepare(base, candidates, root, *, partial=False):
    summary = read_json(candidates / "summary.json")
    if partial and summary.get("partial_label_audit") != "passed":
        raise ValueError("Partial recovery data requires a passed native-label audit")
    if not partial and summary.get("partial_label_audit") is not None:
        raise ValueError("Audited partial recoveries require --partial")
    rows = summary["cases"]
    accepted = [row for row in rows if row["passed"] and row.get("suffix_success")]
    if not accepted:
        raise ValueError("No recovery episode passed both recovery and lift gates")
    train = episode_paths(base, "train")
    val = episode_paths(base, "val")
    source_by_name = {path.name: path for path in train if path.parent.name == "lift_pot"}
    joint_file = f"{DATASET}_joint_action_mapping.json"
    cam_file = f"{DATASET}_cam_mapping.json"
    mapping = read_json(base / "mappings" / joint_file)
    entry = mapping[str(base)]
    stats = entry["norm_min_delta"]
    low = np.concatenate([stats[key]["min"] for key in KEYS])
    scale = np.concatenate([stats[key]["delta"] for key in KEYS])
    root.mkdir()
    (root / "train" / "lift_pot").mkdir(parents=True)
    (root / "val").mkdir()
    (root / "mappings").mkdir()
    paths = []
    for row in accepted:
        source = source_by_name[f"episode{row['episode']}"]
        if row["instruction"] != (source / "instruction.txt").read_text().strip():
            raise ValueError(f"Recovery instruction differs from source: {source}")
        step = row["step"]
        if step not in (40, 48):
            raise ValueError(f"Unexpected correction step: {step}")
        name = f"{source.name}_step{step}"
        candidate = candidates / f"{name}.npz"
        output = root / "train" / "lift_pot" / f"recovery_{name}"
        write_candidate(output, source, candidate, row["target_frame"], low, scale, partial=partial)
        paths.append(output)
    for split, items in (("train", train + paths), ("val", val)):
        write_json(root / split / f"{DATASET}_video_paths.json", list(map(str, items)))
    config = OmegaConf.load(base / "data_config.yaml")
    for split, values in config.data.items():
        values.data_path = str(root / split / f"{DATASET}_video_paths.json")
        values.cam_mapping_dir = values.joint_action_mapping_dir = str(root / "mappings")
    OmegaConf.save(config, root / "data_config.yaml")
    camera = read_json(base / "mappings" / cam_file)
    camera[str(paths[0].parent)] = VIEWS
    write_json(root / "mappings" / cam_file, camera)
    write_json(root / "mappings" / joint_file, {str(root): entry})
    validate(root, all_samples=False, recovery_base=base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidates", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Prepare audited native-rate partial recoveries")
    args = parser.parse_args()
    prepare(args.base.resolve(strict=True), args.candidates.resolve(strict=True),
            args.output.resolve(), partial=args.partial)


if __name__ == "__main__":
    main()
