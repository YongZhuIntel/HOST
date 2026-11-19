"""Convert verified RoboTwin archives to HOST RGB/qpos episodes and exact DTW progress."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
from pathlib import Path
import time
import zipfile

import h5py
from numba import njit
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial.distance import cdist

from download_robotwin_xpu_data import (
    ARCHIVE_NAME, REVISION, TRAIN_TASKS, verify_archive,
)

logger = logging.getLogger(__name__)
DATASET = "robotwin_aloha_joint"
KEYS = ["left_arm", "left_gripper", "right_arm", "right_gripper"]
WIDTHS = [6, 1, 6, 1]
VIEWS = ["head_camera", "wrist_camera"]
# Arm joints can be trained as offsets from the current qpos; grippers stay absolute.
DELTA_KEYS = ["left_arm", "right_arm"]
DATA_TEMPLATE = Path(__file__).resolve().parents[1] / "configs/data/custom_cross_all.yaml"


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@njit(cache=True)
def dtw_progress(cost):
    n, m = cost.shape
    accumulated = np.full((n + 1, m + 1), np.inf)
    accumulated[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            accumulated[i, j] = cost[i - 1, j - 1] + min(
                accumulated[i - 1, j - 1], accumulated[i - 1, j], accumulated[i, j - 1],
            )
    sums = np.zeros(n)
    counts = np.zeros(n)
    i, j = n, m
    while i > 0 and j > 0:
        sums[i - 1] += j - 1
        counts[i - 1] += 1
        diagonal = accumulated[i - 1, j - 1]
        up = accumulated[i - 1, j]
        left = accumulated[i, j - 1]
        if diagonal <= up and diagonal <= left:
            i, j = i - 1, j - 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    progress = sums / counts / (m - 1)
    progress[0], progress[-1] = 0.0, 1.0
    return progress


def qpos_delta_norm_fields(episodes, max_offset: int, scale: str = "rms", min_range: float = 1e-3) -> dict:
    """Symmetric per-joint scales of q[t+k] - q[t] for 1 <= k <= max_offset.

    scale="max": largest offset, so every offset normalises into [-1, 1]. Typical chunk
      offsets then sit near 0.05 against unit diffusion noise and are lost in it.
    scale="rms": root mean square offset, so normalised offsets have unit scale like the
      noise; large motions exceed 1 and need a wider clip (qpos_delta_clip).
    Symmetric bounds map a zero offset (hold the current pose) to a normalised 0.
    """
    if scale not in ("max", "rms"):
        raise ValueError(f"Unknown delta scale: {scale}")
    largest = np.zeros(sum(WIDTHS))
    squares, count = np.zeros(sum(WIDTHS)), 0
    for qpos in episodes:
        for offset in range(1, min(max_offset, len(qpos) - 1) + 1):
            deltas = qpos[offset:] - qpos[:-offset]
            largest = np.maximum(largest, np.abs(deltas).max(axis=0))
            squares += np.square(deltas).sum(axis=0)
            count += len(deltas)
    measured = largest if scale == "max" else np.sqrt(squares / max(count, 1))
    fields, start = {}, 0
    for key, width in zip(KEYS, WIDTHS):
        if key in DELTA_KEYS:
            bound = np.maximum(measured[start:start + width], min_range)
            fields[f"{key}_delta"] = {"min": (-bound).tolist(), "delta": (2 * bound).tolist()}
        start += width
    return fields


def qpos_delta_horizon_rms_fields(episodes, horizon: int, min_range: float = 1e-3) -> dict:
    """Per-joint RMS scales of q[t+k] - q[t], independently for each horizon k."""
    if horizon <= 0 or min_range <= 0 or not np.isfinite(min_range):
        raise ValueError("horizon and min_range must be positive and finite")
    squares = np.zeros((horizon, sum(WIDTHS)), dtype=np.float64)
    counts = np.zeros(horizon, dtype=np.int64)
    for qpos in episodes:
        if qpos.ndim != 2 or qpos.shape[1] != sum(WIDTHS) or not np.isfinite(qpos).all():
            raise ValueError(f"Expected finite qpos with shape [T, {sum(WIDTHS)}]")
        for offset in range(1, min(horizon, len(qpos) - 1) + 1):
            deltas = qpos[offset:] - qpos[:-offset]
            squares[offset - 1] += np.square(deltas).sum(axis=0)
            counts[offset - 1] += len(deltas)
    if np.any(counts == 0):
        raise ValueError("Training episodes do not cover every requested horizon")
    measured = np.maximum(np.sqrt(squares / counts[:, None]), min_range)
    fields, start = {}, 0
    for key, width in zip(KEYS, WIDTHS):
        if key in DELTA_KEYS:
            fields[key] = measured[:, start:start + width].tolist()
        start += width
    return fields


def resample_indices(count: int, source_fps: int, target_fps: int) -> np.ndarray:
    if count < 2 or not 1 <= target_fps <= source_fps:
        raise ValueError("Need at least two frames and 1 <= target_fps <= source_fps")
    return np.unique(np.rint(np.arange(0, count - 1 + 1e-8, source_fps / target_fps)).astype(int))


def decode_rgb(encoded) -> Image.Image:
    with Image.open(BytesIO(bytes(encoded))) as image:
        return image.convert("RGB")


def convert_episode(archive, member: str, output: Path, source_fps: int, target_fps: int):
    with h5py.File(BytesIO(archive.read(member)), "r") as episode:
        qpos = np.asarray(episode["joint_action/vector"], dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != 14 or not np.isfinite(qpos).all():
            raise ValueError(f"Invalid qpos array: {member} {qpos.shape}")
        grouped = []
        for key, width in zip(KEYS, WIDTHS):
            field = np.asarray(episode[f"joint_action/{key}"])
            if field.shape != ((len(qpos),) if width == 1 else (len(qpos), width)):
                raise ValueError(f"Invalid joint field shape: {member} {key} {field.shape}")
            grouped.append(field.reshape(len(qpos), width))
        if not np.allclose(qpos, np.concatenate(grouped, axis=1), atol=1e-6):
            raise ValueError(f"joint_action.vector does not match ordered qpos fields: {member}")
        cameras = {
            camera: episode[f"observation/{camera}/rgb"]
            for camera in ("head_camera", "left_camera", "right_camera")
        }
        if any(len(frames) != len(qpos) for frames in cameras.values()):
            raise ValueError(f"Camera/qpos length mismatch: {member}")
        indices = resample_indices(len(qpos), source_fps, target_fps)
        if len(indices) < 2:
            raise ValueError(f"Episode is too short after resampling: {member}")
        output.mkdir(parents=True)
        for view in VIEWS:
            (output / view).mkdir()
        for frame_index, source_index in enumerate(indices):
            images = {camera: decode_rgb(frames[source_index]) for camera, frames in cameras.items()}
            head = images["head_camera"].resize((224, 224), Image.Resampling.BILINEAR)
            left, right = images["left_camera"], images["right_camera"]
            if left.size != right.size:
                raise ValueError(f"Unequal wrist image sizes in {member}")
            wrist = Image.new("RGB", (left.width + right.width, left.height))
            wrist.paste(left, (0, 0))
            wrist.paste(right, (left.width, 0))
            wrist = wrist.resize((224, 224), Image.Resampling.BILINEAR)
            head.save(output / VIEWS[0] / f"{frame_index:06d}.jpg", quality=95)
            wrist.save(output / VIEWS[1] / f"{frame_index:06d}.jpg", quality=95)
        sampled_qpos = qpos[indices]
        rows = []
        for values in sampled_qpos:
            row, offset = {}, 0
            for key, width in zip(KEYS, WIDTHS):
                row[key] = float(values[offset]) if width == 1 else values[offset:offset + width].tolist()
                offset += width
            rows.append(row)
        write_json(output / f"{output.name}.json", {"data": rows})
        write_json(output / "source.json", {
            "member": member, "source_fps": source_fps, "target_fps": target_fps,
            "source_indices": indices.tolist(),
        })
    return sampled_qpos


def build_data_config(root: Path, fps: int, delta_norm: str):
    if delta_norm not in ("rms", "max", "per_horizon_rms"):
        raise ValueError(f"Unknown delta scale: {delta_norm}")
    template = OmegaConf.load(DATA_TEMPLATE)
    train = template.train
    train.data_path = str(root / "train" / f"{DATASET}_video_paths.json")
    train.cam_mapping_dir = str(root / "mappings")
    train.joint_action_mapping_dir = str(root / "mappings")
    train.dataset_image_size = {DATASET: [224, 224]}
    train.dataset_fps = {DATASET: fps}
    train.action_frames = fps
    train.max_action_len = fps
    train.use_relative_action = False
    train.use_6d_rotation = False
    train.remove_static_frames = False
    train.use_augmentation = False
    train.task_video_drop_prob = 0.0
    train.task_text_drop_prob = 0.0
    train.pad_to_model_dims = True
    train.min_episode_seconds = 0.5
    train.qpos_delta_keys = list(DELTA_KEYS)
    train.qpos_delta_norm_mode = "per_horizon_rms" if delta_norm == "per_horizon_rms" else "shared"
    train.qpos_delta_clip = 5.0 if delta_norm in ("rms", "per_horizon_rms") else 1.0
    if delta_norm in ("rms", "per_horizon_rms"):
        train.sampling_interval_min_mult = 1.0
        train.sampling_interval_max_mult = 1.0
    cfg = OmegaConf.create({"data": {"train": train}})
    val = OmegaConf.create(OmegaConf.to_container(train, resolve=True))
    val.data_path = str(root / "val" / f"{DATASET}_video_paths.json")
    val.random_frame_sampling = False
    val.task_video_random_offset = False
    cfg.data.val = val
    return cfg


def prepare(args) -> None:
    root = args.output_dir.resolve()
    if root.exists():
        raise FileExistsError(
            f"Output already exists: {root}. Use a new directory; existing datasets are never overwritten."
        )
    if args.limit_episodes is not None and not 4 <= args.limit_episodes <= 50:
        raise ValueError("--limit-episodes must be between 4 and 50")
    if not 1 <= args.target_fps <= args.source_fps or args.target_fps % 4:
        raise ValueError("Require 1 <= target_fps <= source_fps and target_fps divisible by 4")
    archives = {}
    for task, stats in TRAIN_TASKS.items():
        path = args.raw_dir / "dataset" / task / ARCHIVE_NAME
        verify_archive(path, stats["size"], stats["sha256"])
        archives[task] = path
    root.mkdir(parents=True)
    for directory in ("train", "val", "mappings"):
        (root / directory).mkdir()
    records, task_records = [], {}
    for task, path in archives.items():
        task_records[task] = []
        with zipfile.ZipFile(path) as archive:
            members = sorted(
                (name for name in archive.namelist() if name.endswith(".hdf5") and "/data/" in name),
                key=lambda name: int(Path(name).stem.removeprefix("episode")),
            )
            if len(members) != 50:
                raise ValueError(f"Expected 50 HDF5 episodes in {path}, got {len(members)}")
            selected = members[:args.limit_episodes]
            val_count = max(2, round(len(selected) * 0.1))
            for index, member in enumerate(selected):
                split = "val" if index >= len(selected) - val_count else "train"
                output = root / split / task / Path(member).stem
                qpos = convert_episode(archive, member, output, args.source_fps, args.target_fps)
                instruction_member = str(Path(member).parents[1] / "instructions" / f"{output.name}.json")
                descriptions = json.loads(archive.read(instruction_member))
                instruction = descriptions["seen"][0].strip()
                if not instruction:
                    raise ValueError(f"Empty instruction: {instruction_member}")
                (output / "instruction.txt").write_text(instruction + "\n", encoding="utf-8")
                record = {"path": output, "qpos": qpos, "split": split, "task": task}
                records.append(record)
                task_records[task].append(record)
            logger.info("Converted %s: %d episodes", task, len(selected))

    training = [record["qpos"] for record in records if record["split"] == "train"]
    combined = np.concatenate(training)
    low, high = combined.min(axis=0), combined.max(axis=0)
    delta = np.maximum(high - low, 1e-6)
    norm_fields, offset = {}, 0
    for key, width in zip(KEYS, WIDTHS):
        norm_fields[key] = {"min": low[offset:offset + width].tolist(),
                            "delta": delta[offset:offset + width].tolist()}
        offset += width
    # "max" covers chunks up to action_frames * sampling_interval_max_mult frames (random spans);
    # "rms" is meant for fixed 24-frame spans (train with --fixed-chunk-span).
    max_offset = args.target_fps if args.delta_norm in ("rms", "per_horizon_rms") else int(
        args.target_fps * float(OmegaConf.load(DATA_TEMPLATE).train.sampling_interval_max_mult)
    )
    shared_scale = "rms" if args.delta_norm == "per_horizon_rms" else args.delta_norm
    norm_fields.update(qpos_delta_norm_fields(training, max_offset, shared_scale))
    mapping_entry = {"joint_keys": KEYS, "action_keys": KEYS, "norm_min_delta": norm_fields}
    if args.delta_norm == "per_horizon_rms":
        mapping_entry["qpos_delta_horizon_rms"] = qpos_delta_horizon_rms_fields(
            training, max_offset,
        )
    write_json(root / "mappings" / f"{DATASET}_joint_action_mapping.json", {str(root): mapping_entry})
    references = {}
    for task, episodes in task_records.items():
        train_episodes = [record for record in episodes if record["split"] == "train"]
        median = np.median([len(record["qpos"]) for record in train_episodes])
        reference = min(train_episodes, key=lambda record: (abs(len(record["qpos"]) - median), str(record["path"])))
        references[task] = str(reference["path"])
        for record in episodes:
            qpos = record["qpos"]
            if record is reference:
                progress = np.linspace(0, 1, len(qpos))
            else:
                cost = cdist((qpos - low) / delta, (reference["qpos"] - low) / delta, metric="sqeuclidean")
                progress = dtw_progress(cost)
            if not np.isfinite(progress).all() or np.any(np.diff(progress) < 0):
                raise ValueError(f"Invalid DTW progress: {record['path']}")
            write_json(record["path"] / "info_dtw.json", {
                "ref_path": str(reference["path"]),
                "method": "exact_qpos_dtw_to_training_median_length_reference",
                "aligned_progress": {str(i): float(p) for i, p in enumerate(progress)},
            })
            peers = [str(other["path"]) for other in episodes
                     if other is not record and other["split"] == record["split"]]
            if not peers:
                raise ValueError(f"No same-split task peers for {record['path']}")
            write_json(record["path"] / "task_paths.json", {"same": peers})
        logger.info("DTW labels: %s reference=%s", task, reference["path"].name)
    for split in ("train", "val"):
        write_json(root / split / f"{DATASET}_video_paths.json",
                   [str(record["path"]) for record in records if record["split"] == split])
    write_json(root / "mappings" / f"{DATASET}_cam_mapping.json", {
        str(record["path"].parent): VIEWS for record in records
    })
    OmegaConf.save(build_data_config(root, args.target_fps, args.delta_norm), root / "data_config.yaml")
    write_json(root / "preparation_manifest.json", {
        "status": "converted_with_dtw", "revision": REVISION, "dataset": DATASET,
        "train_tasks": list(TRAIN_TASKS), "held_out_tasks": ["click_bell"],
        "episodes": len(records), "train_episodes": len(training),
        "val_episodes": len(records) - len(training),
        "frames": sum(len(record["qpos"]) for record in records),
        "source_fps": args.source_fps, "target_fps": args.target_fps,
        "qpos_delta_norm": {"scale": args.delta_norm, "max_offset": max_offset},
        "references": references, "normalization_source": "training_episodes_only",
        "text_embeddings": "not_yet_computed",
    })
    logger.info("Prepared %d episodes: %s", len(records), root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-fps", type=int, default=30)
    parser.add_argument("--target-fps", type=int, choices=[24], default=24)
    parser.add_argument("--limit-episodes", type=int, help="Per-task limit for smoke validation (4..50)")
    parser.add_argument("--delta-norm", choices=["rms", "max", "per_horizon_rms"], default="rms",
                        help="Arm qpos-offset scale: shared RMS/max or separate RMS for each horizon step")
    args = parser.parse_args()
    start = time.monotonic()
    prepare(args)
    logger.info("Completed in %.2fs; next: compute instruction.pt and validate loader", time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
