"""Replay a trusted RoboTwin expert trajectory and capture deployment camera observations."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import zipfile

import h5py
import numpy as np
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--archive", type=Path, required=True,
                        help="Trusted official lift_pot archive (contains pickle trajectories)")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[45, 46, 47, 48, 49])
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--capture-frames", type=int, nargs="+",
                        help="Capture these exact 24 fps frame indices instead of using stride")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    args = parser.parse_args()
    if args.capture_frames is not None and min(args.capture_frames) < 0:
        parser.error("Capture frames must be nonnegative")
    capture_frames = None if args.capture_frames is None else set(args.capture_frames)
    if args.stride < 1 or len(set(args.episodes)) != len(args.episodes) or min(args.episodes) < 0:
        parser.error("episodes must be distinct and nonnegative; stride must be positive")
    if os.environ.get("ROBOTWIN_CAMERA_SHADER") != "default":
        raise ValueError("Set ROBOTWIN_CAMERA_SHADER=default before launching replay")
    if float(os.environ.get("ROBOTWIN_CAMERA_NEAR", "0")) != 0.02:
        raise ValueError("Set ROBOTWIN_CAMERA_NEAR=0.02 before launching replay")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    with open("task_config/demo_clean.yml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    with open(Path(CONFIGS_PATH) / "_embodiment_config.yml", encoding="utf-8") as file:
        embodiments = yaml.safe_load(file)
    if config["embodiment"] != ["aloha-agilex"]:
        raise ValueError("Replay expects the original aloha-agilex embodiment")
    robot_dir = embodiments["aloha-agilex"]["file_path"]
    with open(Path(robot_dir) / "config.yml", encoding="utf-8") as file:
        robot_config = yaml.safe_load(file)
    config.update(
        task_name="lift_pot", task_config="demo_clean", render_freq=0,
        save_data=False, need_plan=False, dual_arm_embodied=True,
        left_robot_file=robot_dir, right_robot_file=robot_dir,
        left_embodiment_config=robot_config, right_embodiment_config=robot_config,
    )

    args.output_dir.mkdir(parents=True)
    with zipfile.ZipFile(args.archive) as archive:
        base = "aloha-agilex_clean_50"
        seeds = [int(value) for value in archive.read(f"{base}/seed.txt").split()]
        for episode_id in args.episodes:
            prepared = args.prepared_dir / args.split / "lift_pot" / f"episode{episode_id}"
            source = json.loads((prepared / "source.json").read_text())
            source_indices = np.asarray(source["source_indices"], dtype=np.int64)
            if (source["source_fps"], source["target_fps"]) != (30, 24):
                raise ValueError(f"Unexpected sampling rates for {prepared}")
            with h5py.File(BytesIO(archive.read(source["member"])), "r") as hdf5:
                original_qpos = np.asarray(hdf5["joint_action/vector"], dtype=np.float32)
            if (len(source_indices) < 2 or np.any(np.diff(source_indices) <= 0)
                    or source_indices[0] != 0 or source_indices[-1] >= len(original_qpos)):
                raise ValueError(f"Invalid source indices for {prepared}")
            # Only load archives from trusted sources: pickle can execute arbitrary code.
            trajectory = pickle.loads(archive.read(f"{base}/_traj_data/episode{episode_id}.pkl"))
            task = lift_pot()
            task.setup_demo(now_ep_num=episode_id, seed=seeds[episode_id], **config)
            try:
                if task.model_id != 0:
                    raise ValueError(f"Episode {episode_id} is not the expected base0 pot")
                task.set_path_lst({**config, **trajectory})
                wanted = {int(source_index): index for index, source_index in enumerate(source_indices)}
                replay_qpos = []
                selected = []
                images = {name: [] for name in ("head_camera", "left_camera", "right_camera")}
                counter = [0]

                def capture():
                    source_frame = counter[0]
                    counter[0] += 1
                    if source_frame not in wanted:
                        return
                    frame = wanted[source_frame]
                    qpos = np.asarray(
                        task.robot.get_left_arm_jointState() + task.robot.get_right_arm_jointState(),
                        dtype=np.float32,
                    )
                    if qpos.shape != (14,) or not np.isfinite(qpos).all():
                        raise ValueError(f"Invalid replay qpos at source frame {source_frame}")
                    replay_qpos.append(qpos)
                    capture_frame = (frame % args.stride == 0 if capture_frames is None
                                     else frame in capture_frames)
                    if capture_frame and frame + 1 < len(source_indices):
                        obs = task.get_obs()
                        if not np.allclose(obs["joint_action"]["vector"], qpos, atol=1e-6):
                            raise ValueError("Camera observation and replay qpos are not synchronized")
                        selected.append(frame)
                        for name in images:
                            images[name].append(obs["observation"][name]["rgb"])

                task._take_picture = capture
                task.play_once()
                if counter[0] != len(original_qpos) or len(replay_qpos) != len(source_indices):
                    raise ValueError(
                        f"Replay frame count mismatch for episode {episode_id}: "
                        f"replay={counter[0]} original={len(original_qpos)} "
                        f"sampled={len(replay_qpos)}/{len(source_indices)}"
                    )
                replay_qpos = np.asarray(replay_qpos)
                original_sampled = original_qpos[source_indices]
                difference = np.abs(replay_qpos - original_sampled)
                output = args.output_dir / f"episode{episode_id}.npz"
                np.savez_compressed(
                    output, qpos=replay_qpos, original_qpos=original_sampled,
                    sampled_frames=np.asarray(selected), source_indices=source_indices,
                    **{name: np.stack(frames) for name, frames in images.items()},
                )
                print(
                    f"episode{episode_id} seed={seeds[episode_id]} model_id={task.model_id} "
                    f"frames={len(source_indices)} captures={len(selected)} "
                    f"replay_vs_original_qpos_mae={difference.mean():.6f} "
                    f"max={difference.max():.6f}", flush=True,
                )
            finally:
                task.close_env()
    (args.output_dir / "manifest.json").write_text(json.dumps({
        "archive": str(args.archive.resolve()), "prepared_dir": str(args.prepared_dir.resolve()),
        "episodes": args.episodes, "stride": args.stride,
        "capture_frames": args.capture_frames,
        "split": args.split,
        "camera_shader": os.environ["ROBOTWIN_CAMERA_SHADER"],
        "camera_near": float(os.environ["ROBOTWIN_CAMERA_NEAR"]),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
