"""Compare paired checkpoint predictions on expert replay and score TCP positions."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import yaml


def predict(args, manifest):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "deploy"), str(root / "policy_training/eval/real_openloop")]
    from evaluate_robotwin_xpu_expert_replay import input_request
    from host_robotwin_policy import HostRobotwinPolicy
    from policy.host_wrapper import _load_demo_frames
    from self_grounded_predictor_eval import SelfGroundedPredictorEval
    import torch

    model_root = "/llm/models/HOST"
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=f"{model_root}/diffsynth", DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=f"{model_root}/.cache/huggingface",
        TORCH_HOME=f"{model_root}/.cache/torch", XFORMERS_DISABLED="1",
    )
    torch.use_deterministic_algorithms(True)
    with zipfile.ZipFile(manifest["archive"]) as archive, tempfile.TemporaryDirectory() as temp:
        demo = Path(temp) / "episode3.hdf5"
        demo.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
        request = {"reset": True, "demo_frames": _load_demo_frames(demo, 30, 24)}
    views = ["head_camera", "wrist_camera"]
    reference_windows = {}
    rows = []
    for label, checkpoint in zip(("baseline", "tail"), args.checkpoints):
        checkpoint = checkpoint.resolve(strict=True)
        evaluator = SelfGroundedPredictorEval(
            checkpoint_dir=str(checkpoint), dataset_name="robotwin_aloha_joint", views=views,
            diffusion_steps=1, device="xpu:0", text_device="xpu:1",
            task_window_mode="centered_uniform",
        )
        evaluator.model.num_inference_steps_progress = 10
        policy = HostRobotwinPolicy(evaluator, views, execute_steps=8, deterministic_seed=True)
        for episode in manifest["episodes"]:
            directory = Path(manifest["prepared_dir"]) / "train" / "lift_pot" / f"episode{episode}"
            instruction = (directory / "instruction.txt").read_text().strip()
            policy.infer(request)
            with np.load(args.replay_dir / f"episode{episode}.npz") as replay:
                np.testing.assert_allclose(replay["qpos"], replay["original_qpos"], atol=1e-4, rtol=0)
                if not set(args.frames).issubset(replay["sampled_frames"]):
                    raise ValueError(f"Missing requested replay frames in episode {episode}")
                for frame in replay["sampled_frames"].tolist():
                    if frame > max(args.frames):
                        break
                    key = (episode, frame)
                    if label == "baseline":
                        reference_windows[key] = (evaluator.predicted_task_frame_idx, None)
                    else:
                        if frame not in args.frames:
                            continue
                        evaluator.predicted_task_frame_idx = reference_windows[key][0]
                    action = policy.infer(input_request(replay, {}, frame, "raster", instruction, 0))["action"]
                    if frame not in args.frames:
                        continue
                    indices = list(map(int, evaluator.current_video_indices))
                    if label == "baseline":
                        reference_windows[key] = (reference_windows[key][0], indices)
                    elif indices != reference_windows[key][1]:
                        raise ValueError(f"Demonstration window mismatch for {key}")
                    rows.append({
                        "label": label, "checkpoint": str(checkpoint), "episode": episode, "frame": frame,
                        "seed": 0, "instruction": instruction, "video_indices": indices,
                        "action": action.tolist(),
                    })
            print(f"{label} episode {episode}: predicted frames {args.frames}", flush=True)
        del policy, evaluator
        gc.collect()
        torch.xpu.empty_cache()
    with (args.output_dir / "predictions.json").open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)


def tcp_positions(robot, targets):
    result = []
    for side, arm in (("left", slice(0, 6)), ("right", slice(7, 13))):
        entity = getattr(robot, f"{side}_entity")
        get_tcp = getattr(robot, f"get_{side}_tcp_pose")
        active = entity.get_active_joints()
        indices = [active.index(joint) for joint in getattr(robot, f"{side}_arm_joints")]
        start = entity.get_qpos().copy()
        initial_tcp = get_tcp()[:3]
        try:
            positions = []
            for target in targets:
                qpos = start.copy()
                qpos[indices] = target[arm]
                entity.set_qpos(qpos)
                positions.append(get_tcp()[:3])
        finally:
            entity.set_qpos(start)
        np.testing.assert_allclose(get_tcp()[:3], initial_tcp, atol=1e-6, rtol=0)
        result.append(positions)
    return np.asarray(result).transpose(1, 0, 2)


def score(args, manifest):
    rows = json.loads((args.output_dir / "predictions.json").read_text())
    with zipfile.ZipFile(manifest["archive"]) as archive:
        seeds = list(map(int, archive.read("aloha-agilex_clean_50/seed.txt").split()))
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    embodiments = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())
    robot_dir = embodiments["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(
        task_name="lift_pot", task_config="demo_clean", render_freq=0,
        save_data=False, need_plan=False, dual_arm_embodied=True,
        left_robot_file=robot_dir, right_robot_file=robot_dir,
        left_embodiment_config=robot_config, right_embodiment_config=robot_config,
    )
    scored = []
    for episode in manifest["episodes"]:
        task = lift_pot()
        task.setup_demo(now_ep_num=episode, seed=seeds[episode], **config)
        try:
            with np.load(args.replay_dir / f"episode{episode}.npz") as replay:
                qpos = replay["original_qpos"]
            for frame in args.frames:
                paired = {row["label"]: row for row in rows
                          if row["episode"] == episode and row["frame"] == frame}
                if set(paired) != {"baseline", "tail"} or frame + 8 >= len(qpos):
                    raise ValueError(f"Incomplete unpadded pair for episode {episode}, frame {frame}")
                expert = qpos[frame + 1:frame + 9]
                candidates = [paired[label]["action"] for label in ("baseline", "tail")]
                candidates.append(np.repeat(qpos[frame:frame + 1], 8, axis=0))
                positions = tcp_positions(task.robot, np.vstack([expert, *candidates])).reshape(4, 8, 2, 3)
                errors = 100 * np.linalg.norm(positions[1:] - positions[0:1], axis=-1)
                for label, error in zip(("baseline", "tail", "hold"), errors):
                    scored.append({
                        "episode": episode, "frame": frame, "label": label,
                        "tcp_error_cm_by_step_left_right": error.tolist(),
                        "tcp_endpoint_left_right_cm": error[-1].tolist(),
                    })
        finally:
            task.close_env()
    summary = {}
    for label in ("baseline", "tail", "hold"):
        errors = np.asarray([row["tcp_error_cm_by_step_left_right"]
                             for row in scored if row["label"] == label])
        summary[label] = {
            "count": len(errors),
            "mean_tcp_error_by_step_left_right_cm": errors.mean(axis=0).tolist(),
            "median_endpoint_left_right_cm": np.median(errors[:, -1], axis=0).tolist(),
            "per_frame_mean_endpoint_left_right_cm": {
                frame: np.mean([row["tcp_endpoint_left_right_cm"] for row in scored
                                if row["label"] == label and row["frame"] == frame], axis=0).tolist()
                for frame in args.frames
            },
        }
    with (args.output_dir / "tcp_summary.json").open("x") as stream:
        json.dump({"summary": summary, "rows": scored}, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score"))
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoints", nargs=2, type=Path)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--frames", type=int, nargs="+", default=[48, 56, 64, 72, 80])
    args = parser.parse_args()
    args.replay_dir = args.replay_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    manifest = json.loads((args.replay_dir / "manifest.json").read_text())
    if (manifest["split"], manifest["camera_shader"], manifest["camera_near"]) != ("train", "default", 0.02):
        raise ValueError("Expected training replay with the deployment raster camera")
    if min(args.frames) < 0 or len(set(args.frames)) != len(args.frames):
        parser.error("Frames must be distinct and nonnegative")
    if args.mode == "predict":
        if args.checkpoints is None:
            parser.error("predict requires two --checkpoints")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        predict(args, manifest)
    else:
        score(args, manifest)


if __name__ == "__main__":
    main()
