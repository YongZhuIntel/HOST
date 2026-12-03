"""Test gripper predictions under rendered expert-state lateral TCP perturbations."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import zipfile

import h5py
import numpy as np
import yaml

FRAMES = (60, 64)
PREFIX = tuple(range(0, 60, 8))
OFFSETS_CM = (0, 3, 6, 9)
CAMERAS = ("head_camera", "left_camera", "right_camera")


def perturb_tcp(task, side, offset_cm, direction="lateral"):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    robot = task.robot
    entity = getattr(robot, f"{side}_entity")
    joints = getattr(robot, f"{side}_arm_joints")
    active = entity.get_active_joints()
    indices = [active.index(joint) for joint in joints]
    original = entity.get_qpos().copy()
    arm = original[indices].copy()
    get_pose = getattr(robot, f"get_{side}_tcp_pose")
    pose = np.asarray(get_pose())
    displacement = ([-1 if side == "left" else 1, 0, 0] if direction == "lateral"
                    else [0, -1, 0] if direction == "backward_y" else None)
    if displacement is None:
        raise ValueError(f"Unknown perturbation direction: {direction}")
    target = pose[:3] + np.asarray(displacement) * offset_cm / 100
    initial_rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])

    def residual(candidate):
        state = original.copy()
        state[indices] = candidate
        entity.set_qpos(state)
        current = np.asarray(get_pose())
        rotation = Rotation.from_quat(current[[4, 5, 6, 3]])
        return np.r_[(current[:3] - target) * 100,
                     (rotation * initial_rotation.inv()).as_rotvec() * (2 if direction == "lateral" else 10),
                     (candidate - arm) * 0.002]

    result = least_squares(residual, arm, bounds=(arm - 1.2, arm + 1.2),
                           diff_step=1e-4, max_nfev=300, xtol=1e-9, ftol=1e-9, gtol=1e-9)
    residual(result.x)
    actual = np.asarray(get_pose())
    position_error = float(np.linalg.norm(actual[:3] - target))
    angle = float((Rotation.from_quat(actual[[4, 5, 6, 3]]) * initial_rotation.inv()).magnitude())
    if position_error > 0.002 or angle > np.deg2rad(5):
        raise ValueError(f"{side} offset {offset_cm} cm: IK error {position_error:.4f} m, "
                         f"orientation {np.rad2deg(angle):.2f} degrees: {result.message}")
    if not result.success:
        print(f"IK reached tolerances without optimizer convergence: {side}, {offset_cm} cm: "
              f"{result.message}", flush=True)
    return result.x - arm, position_error, float(np.rad2deg(angle)), result.success, result.message


def open_grippers(robot, value):
    entity = robot.left_entity
    active = entity.get_active_joints()
    position = entity.get_qpos().copy()
    for side in ("left", "right"):
        scale = getattr(robot, f"{side}_gripper_scale")
        real_value = scale[0] + value * (scale[1] - scale[0])
        for joint, multiplier, bias in getattr(robot, f"{side}_gripper"):
            target = real_value * multiplier + bias
            position[active.index(joint)] = target
            joint.set_drive_target(target)
        setattr(robot, f"{side}_gripper_val", value)
    entity.set_qpos(position)


def capture(args):
    if os.environ.get("ROBOTWIN_CAMERA_SHADER") != "default" or os.environ.get("ROBOTWIN_CAMERA_NEAR") != "0.02":
        raise ValueError("Expected default camera shader with near=0.02")
    if os.environ.get("ROBOTWIN_LIFT_POT_MODEL_ID") != "0":
        raise ValueError("Expected pot model 0")
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot
    from evaluate_robotwin_xpu_execution import observe_task

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(task_name="lift_pot", task_config="demo_clean", render_freq=0, save_data=False,
                  need_plan=False, dual_arm_embodied=True, left_robot_file=robot_dir,
                  right_robot_file=robot_dir, left_embodiment_config=robot_config,
                  right_embodiment_config=robot_config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with zipfile.ZipFile(args.archive) as archive:
        base = "aloha-agilex_clean_50"
        seeds = list(map(int, archive.read(f"{base}/seed.txt").split()))
        for episode in args.episodes:
            prepared = args.prepared_dir / "train/lift_pot" / f"episode{episode}"
            source = json.loads((prepared / "source.json").read_text())
            if source["member"] != f"{base}/data/episode{episode}.hdf5":
                raise ValueError("Unexpected episode source")
            indices = np.asarray(source["source_indices"])
            with h5py.File(BytesIO(archive.read(source["member"])), "r") as hdf5:
                qpos = np.asarray(hdf5["joint_action/vector"], dtype=np.float32)[indices]
            trajectory = pickle.loads(archive.read(f"{base}/_traj_data/episode{episode}.pkl"))
            task = lift_pot()
            task.setup_demo(now_ep_num=episode, seed=seeds[episode], **config)
            arrays = {}
            try:
                if task.model_id != 0:
                    raise ValueError("Unexpected pot model")
                task.set_path_lst({**config, **trajectory})
                wanted = {int(indices[frame]): frame for frame in (*args.prefix, *args.frames)}
                count = [0]
                captured = []

                def take_picture():
                    source_frame = count[0]
                    count[0] += 1
                    if source_frame not in wanted:
                        return
                    frame = wanted[source_frame]
                    base_state = observe_task(task)
                    np.testing.assert_allclose(base_state["qpos"], qpos[frame], atol=1e-4, rtol=0)
                    robot = task.robot
                    entity = robot.left_entity
                    if entity != robot.right_entity:
                        raise ValueError("Expected shared dual-arm articulation")
                    position, velocity = entity.get_qpos().copy(), entity.get_qvel().copy()
                    joint_lists = (robot.left_arm_joints, robot.right_arm_joints)
                    drives = [[float(joint.get_drive_target()[0]) for joint in joints] for joints in joint_lists]
                    gripper_joints = [joint for side in ("left", "right")
                                      for joint, _, _ in getattr(robot, f"{side}_gripper")]
                    gripper_drives = [float(joint.get_drive_target()[0]) for joint in gripper_joints]
                    gripper_values = (robot.left_gripper_val, robot.right_gripper_val)
                    if frame in args.prefix:
                        obs = task.get_obs()
                        arrays[f"f{frame}_prefix_state"] = np.asarray(base_state["qpos"], dtype=np.float32)
                        for camera in CAMERAS:
                            arrays[f"f{frame}_prefix_{camera}"] = obs["observation"][camera]["rgb"].copy()
                    offsets = OFFSETS_CM if frame in args.frames else (0,)
                    for offset in offsets:
                        entity.set_qpos(position)
                        for joint, value in zip(gripper_joints, gripper_drives):
                            joint.set_drive_target(value)
                        robot.left_gripper_val, robot.right_gripper_val = gripper_values
                        if args.open_gripper_from is not None and frame in args.frames and frame >= args.open_gripper_from:
                            open_grippers(robot, 0.5)
                        details = []
                        for side, joints, original_drives in zip(("left", "right"), joint_lists, drives):
                            if offset:
                                try:
                                    delta, error, angle, converged, message = perturb_tcp(task, side, offset, args.direction)
                                except ValueError as exc:
                                    raise ValueError(f"episode {episode}, frame {frame}: {exc}") from exc
                            else:
                                delta, error, angle, converged, message = np.zeros(6), 0.0, 0.0, True, "baseline"
                            for joint, value in zip(joints, np.asarray(original_drives) + delta):
                                joint.set_drive_target(value)
                            details.append({"ik_position_error_m": error, "orientation_error_deg": angle,
                                            "max_joint_change_rad": float(np.max(np.abs(delta))),
                                            "optimizer_converged": bool(converged), "optimizer_message": message})
                        obs = task.get_obs()
                        state = observe_task(task)
                        np.testing.assert_allclose(obs["joint_action"]["vector"], state["qpos"], atol=1e-6, rtol=0)
                        np.testing.assert_allclose(state["pot_pose"], base_state["pot_pose"], atol=1e-7, rtol=0)
                        if args.open_gripper_from is not None and frame in args.frames and frame >= args.open_gripper_from:
                            np.testing.assert_allclose(np.asarray(state["qpos"])[[6, 13]], 0.5, atol=1e-6, rtol=0)
                            active = entity.get_active_joints()
                            physical = entity.get_qpos()
                            for joint in gripper_joints:
                                np.testing.assert_allclose(physical[active.index(joint)], joint.get_drive_target()[0],
                                                           atol=1e-6, rtol=0)
                        key = f"f{frame}_d{offset}"
                        arrays[f"{key}_state"] = np.asarray(state["qpos"], dtype=np.float32)
                        for camera in CAMERAS:
                            arrays[f"{key}_{camera}"] = obs["observation"][camera]["rgb"].copy()
                        if frame in args.frames:
                            tcp = np.asarray([robot.get_left_tcp_pose()[:3], robot.get_right_tcp_pose()[:3]])
                            records.append({"episode": episode, "scene_seed": seeds[episode], "frame": frame,
                                            "offset_cm": offset, "input_state": state, "tcp_m": tcp.tolist(),
                                            "perturbation": details})
                    entity.set_qpos(position)
                    entity.set_qvel(velocity)
                    for joint, value in zip(gripper_joints, gripper_drives):
                        joint.set_drive_target(value)
                    robot.left_gripper_val, robot.right_gripper_val = gripper_values
                    for joints, original_drives in zip(joint_lists, drives):
                        for joint, value in zip(joints, original_drives):
                            joint.set_drive_target(value)
                    np.testing.assert_allclose(observe_task(task)["qpos"], base_state["qpos"], atol=1e-7, rtol=0)
                    captured.append(frame)

                task._take_picture = take_picture
                task.play_once()
                if set(captured) != set((*args.prefix, *args.frames)):
                    raise ValueError(f"Missing replay frames: {captured}")
                np.savez_compressed(args.output_dir / f"episode{episode}.npz", **arrays)
                print(f"Captured episode {episode}", flush=True)
            finally:
                task.close_env(clear_cache=True)
    (args.output_dir / "capture.json").write_text(json.dumps({
        "archive": str(args.archive), "prepared_dir": str(args.prepared_dir),
        "episodes": args.episodes, "frames": args.frames, "prefix_frames": args.prefix,
        "offsets_cm": OFFSETS_CM, "direction": args.direction,
        "open_gripper_from": args.open_gripper_from, "records": records,
        "note": "Static teleport with synchronized images and state, not collision-validated.",
    }, indent=2, allow_nan=False) + "\n")


def predict(args):
    import torch

    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "deploy"), str(root / "policy_training/eval/real_openloop"),
                    str(root / "policy_training")]
    from host_robotwin_policy import HostRobotwinPolicy
    from policy.host_wrapper import _load_demo_frames
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    torch.use_deterministic_algorithms(True)
    capture = json.loads((args.output_dir / "capture.json").read_text())
    frames, prefix, offsets = capture["frames"], capture["prefix_frames"], capture["offsets_cm"]
    destination = args.output_dir / f"predictions_{args.label}.json"
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(capture["archive"]) as archive, tempfile.TemporaryDirectory() as temp:
        demo = Path(temp) / "episode3.hdf5"
        demo.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
        reset = {"reset": True, "demo_frames": _load_demo_frames(demo, 30, 24)}
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint.resolve(strict=True)), dataset_name="robotwin_aloha_joint",
        views=["head_camera", "wrist_camera"], diffusion_steps=1, device="xpu:0", text_device="cpu",
        task_window_mode="centered_uniform",
    )
    evaluator.model.num_inference_steps_progress = 10
    policy = HostRobotwinPolicy(evaluator, ["head_camera", "wrist_camera"],
                               execute_steps=8, deterministic_seed=True)
    rows = []
    for episode in capture["episodes"]:
        instruction = (Path(capture["prepared_dir"]) / "train/lift_pot" / f"episode{episode}"
                       / "instruction.txt").read_text().strip()
        with np.load(args.output_dir / f"episode{episode}.npz") as arrays:
            def request(frame, offset, seed, prefix_frame=False):
                key = f"f{frame}_prefix" if prefix_frame and f"f{frame}_prefix_state" in arrays else f"f{frame}_d{offset}"
                return {"observation.state": arrays[f"{key}_state"],
                        "observation.images.cam_high": arrays[f"{key}_head_camera"],
                        "observation.images.cam_left_wrist": arrays[f"{key}_left_camera"],
                        "observation.images.cam_right_wrist": arrays[f"{key}_right_camera"],
                        "task": instruction, "seed": seed}

            for seed in args.seeds:
                policy.infer(reset)
                used_prefix = set()
                for frame in frames:
                    for earlier in prefix:
                        if earlier < frame and earlier not in used_prefix:
                            policy.infer(request(earlier, 0, seed, prefix_frame=True))
                            used_prefix.add(earlier)
                    initial_progress = evaluator.predicted_task_frame_idx
                    if initial_progress is None:
                        raise ValueError("Expert prefix did not yield predicted progress")
                    common_indices = None
                    for offset in offsets:
                        evaluator.predicted_task_frame_idx = initial_progress
                        action = policy.infer(request(frame, offset, seed))["action"]
                        indices = list(evaluator.current_video_indices)
                        if common_indices is None:
                            common_indices = indices
                        elif indices != common_indices:
                            raise ValueError("Demonstration windows differ across perturbations")
                        rows.append({"episode": episode, "frame": frame, "offset_cm": offset,
                                     "seed": seed, "initial_demo_frame": initial_progress,
                                     "demo_indices": indices, "next_demo_frame": evaluator.predicted_task_frame_idx,
                                     "action": action.tolist()})
                    evaluator.predicted_task_frame_idx = initial_progress
            print(f"{args.label}: episode {episode} complete", flush=True)
    with destination.open("x") as stream:
        json.dump({"checkpoint": str(args.checkpoint.resolve()), "rows": rows}, stream,
                  indent=2, allow_nan=False)
        stream.write("\n")


def summarize(args):
    root = args.output_dir
    capture = json.loads((root / "capture.json").read_text())
    frames, offsets = capture["frames"], capture["offsets_cm"]
    direction = capture.get("direction", "lateral")
    records = {(r["episode"], r["frame"], r["offset_cm"]): r for r in capture["records"]}
    expected_cases = {(e, f, d) for e in capture["episodes"] for f in frames for d in offsets}
    if len(records) != len(capture["records"]) or set(records) != expected_cases:
        raise ValueError("Incomplete or duplicate capture cases")
    results = {}
    for label in ("control", "recovery"):
        prediction = json.loads((root / f"predictions_{label}.json").read_text())
        rows = prediction["rows"]
        indexed = {(r["episode"], r["frame"], r["offset_cm"], r["seed"]): r for r in rows}
        expected = {(e, f, d, s) for e, f, d in expected_cases for s in args.seeds}
        if len(indexed) != len(rows) or set(indexed) != expected:
            raise ValueError(f"Incomplete or duplicate predictions for {label}")
        grouped = {}
        for frame in frames:
            for offset in offsets:
                actions, initials, deltas, distances = [], [], [], []
                for episode in capture["episodes"]:
                    base = records[(episode, frame, 0)]
                    state = records[(episode, frame, offset)]
                    displacement = np.asarray(state["tcp_m"]) - np.asarray(base["tcp_m"])
                    desired = (np.array([[-offset, 0, 0], [offset, 0, 0]]) if direction == "lateral"
                               else np.array([[0, -offset, 0], [0, -offset, 0]])) / 100
                    if np.max(np.abs(displacement - desired)) > 0.002:
                        raise ValueError(f"TCP displacement outside tolerance: {episode}/{frame}/{offset}")
                    np.testing.assert_allclose(state["input_state"]["pot_pose"], base["input_state"]["pot_pose"],
                                               atol=1e-7, rtol=0)
                    initial = np.asarray(state["input_state"]["qpos"])[[6, 13]]
                    np.testing.assert_allclose(initial, np.asarray(base["input_state"]["qpos"])[[6, 13]],
                                               atol=1e-7, rtol=0)
                    for seed in args.seeds:
                        row, reference = indexed[(episode, frame, offset, seed)], indexed[(episode, frame, 0, seed)]
                        if (row["initial_demo_frame"] != reference["initial_demo_frame"]
                                or row["demo_indices"] != reference["demo_indices"]):
                            raise ValueError("Paired demo context mismatch")
                        action, base_action = np.asarray(row["action"]), np.asarray(reference["action"])
                        if (action.shape != (8, 14) or base_action.shape != (8, 14)
                                or not np.isfinite(action).all()):
                            raise ValueError("Invalid prediction")
                        actions.append(action[:, [6, 13]])
                        initials.append(initial)
                        deltas.append(action[-1, [6, 13]] - base_action[-1, [6, 13]])
                        distances.append([state["input_state"]["left_tcp_to_grasp"],
                                          state["input_state"]["right_tcp_to_grasp"]])
                actions, initials, deltas, distances = map(np.asarray, (actions, initials, deltas, distances))
                end = actions[:, -1]
                grouped[f"frame{frame}_offset{offset}"] = {
                    "count": len(end), "mean_initial_left_right": initials.mean(axis=0).tolist(),
                    "mean_eighth_left_right": end.mean(axis=0).tolist(),
                    "mean_eighth_minus_initial": (end - initials).mean(axis=0).tolist(),
                    "eighth_less_than_initial_minus_0_05": (end < initials - 0.05).sum(axis=0).tolist(),
                    "any_first_eight_below_0_2": (actions.min(axis=1) < 0.2).sum(axis=0).tolist(),
                    "any_first_eight_below_0_1": (actions.min(axis=1) < 0.1).sum(axis=0).tolist(),
                    "eighth_below_0_1": (end < 0.1).sum(axis=0).tolist(),
                    "input_distance_to_grasp_range_m": [distances.min(axis=0).tolist(),
                                                        distances.max(axis=0).tolist()],
                    "mean_eighth_minus_unperturbed": deltas.mean(axis=0).tolist(),
                    "eighth_greater_than_unperturbed": (deltas > 0).sum(axis=0).tolist(),
                }
        results[label] = {"checkpoint": prediction["checkpoint"], "groups": grouped}
    output = {"episodes": capture["episodes"], "seeds": args.seeds, "results": results,
              "note": "Static rendered intervention; 8 predicted targets, not executed or collision-validated."}
    with (root / "summary.json").open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(results, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "predict", "summarize"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip"))
    parser.add_argument("--prepared-dir", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117"))
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--frames", type=int, nargs="+", default=list(FRAMES))
    parser.add_argument("--direction", choices=("lateral", "backward_y"), default="lateral")
    parser.add_argument("--open-gripper-from", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args()
    if (not args.frames or args.frames != sorted(set(args.frames)) or args.frames[0] <= 0
            or (args.open_gripper_from is not None and args.open_gripper_from < 0)):
        parser.error("Frames must be sorted, distinct and positive; open-gripper-from must be nonnegative")
    args.prefix = list(range(0, max(args.frames), 8))
    if min(args.episodes + args.seeds) < 0 or len(set(args.episodes)) != len(args.episodes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Episodes and seeds must be distinct and nonnegative")
    if args.mode == "capture":
        capture(args)
    elif args.mode == "predict":
        if args.checkpoint is None or args.label not in ("control", "recovery"):
            parser.error("predict requires --checkpoint and --label control or recovery")
        predict(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
