"""Replay expert targets or run the deployed policy through RoboTwin take_action."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import zipfile

import h5py
import numpy as np
import yaml


def pose_values(pose):
    return [float(value) for value in np.r_[pose.p, pose.q]]


def qpos(task):
    return np.asarray(
        task.robot.get_left_arm_jointState() + task.robot.get_right_arm_jointState(),
        dtype=np.float32,
    )


def observe_task(task):
    left = np.asarray(task.robot.get_left_tcp_pose()[:3])
    right = np.asarray(task.robot.get_right_tcp_pose()[:3])
    left_target = np.asarray(task.pot.get_contact_point(0)[:3])
    right_target = np.asarray(task.pot.get_contact_point(1)[:3])
    real_left = task.robot.get_left_arm_real_jointState()
    real_right = task.robot.get_right_arm_real_jointState()
    return {
        "qpos": qpos(task).tolist(), "physical_arm_qpos": list(map(float, real_left[:-1] + real_right[:-1])),
        "pot_pose": pose_values(task.pot.get_pose()),
        "left_tcp_to_grasp": float(np.linalg.norm(left - left_target)),
        "right_tcp_to_grasp": float(np.linalg.norm(right - right_target)),
    }


def expert_targets(archive, prepared, episode_id):
    source = json.loads((prepared / "source.json").read_text())
    if (source["source_fps"], source["target_fps"]) != (30, 24):
        raise ValueError(f"Unexpected sampling rates in {prepared}")
    expected_member = f"aloha-agilex_clean_50/data/episode{episode_id}.hdf5"
    if source["member"] != expected_member:
        raise ValueError(f"Unexpected episode source in {prepared}")
    with h5py.File(BytesIO(archive.read(source["member"])), "r") as hdf5:
        raw = np.asarray(hdf5["joint_action/vector"], dtype=np.float32)
    indices = np.asarray(source["source_indices"], dtype=np.int64)
    if (raw.ndim != 2 or raw.shape[1] != 14 or not np.isfinite(raw).all()
            or len(indices) < 2 or indices[0] != 0
            or np.any(np.diff(indices) <= 0) or indices[-1] >= len(raw)):
        raise ValueError(f"Invalid expert targets or source indices in {prepared}")
    return raw[indices], indices


def instrument_topp(task, events):
    for side in ("left", "right"):
        planner = getattr(task.robot, f"{side}_mplib_planner")
        original = planner.TOPP

        def wrapped(path, *args, _side=side, _original=original, **kwargs):
            event = {
                "step": task.take_action_cnt, "side": _side,
                "path_max_delta": float(np.max(np.abs(np.asarray(path)[-1] - np.asarray(path)[0]))),
            }
            try:
                result = _original(path, *args, **kwargs)
            except Exception as exc:
                events.append({**event, "error": f"{type(exc).__name__}: {exc}"})
                raise
            if len(result[1]) == 0:
                events.append({**event, "error": "TOPP returned no positions"})
            return result

        planner.TOPP = wrapped


def policy_inference_seed(repeat_seed, episode, chunk):
    if any(type(value) is not int or value < 0 for value in (repeat_seed, episode, chunk)):
        raise ValueError("Policy repeat seed, episode and chunk must be nonnegative integers")
    key = f"robotwin-policy-v1:{repeat_seed}:{episode}:{chunk}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("expert", "model"), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--max-actions", type=int, help="Stop after this many executed actions")
    parser.add_argument("--expected-checkpoint", type=Path, help="Require this model checkpoint on the server")
    parser.add_argument("--approach-metrics", action="store_true", help="Measure expert path and grasp distances")
    parser.add_argument("--policy-seed", type=int,
                        help="Set deterministic paired policy noise seed, distinct from the scene seed")
    args = parser.parse_args()
    if min(args.episodes) < 0 or len(set(args.episodes)) != len(args.episodes):
        parser.error("Episodes must be distinct and nonnegative")
    if args.max_actions is not None and args.max_actions < 1:
        parser.error("--max-actions must be positive")
    if args.expected_checkpoint is not None:
        if args.mode != "model":
            parser.error("--expected-checkpoint requires model mode")
        args.expected_checkpoint = args.expected_checkpoint.resolve(strict=True)
    if args.policy_seed is not None and (args.mode != "model" or args.policy_seed < 0):
        parser.error("--policy-seed requires model mode and a nonnegative integer")
    if os.environ.get("ROBOTWIN_CAMERA_SHADER") != "default" or os.environ.get("ROBOTWIN_CAMERA_NEAR") != "0.02":
        raise ValueError("Set ROBOTWIN_CAMERA_SHADER=default and ROBOTWIN_CAMERA_NEAR=0.02")
    if os.environ.get("ROBOTWIN_LIFT_POT_MODEL_ID") != "0":
        raise ValueError("Set ROBOTWIN_LIFT_POT_MODEL_ID=0 for gray-pot comparisons")
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    with open("task_config/demo_clean.yml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    with open(Path(CONFIGS_PATH) / "_embodiment_config.yml", encoding="utf-8") as file:
        embodiments = yaml.safe_load(file)
    if config["embodiment"] != ["aloha-agilex"]:
        raise ValueError("Expected the aloha-agilex embodiment")
    robot_dir = embodiments["aloha-agilex"]["file_path"]
    with open(Path(robot_dir) / "config.yml", encoding="utf-8") as file:
        robot_config = yaml.safe_load(file)
    config.update(
        task_name="lift_pot", task_config="demo_clean", render_freq=0, eval_mode=True,
        save_data=False, need_plan=True, dual_arm_embodied=True,
        left_robot_file=robot_dir, right_robot_file=robot_dir,
        left_embodiment_config=robot_config, right_embodiment_config=robot_config,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(prefix="robotwin-exec-demo-") as temp:
        seeds = [int(value) for value in archive.read("aloha-agilex_clean_50/seed.txt").split()]
        client = None
        server_metadata = None
        if args.mode == "model":
            from policy import host_wrapper

            demo_path = Path(temp) / "episode3.hdf5"
            demo_path.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
            client = host_wrapper.get_model({
                "task_name": "lift_pot", "host": args.host, "port": args.port, "demo_hdf5": str(demo_path),
            })
            server_metadata = client._client.get_server_metadata()
            expected_metadata = {
                "policy": "HOST", "dataset_name": "robotwin_aloha_joint", "execute_steps": 8,
                "diffusion_steps": 1, "task_window_mode": "centered_uniform",
                "progress_diffusion_steps": 10,
            }
            if args.expected_checkpoint is not None:
                expected_metadata["checkpoint_dir"] = str(args.expected_checkpoint)
            if args.policy_seed is not None:
                expected_metadata["deterministic"] = True
            for key, value in expected_metadata.items():
                if server_metadata.get(key) != value:
                    raise ValueError(f"Server metadata mismatch for {key}: {server_metadata.get(key)!r}")
        results = []
        for episode_id in args.episodes:
            prepared = args.prepared_dir / "train" / "lift_pot" / f"episode{episode_id}"
            if not prepared.is_dir() or episode_id >= len(seeds):
                raise ValueError(f"Episode {episode_id} is not available in the training split/archive")
            targets, indices = expert_targets(archive, prepared, episode_id)
            instructions = json.loads(archive.read(
                f"aloha-agilex_clean_50/instructions/episode{episode_id}.json"
            ))
            instruction = instructions["seen"][0].strip()
            if instruction != (prepared / "instruction.txt").read_text().strip():
                raise ValueError(f"Training instruction mismatch in {prepared}")
            task = lift_pot()
            task.setup_demo(now_ep_num=episode_id, seed=seeds[episode_id], is_test=True, **config)
            try:
                if args.max_actions is not None:
                    task.step_lim = min(task.step_lim, args.max_actions)
                task.set_instruction(instruction)
                initial = observe_task(task)
                events = []
                instrument_topp(task, events)
                steps = []
                original_action = task.take_action

                def logged_action(action, action_type="qpos"):
                    before = observe_task(task)
                    original_action(action, action_type=action_type)
                    after = observe_task(task)
                    steps.append({
                        "index": len(steps), "target": np.asarray(action).tolist(),
                        "before": before, "after": after, "success": bool(task.eval_success),
                    })

                task.take_action = logged_action
                chunks = []
                if args.mode == "expert":
                    for target in targets:
                        if task.eval_success or task.take_action_cnt >= task.step_lim:
                            break
                        task.take_action(target, action_type="qpos")
                else:
                    host_wrapper.reset_model(client)
                    original_infer = client.infer

                    def logged_infer(observation):
                        seed = (None if args.policy_seed is None else
                                policy_inference_seed(args.policy_seed, episode_id, len(chunks)))
                        request = observation if seed is None else {**observation, "seed": seed}
                        response = original_infer(request)
                        chunk = {
                            "start_action": task.take_action_cnt,
                            "state": np.asarray(observation["observation.state"]).tolist(),
                            "instruction": observation["task"],
                            "predicted_actions": np.asarray(response["action"]).tolist(),
                        }
                        if seed is not None:
                            chunk["policy_seed"] = seed
                        chunks.append(chunk)
                        return response

                    client.infer = logged_infer
                    while not task.eval_success and task.take_action_cnt < task.step_lim:
                        observation = task.get_obs()
                        host_wrapper.eval(task, client, observation)
                    client.infer = original_infer
                result = {
                    "episode": episode_id, "seed": seeds[episode_id], "model_id": task.model_id,
                    "mode": args.mode, "instruction": instruction, "expert_frames": len(targets),
                    "source_indices": indices.tolist(), "step_limit": task.step_lim,
                    "initial": initial, "initial_expert_qpos": targets[0].tolist(),
                    "success": bool(task.eval_success), "actions_executed": task.take_action_cnt,
                    "final": observe_task(task), "topp_events": events, "steps": steps, "chunks": chunks,
                }
                if args.policy_seed is not None:
                    result["policy_repeat_seed"] = args.policy_seed
                if args.approach_metrics:
                    from evaluate_robotwin_xpu_recovery import WINDOW_STEPS, window_geometry

                    states = [initial] + [row["after"] for row in steps]
                    phase_steps = tuple(step for step in WINDOW_STEPS if step < len(states))
                    geometry = window_geometry(task, states, targets, steps=phase_steps)
                    result["approach_metrics"] = {
                        str(step): {
                            "path_error_cm": geometry[str(step)]["path_error_cm"],
                            "grasp_distance_cm": [
                                100 * states[step][f"{side}_tcp_to_grasp"] for side in ("left", "right")
                            ],
                        } for step in phase_steps
                    }
                write_path = args.output_dir / f"episode{episode_id}.json"
                write_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                results.append({key: value for key, value in result.items() if key not in ("steps", "chunks")})
                print(f"\nepisode={episode_id} seed={seeds[episode_id]} success={task.eval_success} "
                      f"actions={task.take_action_cnt} TOPP_events={len(events)}", flush=True)
            finally:
                task.close_env(clear_cache=True)
        summary = {
            "mode": args.mode, "archive": str(args.archive), "prepared_dir": str(args.prepared_dir),
            "camera_shader": "default", "camera_near": 0.02, "pot_model_id": 0,
            "qpos_semantics": "Arm drive targets and commanded gripper values, as used in policy observations",
            "server_metadata": server_metadata, "episodes": results,
        }
        if args.policy_seed is not None:
            summary["policy_seed_scheme"] = "sha256 robotwin-policy-v1 repeat:episode:chunk"
            summary["policy_repeat_seed"] = args.policy_seed
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
