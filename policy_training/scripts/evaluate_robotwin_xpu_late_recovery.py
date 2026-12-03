"""Pilot late-rollout recovery labels with a physical pre-closure distance gate."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import yaml

from evaluate_robotwin_xpu_dual_recovery import (
    contacts, dual_plan, expert_speed, probe_native_suffix, sampled_speed_ratio, suffix_allowed_contacts,
)
from evaluate_robotwin_xpu_execution import expert_targets, observe_task
from evaluate_robotwin_xpu_expert_tcp import tcp_positions
from evaluate_robotwin_xpu_recovery import read_json, save_json


class ClosureTooFar(RuntimeError):
    pass


def check_closure(current, target, distances):
    if target < current - 1e-6 and max(distances) >= 0.01:
        raise ClosureTooFar(f"Closing while TCP-to-grasp distances are {distances} m")


def physical_gripper_values(robot):
    values = []
    for side in ("left", "right"):
        entity = getattr(robot, f"{side}_entity")
        base_joint, multiplier, bias = getattr(robot, f"{side}_gripper")[0]
        if multiplier != 1 or bias != 0:
            raise ValueError(f"Unexpected {side} base gripper mapping")
        scale = getattr(robot, f"{side}_gripper_scale")
        if scale[1] == scale[0]:
            raise ValueError(f"Invalid {side} gripper scale")
        position = entity.get_qpos()[entity.get_active_joints().index(base_joint)]
        value = float((position - scale[0]) / (scale[1] - scale[0]))
        if not np.isfinite(value):
            raise ValueError(f"Non-finite {side} physical gripper value")
        values.append(value)
    return values


def collect(args):
    import mplib

    log = read_json(args.rollout)
    if not 64 <= args.step <= 80 or len(log["steps"]) < args.step:
        raise ValueError("Expected an available rollout step in 64–80")
    episode = log["episode"]
    expected = log["steps"][args.step - 1]["after"]
    if min(expected["qpos"][6], expected["qpos"][13]) <= 0.45:
        raise ValueError("Both original rollout grippers must already be open")
    if max(expected["left_tcp_to_grasp"], expected["right_tcp_to_grasp"]) < 0.06:
        raise ValueError("Expected a starting hand at least 6 cm from its grasp point")
    if np.linalg.norm(np.asarray(expected["pot_pose"][:3]) - log["initial"]["pot_pose"][:3]) > 0.005:
        raise ValueError("The starting pot has moved more than 0.5 cm")

    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(task_name="lift_pot", task_config="demo_clean", render_freq=0, eval_mode=True,
                  save_data=False, need_plan=True, dual_arm_embodied=True, left_robot_file=robot_dir,
                  right_robot_file=robot_dir, left_embodiment_config=robot_config,
                  right_embodiment_config=robot_config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    row = {"rollout": str(args.rollout), "episode": episode, "step": args.step,
           "seed": log["seed"], "instruction": log["instruction"], "passed": False}
    with zipfile.ZipFile(args.archive) as archive:
        expert, indices = expert_targets(archive, args.prepared_dir / "train/lift_pot" / f"episode{episode}", episode)
    np.testing.assert_array_equal(indices, log["source_indices"])
    mplib.set_global_seed(100 * episode + args.step)
    task = lift_pot()
    task.setup_demo(now_ep_num=episode, seed=log["seed"], is_test=True, **config)
    try:
        if task.model_id != 0:
            raise ValueError("Unexpected pot model")
        task.set_instruction(log["instruction"])
        for record in log["steps"][:args.step]:
            task.take_action(record["target"], action_type="qpos")
        initial = observe_task(task)
        for key in ("qpos", "physical_arm_qpos", "pot_pose"):
            np.testing.assert_allclose(initial[key], expected[key], atol=1e-4, rtol=0)
        row["initial_physical_gripper"] = physical_gripper_values(task.robot)
        if min(row["initial_physical_gripper"]) <= 0.45:
            row["status"] = "initial_physical_gripper_not_open"
            save_json(args.output_dir / "summary.json", row)
            return
        grasp = np.asarray([task.pot.get_contact_point(i)[:3] for i in (0, 1)])
        expert_tcp = tcp_positions(task.robot, expert)
        distances = np.linalg.norm(expert_tcp - grasp, axis=2)
        closing = np.flatnonzero(np.min(expert[:, [6, 13]], axis=1) < 0.1)
        if not len(closing):
            raise ValueError("Expert trajectory has no gripper closure")
        eligible = np.arange(40, int(closing[0]))
        if not len(eligible):
            raise ValueError("No expert approach frames before closure")
        candidates = sorted((int(frame) for frame in eligible if max(distances[frame]) < 0.01),
                            key=lambda frame: float(max(distances[frame])))
        if not candidates:
            row["status"] = "no_expert_goal_within_1cm"
            save_json(args.output_dir / "summary.json", row)
            return
        baseline = contacts(task)
        row["goal_candidates_total"] = len(candidates)
        if args.max_goals is not None:
            candidates = candidates[:args.max_goals]
        attempts = []
        for frame in candidates:
            print(f"Planning expert goal frame {frame}", flush=True)
            plan = dual_plan(task, expert[frame], expert_speed(expert, frame))
            attempts.append({"frame": frame, "target_distances_m": distances[frame].tolist(),
                             **{key: value for key, value in plan.items() if key not in ("position", "time")}})
            print(f"Expert goal frame {frame}: {plan['status']}", flush=True)
            if plan["status"] in ("planned", "start_collision", "start_outside_joint_limits"):
                break
        row["goal_attempts"] = attempts
        row["goal_search_complete"] = len(attempts) == row["goal_candidates_total"]
        row.update(target_frame=frame, expert_target_distances_m=distances[frame].tolist())
        row.update({key: value for key, value in plan.items() if key not in ("position", "time")})
        if plan["status"] != "planned":
            save_json(args.output_dir / "summary.json", row)
            return
        names = plan["names"]
        left = [names.index(joint.get_name()) for joint in task.robot.left_arm_joints]
        right = [names.index(joint.get_name()) for joint in task.robot.right_arm_joints]
        dt = task.scene.get_timestep()
        steps = int(np.ceil(plan["frames"] / (24 * dt)))
        times = np.minimum(np.arange(steps + 1) * dt * plan["path_duration_s"] / (steps * dt),
                           plan["path_duration_s"])
        position = np.column_stack([np.interp(times, plan["time"], plan["position"][:, i]) for i in range(12)])
        speed = np.gradient(position, dt, axis=0)
        samples, ticks, expert_frames, physical = [], [], [], []
        physics_steps = sampled_at = 0
        suffix_frame = frame

        def capture(stage):
            obs = task.get_obs()
            samples.append((np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy(),
                            *(obs["observation"][name]["rgb"][..., ::-1].copy()
                              for name in ("head_camera", "left_camera", "right_camera")), stage))
            physical.append(task.robot.get_left_arm_real_jointState() + task.robot.get_right_arm_real_jointState())
            ticks.append(physics_steps)
            expert_frames.append(suffix_frame)

        def sample_step(stage):
            nonlocal physics_steps, sampled_at
            physics_steps += 1
            due = int(physics_steps * dt * 24 + 1e-8)
            if due > sampled_at:
                if stage != "expert_suffix" or due <= plan["frames"] + 48:
                    capture(stage)
                sampled_at = due

        capture("recovery_start")
        minimum_gripper = np.asarray(row["initial_physical_gripper"])
        for index in range(1, steps + 1):
            task.robot.set_arm_joints(position[index, left], speed[index, left], "left")
            task.robot.set_arm_joints(position[index, right], speed[index, right], "right")
            task.scene.step()
            grippers = physical_gripper_values(task.robot)
            minimum_gripper = np.minimum(minimum_gripper, grippers)
            row["minimum_physical_gripper"] = minimum_gripper.tolist()
            if min(grippers) <= 0.45:
                row.update(status="physical_gripper_closed_during_correction", physical_gripper=grippers)
                break
            new = [pair for key, pair in contacts(task).items() if key not in baseline]
            if new:
                row.update(status="new_physics_contact", contact_index=index, pairs=new)
                break
            sample_step("recovery")
        else:
            after = observe_task(task)
            row["final_distances_m"] = [after["left_tcp_to_grasp"], after["right_tcp_to_grasp"]]
            row["pot_translation_m"] = float(np.linalg.norm(
                np.asarray(after["pot_pose"][:3]) - np.asarray(initial["pot_pose"][:3])))
            correction = np.stack([sample[0] for sample in samples])
            desired = [joint.get_name() for joint in task.robot.left_arm_joints + task.robot.right_arm_joints]
            limits = np.asarray(plan["expert_speed_limits_rad_s"])
            row["max_sampled_speed_ratio"] = sampled_speed_ratio(correction, names, desired, limits)
            row["max_sampled_physical_speed_ratio"] = sampled_speed_ratio(np.asarray(physical), names, desired, limits)
            changes = np.diff(correction, axis=0)
            row["simultaneous_movement_intervals"] = int(np.sum(
                (np.linalg.norm(changes[:, :6], axis=1) > 1e-4)
                & (np.linalg.norm(changes[:, 7:13], axis=1) > 1e-4)))
            if not np.allclose(correction[:, [6, 13]], correction[0, [6, 13]], atol=1e-6, rtol=0):
                raise ValueError("Grippers changed during correction")
            if row["max_sampled_speed_ratio"] > 1.01 or row["max_sampled_physical_speed_ratio"] > 1.01:
                row["status"] = "sampled_speed_limit_exceeded"
            elif row["simultaneous_movement_intervals"] == 0:
                row["status"] = "no_simultaneous_arm_movement"
            elif max(row["final_distances_m"]) >= 0.01 or row["pot_translation_m"] > 0.005:
                row["status"] = "endpoint_gate_failed"
            else:
                original_set_gripper = task.robot.set_gripper

                def guarded_set_gripper(value, side, gripper_eps=0.1):
                    state = observe_task(task)
                    current = state["qpos"][6 if side == "left" else 13]
                    check_closure(current, value, [state["left_tcp_to_grasp"], state["right_tcp_to_grasp"]])
                    return original_set_gripper(value, side, gripper_eps=gripper_eps)

                def native_step(next_frame, reached):
                    nonlocal suffix_frame
                    if reached:
                        suffix_frame = next_frame
                    sample_step("expert_suffix")

                try:
                    with patch.object(task.robot, "set_gripper", side_effect=guarded_set_gripper):
                        row.update(probe_native_suffix(task, expert, frame, plan["frames"], baseline,
                                                       suffix_allowed_contacts(task), native_step))
                except ClosureTooFar as exc:
                    row.update(status="closure_too_far", error=str(exc))
                else:
                    suffix_frames = sum(sample[-1] == "expert_suffix" for sample in samples)
                    row["suffix_frames"] = suffix_frames
                    if not row["suffix_success"] or row["unexpected_contact_pairs"] or not 24 <= suffix_frames <= 48:
                        row["status"] = "suffix_gate_failed"
                    else:
                        row.update(status="accepted", passed=True)
                        np.savez_compressed(args.output_dir / "candidate.npz", **{
                            key: np.stack(values) for key, values in zip(
                                ("qpos", "head_camera", "left_camera", "right_camera", "stage"), zip(*samples))
                        }, physics_step=np.asarray(ticks), physics_dt=dt, expert_frame=np.asarray(expert_frames),
                            physical_qpos=np.asarray(physical))
        save_json(args.output_dir / "summary.json", row)
    finally:
        task.close_env(clear_cache=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--max-goals", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--archive", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip"))
    parser.add_argument("--prepared-dir", type=Path,
                        default=Path("/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117"))
    args = parser.parse_args()
    if args.max_goals is not None and args.max_goals < 1:
        parser.error("--max-goals must be positive")
    args.rollout = args.rollout.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    collect(args)


if __name__ == "__main__":
    main()
