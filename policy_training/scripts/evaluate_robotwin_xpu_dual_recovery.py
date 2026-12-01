"""Replan saved lift_pot recovery states in a joint 12-DoF MPlib space."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import yaml

from evaluate_robotwin_xpu_execution import expert_targets, observe_task
from evaluate_robotwin_xpu_expert_tcp import tcp_positions
from evaluate_robotwin_xpu_mplib_recovery import SampledScene, contacts, create_scene_planner
from evaluate_robotwin_xpu_recovery import read_json, save_json


def expert_speed(expert, frame):
    window = expert[max(0, frame - 16):min(len(expert), frame + 17)]
    if len(window) < 3:
        raise ValueError("Expert speed window too short")
    return np.maximum(np.percentile(np.abs(np.diff(window, axis=0)) * 24, 90, axis=0), 0.03)


def retime_path(position, times, limits, dt):
    measured_speed = np.max(np.abs(np.diff(position, axis=0) / np.diff(times)[:, None]), axis=0)
    if not np.isfinite(measured_speed).all() or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("Invalid planned trajectory speed or limits")
    # Account for the longest physics-step interval between nominal 24 fps samples.
    sample_window = np.ceil(1 / (24 * dt)) * dt * 24
    stretch = max(1.0, float(np.max(measured_speed / limits)) * sample_window)
    duration = float(times[-1]) * stretch
    return duration, stretch, max(10, int(np.ceil(duration * 24 - 1e-8)))


def sampled_speed_ratio(qpos, names, desired, limits):
    columns = dict(zip(desired, np.r_[0:6, 7:13]))
    changes = np.diff(qpos, axis=0)
    return float(np.max(np.abs(changes[:, [columns[name] for name in names]]) * 24 / limits))


def suffix_allowed_contacts(task):
    pot_ids = [str(link.entity.per_scene_id) for link in task.pot.actor.get_links()]
    allowed = set()
    for side in ("left", "right"):
        fingers = [str(joint.child_link.entity.per_scene_id)
                   for joint, _, _ in getattr(task.robot, f"{side}_gripper")]
        if not fingers or not pot_ids:
            raise ValueError("Missing pot or gripper collision bodies")
        allowed.update(tuple(sorted((finger, pot))) for finger in fingers for pot in pot_ids)
        allowed.update(tuple(sorted((a, b))) for i, a in enumerate(fingers) for b in fingers[i + 1:])
    return allowed


def probe_native_suffix(task, expert, frame, correction_frames, baseline, allowed, on_step):
    """Explore expert-rate replay without declaring the resulting trajectory trainable."""
    dt = task.scene.get_timestep()
    robot = task.robot
    new_contacts = {}
    tracking_errors = []
    completed = 0
    success = False
    unexpected_contacts = {}
    for next_frame in range(frame + 1, len(expert)):
        index = next_frame - frame
        start_tick = int(np.ceil((correction_frames + index - 1) / (24 * dt) - 1e-8))
        end_tick = int(np.ceil((correction_frames + index) / (24 * dt) - 1e-8))
        steps = end_tick - start_tick
        if steps < 1:
            raise ValueError("Physics timestep cannot support 24 fps suffix")
        start = np.asarray(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=float)
        target = expert[next_frame]
        velocity = (target - start) / (steps * dt)
        for i in range(1, steps + 1):
            position = start + (target - start) * (i / steps)
            robot.set_arm_joints(position[:6], velocity[:6], "left")
            robot.set_arm_joints(position[7:13], velocity[7:13], "right")
            robot.set_gripper(position[6], "left", gripper_eps=0)
            robot.set_gripper(position[13], "right", gripper_eps=0)
            task.scene.step()
            for key, pair in contacts(task).items():
                if key not in baseline:
                    new_contacts[key] = pair
                    if key not in allowed:
                        unexpected_contacts[key] = pair
            on_step(next_frame, i == steps)
            if unexpected_contacts:
                break
            if task.check_success():
                success = True
                break
        if i == steps:
            actual = np.asarray(robot.get_left_arm_real_jointState() + robot.get_right_arm_real_jointState())
            tracking_errors.append(float(np.max(np.abs(actual[np.r_[0:6, 7:13]] - target[np.r_[0:6, 7:13]]))))
            completed += 1
        if success or unexpected_contacts:
            break
    return {
        "suffix_success": success, "native_source_frames_completed": completed,
        "max_physical_joint_tracking_error_rad": max(tracking_errors) if tracking_errors else None,
        "new_contact_pairs": sorted(set(new_contacts.values())),
        "unexpected_contact_pairs": sorted(set(unexpected_contacts.values())),
    }


def dual_plan(task, target, limits):
    from mplib.planner import OMPLPlanner

    planner, fixed_pairs = create_scene_planner(task, "left")
    planner.robot.set_move_group([task.robot.left_move_group, task.robot.right_move_group])
    move = list(planner.robot.get_move_group_joint_indices())
    planner.move_group_joint_indices = move
    planner.planner = OMPLPlanner(planner.planning_world)
    names = list(planner.user_joint_names)
    desired = [joint.get_name() for joint in task.robot.left_arm_joints + task.robot.right_arm_joints]
    if len(move) != 12 or {names[i] for i in move} != set(desired):
        raise ValueError("MPlib did not create a combined 12-joint move group")
    order = [names[i] for i in move]
    limits_by_name = dict(zip(desired, np.r_[limits[:6], limits[7:13]]))
    planner.joint_vel_limits = np.asarray([min(1.0, limits_by_name[name]) for name in order])
    planner.joint_acc_limits = np.ones(12)
    start = task.robot.left_entity.get_qpos().astype(float)
    goal = start.copy()
    goal[[names.index(name) for name in desired]] = np.r_[target[:6], target[7:13]]
    for label, state in (("start", start), ("goal", goal)):
        if np.any(state[move] < planner.joint_limits[move, 0]) or np.any(state[move] > planner.joint_limits[move, 1]):
            return {"status": f"{label}_outside_joint_limits"}
        pairs = planner.check_for_collision(planner.planning_world.check_collision, state)
        if pairs:
            return {"status": f"{label}_collision",
                    "pairs": [[p.link_name1, p.link_name2] for p in pairs]}
    plan = planner.plan_qpos([goal], start, time_step=task.scene.get_timestep(), planning_time=2,
                             fix_joint_limits=False)
    if plan["status"] != "Success":
        return {"status": "planning_failure", "planner_status": plan["status"]}
    position, times = np.asarray(plan["position"]), np.asarray(plan["time"])
    velocity = np.asarray(plan["velocity"])
    if (position.shape != velocity.shape or position.shape != (len(times), 12)
            or len(times) < 2 or not np.isfinite(position).all() or not np.isfinite(velocity).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid 12-DoF MPlib trajectory")
    np.testing.assert_allclose(position[-1], goal[move], rtol=0, atol=1e-3)
    for i, values in enumerate(position):
        state = start.copy()
        state[move] = values
        pairs = planner.check_for_collision(planner.planning_world.check_collision, state)
        if pairs:
            return {"status": "sampled_path_collision", "index": i,
                    "pairs": [[p.link_name1, p.link_name2] for p in pairs]}
    duration, stretch, frames = retime_path(position, times, planner.joint_vel_limits, task.scene.get_timestep())
    result = {
        "status": "planned", "names": order, "expert_speed_limits_rad_s": planner.joint_vel_limits.tolist(),
        "duration_s": duration, "path_duration_s": float(times[-1]), "speed_stretch": stretch,
        "frames": frames, "allowed_fixed_pairs": fixed_pairs,
        "position": position, "time": times,
    }
    if frames > 30:
        result["status"] = "duration_over_30_frames"
    return result


def collect(args):
    import mplib
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    run, output = args.run_dir, args.output_dir
    prefix = read_json(run / "prefix/summary.json")
    cases = [row for row in read_json(run / "candidates/summary.json")["cases"] if row.get("suffix_success")]
    if args.cases:
        wanted = set(args.cases)
        cases = [row for row in cases if f"{row['episode']}:{row['step']}" in wanted]
        if len(cases) != len(wanted):
            raise ValueError("Each requested episode:step must be a distinct accepted case")
    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(task_name="lift_pot", task_config="demo_clean", render_freq=0, eval_mode=True,
                  save_data=False, need_plan=True, dual_arm_embodied=True,
                  left_robot_file=robot_dir, right_robot_file=robot_dir,
                  left_embodiment_config=robot_config, right_embodiment_config=robot_config)
    output.mkdir()
    results = []
    with zipfile.ZipFile(prefix["archive"]) as archive:
        for case in cases:
            episode, step, frame = case["episode"], case["step"], case["target_frame"]
            log = read_json(run / "prefix" / f"episode{episode}.json")
            expert, indices = expert_targets(archive, Path(prefix["prepared_dir"]) / "train/lift_pot" / f"episode{episode}", episode)
            np.testing.assert_array_equal(indices, log["source_indices"])
            mplib.set_global_seed(100 * episode + step)
            task = lift_pot()
            task.setup_demo(now_ep_num=episode, seed=log["seed"], is_test=True, **config)
            try:
                task.set_instruction(log["instruction"])
                for record in log["steps"][:step]:
                    task.take_action(record["target"], action_type="qpos")
                initial = observe_task(task)
                for key in ("qpos", "physical_arm_qpos", "pot_pose"):
                    np.testing.assert_allclose(initial[key], log["steps"][step - 1]["after"][key], atol=1e-4, rtol=0)
                with np.load(run / "candidates" / f"episode{episode}_step{step}.npz") as original:
                    np.testing.assert_allclose(initial["qpos"], original["qpos"][0], atol=1e-5, rtol=0)
                baseline = contacts(task)
                target = expert[frame]
                target_tcp = tcp_positions(task.robot, target[None])[0]
                plan = dual_plan(task, target, expert_speed(expert, frame))
                row = {"episode": episode, "step": step, "seed": log["seed"], "target_frame": frame,
                       "instruction": log["instruction"], "status": plan["status"], "passed": False}
                row.update({k: v for k, v in plan.items() if k not in ("position", "time", "status")})
                if plan["status"] == "planned":
                    names = plan["names"]
                    left = [names.index(j.get_name()) for j in task.robot.left_arm_joints]
                    right = [names.index(j.get_name()) for j in task.robot.right_arm_joints]
                    dt = task.scene.get_timestep()
                    steps = int(np.ceil(plan["frames"] / (24 * dt)))
                    scale = plan["path_duration_s"] / (steps * dt)
                    times = np.minimum(np.arange(steps + 1) * dt * scale, plan["path_duration_s"])
                    position = np.column_stack([np.interp(times, plan["time"], plan["position"][:, i])
                                                for i in range(12)])
                    speeds = np.gradient(position, dt, axis=0)
                    samples, ticks, expert_frames, physical_qpos = [], [], [], []
                    physics_steps, sampled_at = 0, 0
                    suffix_frame = frame

                    def capture(stage):
                        obs = task.get_obs()
                        samples.append((np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy(),
                                        *(obs["observation"][name]["rgb"][..., ::-1].copy()
                                          for name in ("head_camera", "left_camera", "right_camera")), stage))
                        ticks.append(physics_steps)
                        expert_frames.append(suffix_frame)
                        physical_qpos.append(task.robot.get_left_arm_real_jointState()
                                             + task.robot.get_right_arm_real_jointState())

                    def sample_step(stage):
                        nonlocal physics_steps, sampled_at
                        physics_steps += 1
                        due = int(physics_steps * dt * 24 + 1e-8)
                        if due > sampled_at:
                            if stage != "expert_suffix" or due <= plan["frames"] + 48:
                                capture(stage)
                            sampled_at = due

                    capture("recovery_start")
                    for index in range(1, steps + 1):
                        task.robot.set_arm_joints(position[index, left], speeds[index, left], "left")
                        task.robot.set_arm_joints(position[index, right], speeds[index, right], "right")
                        task.scene.step()
                        new = {key: value for key, value in contacts(task).items() if key not in baseline}
                        if new:
                            row.update(status="new_physics_contact", contact_index=index, pairs=list(new.values()))
                            break
                        sample_step("recovery")
                    else:
                        after = observe_task(task)
                        final_tcp = np.array([task.robot.get_left_tcp_pose()[:3], task.robot.get_right_tcp_pose()[:3]])
                        row["final_tcp_error_cm"] = (100 * np.linalg.norm(final_tcp - target_tcp, axis=1)).tolist()
                        row["pot_translation_cm"] = float(100 * np.linalg.norm(
                            np.asarray(after["pot_pose"][:3]) - np.asarray(initial["pot_pose"][:3])))
                        correction = np.stack([sample[0] for sample in samples])
                        changes = np.diff(correction, axis=0)
                        arm_joints = task.robot.left_arm_joints + task.robot.right_arm_joints
                        desired = [joint.get_name() for joint in arm_joints]
                        speed_limits = np.asarray(plan["expert_speed_limits_rad_s"])
                        peak_ratio = sampled_speed_ratio(correction, names, desired, speed_limits)
                        row["max_sampled_speed_ratio"] = peak_ratio
                        physical_ratio = sampled_speed_ratio(np.asarray(physical_qpos), names, desired, speed_limits)
                        row["max_sampled_physical_speed_ratio"] = physical_ratio
                        row["simultaneous_movement_intervals"] = int(np.sum(
                            (np.linalg.norm(changes[:, :6], axis=1) > 1e-4)
                            & (np.linalg.norm(changes[:, 7:13], axis=1) > 1e-4)
                        ))
                        if peak_ratio > 1.01:
                            row["status"] = "sampled_speed_limit_exceeded"
                        elif physical_ratio > 1.01:
                            row["status"] = "sampled_physical_speed_limit_exceeded"
                        elif row["simultaneous_movement_intervals"] == 0:
                            row["status"] = "no_simultaneous_arm_movement"
                        elif max(row["final_tcp_error_cm"]) > 1 or row["pot_translation_cm"] > 0.5:
                            row["status"] = "endpoint_gate_failed"
                        elif args.native_suffix_probe:
                            def native_step(next_frame, reached):
                                nonlocal suffix_frame
                                if reached:
                                    suffix_frame = next_frame
                                sample_step("expert_suffix")

                            row.update(probe_native_suffix(
                                task, expert, frame, plan["frames"], baseline, suffix_allowed_contacts(task),
                                native_step))
                            row["status"] = "native_suffix_probe"
                            row["suffix_frames"] = sum(sample[-1] == "expert_suffix" for sample in samples)
                            candidate = output / f"probe_episode{episode}_step{step}.npz"
                            fields = ("qpos", "head_camera", "left_camera", "right_camera", "stage")
                            np.savez_compressed(candidate, **{
                                key: np.stack(values) for key, values in zip(fields, zip(*samples))
                            }, physics_step=np.asarray(ticks), physics_dt=dt,
                                expert_frame=np.asarray(expert_frames), physical_qpos=np.asarray(physical_qpos))
                            row["probe"] = str(candidate)
                        else:
                            with patch.object(task, "scene", SampledScene(task.scene, lambda: sample_step("expert_suffix"))):
                                for next_frame, action in enumerate(expert[frame + 1:], start=frame + 1):
                                    if task.eval_success:
                                        break
                                    task.take_action(action, action_type="qpos")
                                    suffix_frame = next_frame
                            row["suffix_success"] = bool(task.eval_success and task.check_success())
                            suffix_frames = sum(sample[-1] == "expert_suffix" for sample in samples)
                            row["suffix_frames"] = suffix_frames
                            if not row["suffix_success"]:
                                row["status"] = "suffix_failed"
                            elif not 24 <= suffix_frames <= 48:
                                row["status"] = "suffix_length_outside_24_48"
                            else:
                                row.update(status="accepted", passed=True)
                                candidate = output / f"episode{episode}_step{step}.npz"
                                fields = ("qpos", "head_camera", "left_camera", "right_camera", "stage")
                                np.savez_compressed(candidate, **{
                                    key: np.stack(values) for key, values in zip(fields, zip(*samples))
                                }, physics_step=np.asarray(ticks), physics_dt=dt,
                                    expert_frame=np.asarray(expert_frames), physical_qpos=np.asarray(physical_qpos))
                                row["candidate"] = str(candidate)
                results.append(row)
                save_json(output / f"episode{episode}_step{step}.json", row)
                print(f"\nepisode={episode} step={step} status={row['status']} "
                      f"frames={row.get('frames')} tcp={row.get('final_tcp_error_cm')}", flush=True)
            finally:
                task.close_env(clear_cache=True)
    save_json(output / "summary.json", {
        "cases": results, "passed": sum(row["passed"] for row in results),
        "speed_policy": "local expert per-joint p90 over +/-16 frames, floor .03 rad/s, cap 1 rad/s",
        "acceleration_limit_rad_s2": 1.0, "source_run": str(run),
        "expert_frame_policy": "last completed expert target; constant during each transition",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    parser.add_argument("--cases", nargs="+", help="Accepted episode:step pairs to process")
    parser.add_argument("--native-suffix-probe", action="store_true",
                        help="Explore 24 fps expert replay; never mark probe outputs as accepted")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    collect(args)


if __name__ == "__main__":
    main()
