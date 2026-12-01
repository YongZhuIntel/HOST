"""Run a small scene-aware MPlib recovery feasibility test in RoboTwin."""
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
from evaluate_robotwin_xpu_recovery import read_json, save_json, window_geometry


class SampledScene:
    def __init__(self, scene, on_step):
        self.scene = scene
        self.on_step = on_step

    def step(self):
        self.scene.step()
        self.on_step()

    def __getattr__(self, name):
        return getattr(self.scene, name)


def contacts(task):
    links = [link.entity for arm in (task.robot.left_entity, task.robot.right_entity)
             for link in arm.get_links()]
    return {
        tuple(sorted((str(a.per_scene_id), str(b.per_scene_id))))
        : tuple(sorted((a.name, b.name)))
        for contact in task.scene.get_contacts()
        if contact.points
        for a, b in [(contact.bodies[0].entity, contact.bodies[1].entity)]
        if a in links or b in links
    }


def create_scene_planner(task, side):
    from mplib import Planner, Pose
    from mplib.collision_detection.fcl import CollisionObject, Convex, FCLObject
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    from sapien.physx import PhysxArticulationLinkComponent, PhysxCollisionShapeConvexMesh

    class ScaledMeshWorld(SapienPlanningWorld):
        @staticmethod
        def convert_physx_component(comp):
            shapes = comp.collision_shapes
            if not any(isinstance(shape, PhysxCollisionShapeConvexMesh)
                       and not np.allclose(shape.scale, 1) for shape in shapes):
                return SapienPlanningWorld.convert_physx_component(comp)
            if not all(isinstance(shape, PhysxCollisionShapeConvexMesh) for shape in shapes):
                raise TypeError(f"Mixed collision geometry with scaled convex mesh: {comp.name}")
            # SAPIEN exposes unscaled vertices; retain each shape's local pose.
            return FCLObject(
                comp.name if isinstance(comp, PhysxArticulationLinkComponent)
                else convert_object_name(comp.entity), comp.entity.pose,
                [CollisionObject(Convex(vertices=shape.vertices * shape.scale, faces=shape.triangles))
                 for shape in shapes],
                [Pose(shape.local_pose) for shape in shapes],
            )

    robot = task.robot
    entity = getattr(robot, f"{side}_entity")
    names = [joint.get_name() for joint in entity.get_active_joints()]
    planner = Planner(
        urdf=getattr(robot, f"{side}_urdf_path"),
        srdf=getattr(robot, f"{side}_srdf_path"),
        move_group=getattr(robot, f"{side}_move_group"),
        user_link_names=[link.get_name() for link in entity.get_links()],
        user_joint_names=names, use_convex=False,
    )
    planner.set_base_pose(Pose(entity.root_pose))
    world = planner.planning_world
    # Snapshot the stationary arm and scene bodies as obstacles, without exporting their joints.
    from sapien.physx import PhysxRigidBaseComponent

    obstacles = [link for other in task.scene.get_all_articulations() if other != entity
                 for link in other.get_links()]
    obstacles += [actor.find_component_by_type(PhysxRigidBaseComponent)
                  for actor in task.scene.get_all_actors()]
    for component in obstacles:
        if component is None:
            raise ValueError("Missing PhysX body for scene actor")
        obj = ScaledMeshWorld.convert_physx_component(component)
        if obj is not None:
            world.add_object(FCLObject(
                f"scene_{component.entity.per_scene_id}_{component.entity.name}",
                obj.pose, obj.shapes, obj.shape_poses,
            ))
    # These pre-existing overlaps are between stationary parts, not the two front arms.
    fixed_pairs = [("base_link", f"{wheel}_wheel_link") for wheel in ("left", "right")]
    fixed_pairs += [(f"{arm}_link{i}", f"{arm}_link{j}") for arm in ("lr", "rr")
                    for i, j in ((1, 2), (2, 3), (3, 4), (5, 6), (6, 7))]
    acm = world.get_allowed_collision_matrix()
    for a, b in fixed_pairs:
        acm.set_entry(a, b, True)
    if names != list(planner.user_joint_names):
        raise ValueError("SAPIEN and MPlib joint orders do not agree")
    return planner, fixed_pairs


def plan_and_execute(task, side, target, baseline_contacts, on_step=None):
    robot = task.robot
    entity = getattr(robot, f"{side}_entity")
    names = [joint.get_name() for joint in entity.get_active_joints()]
    planner, fixed_pairs = create_scene_planner(task, side)
    world = planner.planning_world
    arm_names = [joint.get_name() for joint in getattr(robot, f"{side}_arm_joints")]
    indices = [names.index(name) for name in arm_names]
    move = list(planner.move_group_joint_indices)
    if set(move) != set(indices):
        raise ValueError("SAPIEN and MPlib arm joint orders do not agree")
    if not all(name.startswith(("fl_" if side == "left" else "fr_")) for name in arm_names):
        raise ValueError(f"Unexpected active arm joint names: {arm_names}")
    start = entity.get_qpos().astype(float)
    goal = start.copy()
    goal[indices] = target
    result = {"side": side, "target_arm_qpos": target.tolist(), "allowed_fixed_pairs": fixed_pairs}
    for label, state in (("start", start), ("goal", goal)):
        pairs = planner.check_for_collision(world.check_collision, state)
        if pairs:
            return {**result, "status": f"{label}_collision",
                    "pairs": [[c.link_name1, c.link_name2] for c in pairs]}
        if np.any(state[move] < planner.joint_limits[move, 0]) or np.any(
            state[move] > planner.joint_limits[move, 1]
        ):
            return {**result, "status": f"{label}_outside_joint_limits"}
    plan = planner.plan_qpos(
        [goal], start, time_step=task.scene.get_timestep(), planning_time=1.0,
        fix_joint_limits=False,
    )
    if plan["status"] != "Success":
        return {**result, "status": "planning_failure", "planner_status": plan["status"]}
    positions, velocities = np.asarray(plan["position"]), np.asarray(plan["velocity"])
    if (positions.ndim != 2 or positions.shape[1] != len(move) or len(positions) < 2
            or velocities.shape != positions.shape or not np.isfinite(positions).all()
            or not np.isfinite(velocities).all()):
        raise ValueError(f"Invalid {side} trajectory returned by MPlib")
    np.testing.assert_allclose(positions[-1], goal[move], rtol=0, atol=1e-3)
    for index, position in enumerate(positions):
        state = start.copy()
        state[move] = position
        pairs = planner.check_for_collision(world.check_collision, state)
        if pairs:
            return {**result, "status": "sampled_path_collision", "index": index,
                    "pairs": [[c.link_name1, c.link_name2] for c in pairs]}

    order = [move.index(index) for index in indices]
    positions, velocities = positions[:, order], velocities[:, order]
    result.update(position=positions.tolist(), velocity=velocities.tolist(),
                  time_step=task.scene.get_timestep(), duration=float(plan["duration"]))
    # Hold the original gripper commands and the other arm's drive targets.
    settling = np.repeat(positions[-1:], 25, axis=0)
    for index, (position, velocity) in enumerate(zip(
        np.concatenate((positions, settling)),
        np.concatenate((velocities, np.zeros_like(settling))),
    )):
        robot.set_arm_joints(position, velocity, side)
        task.scene.step()
        new = {key: value for key, value in contacts(task).items() if key not in baseline_contacts}
        if new:
            return {**result, "status": "new_physics_contact", "index": index, "pairs": list(new.values())}
        if on_step is not None:
            on_step()
    return {**result, "status": "executed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefix-dir", type=Path, help="Batch of capped model rollouts; use steps 40 and 48")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    args = parser.parse_args()
    run, output = args.run_dir.resolve(strict=True), args.output_dir.resolve()
    prefix = args.prefix_dir.resolve(strict=True) if args.prefix_dir else None
    if prefix:
        manifest = read_json(prefix / "summary.json")
        if (manifest["mode"] != "model" or manifest["pot_model_id"] != 0
                or manifest["camera_shader"] != "default" or manifest["camera_near"] != 0.02
                or any(row["step_limit"] != 48 or (not row["success"] and row["actions_executed"] != 48)
                       for row in manifest["episodes"])):
            raise ValueError("Expected gray-pot model rollouts capped at 48 actions")
        episodes = [row["episode"] for row in manifest["episodes"]]
        steps = (40, 48)
    else:
        manifest = read_json(run / "expert_replay_train/manifest.json")
        episodes = manifest["episodes"]
        geometry = read_json(run / "window_ab_32_64/onset.json")
        steps = (40, 48, 56)
    os.chdir(args.robotwin_root)
    import mplib
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())[
        "aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(
        task_name="lift_pot", task_config="demo_clean", render_freq=0, eval_mode=True,
        save_data=False, need_plan=True, dual_arm_embodied=True,
        left_robot_file=robot_dir, right_robot_file=robot_dir,
        left_embodiment_config=robot_config, right_embodiment_config=robot_config,
    )
    output.mkdir()
    rows = []
    for episode in episodes:
        log = read_json((prefix or run / "execution_model_train") / f"episode{episode}.json")
        if prefix:
            prepared = Path(manifest["prepared_dir"]) / "train" / "lift_pot" / f"episode{episode}"
            with zipfile.ZipFile(manifest["archive"]) as archive:
                expert, indices = expert_targets(archive, prepared, episode)
            np.testing.assert_array_equal(log["source_indices"], indices)
        else:
            with np.load(run / "expert_replay_train" / f"episode{episode}.npz") as replay:
                expert = replay["original_qpos"]
                np.testing.assert_array_equal(log["source_indices"], replay["source_indices"])
        for step in steps:
            if len(log["steps"]) < step:
                rows.append({"episode": episode, "step": step, "passed": False,
                             "reason": "rollout_ended_before_start"})
                continue
            mplib.set_global_seed(100 * episode + step)
            task = lift_pot()
            task.setup_demo(now_ep_num=episode, seed=log["seed"], is_test=True, **config)
            try:
                task.set_instruction(log["instruction"])
                for key in ("qpos", "physical_arm_qpos", "pot_pose"):
                    np.testing.assert_allclose(observe_task(task)[key], log["initial"][key], atol=1e-5)
                for record in log["steps"][:step]:
                    task.take_action(record["target"], action_type="qpos")
                before = observe_task(task)
                for key in ("qpos", "physical_arm_qpos", "pot_pose"):
                    np.testing.assert_allclose(before[key], log["steps"][step - 1]["after"][key],
                                               atol=1e-4, rtol=0)
                if prefix:
                    # Same bounded left-TCP phase matching as the prior window experiment.
                    frame = window_geometry(
                        task, [log["initial"]] + [item["after"] for item in log["steps"]],
                        expert, steps=(step,),
                    )[str(step)]["expert_frame"]
                else:
                    frame = geometry[str(episode)]["geometry"][str(step)]["expert_frame"]
                target = expert[frame]
                target_tcp = tcp_positions(task.robot, target[None])[0]
                initial_tcp = np.array([task.robot.get_left_tcp_pose()[:3], task.robot.get_right_tcp_pose()[:3]])
                baseline_contacts = contacts(task)
                samples = []
                sample_ticks = []
                physics_steps = 0
                sampled_at = 0

                def capture(stage):
                    obs = task.get_obs()
                    names = ("head_camera", "left_camera", "right_camera")
                    samples.append((
                        np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy(),
                        *(obs["observation"][name]["rgb"][..., ::-1].copy() for name in names),
                        stage,
                    ))
                    sample_ticks.append(physics_steps)

                def sample_step(stage):
                    nonlocal physics_steps, sampled_at
                    physics_steps += 1
                    due = int(physics_steps * task.scene.get_timestep() * 24 + 1e-8)
                    if due > sampled_at:
                        capture(stage)
                        sampled_at = due

                if prefix:
                    capture("recovery_start")
                plans = []
                for side, arm in (("right", slice(7, 13)), ("left", slice(0, 6))):
                    plans.append(plan_and_execute(task, side, target[arm], baseline_contacts,
                                                  (lambda: sample_step("recovery")) if prefix else None))
                    if plans[-1]["status"] != "executed":
                        break
                final_tcp = np.array([task.robot.get_left_tcp_pose()[:3], task.robot.get_right_tcp_pose()[:3]])
                after = observe_task(task)
                final_error = 100 * np.linalg.norm(final_tcp - target_tcp, axis=1)
                pot_shift = 100 * np.linalg.norm(np.asarray(before["pot_pose"][:3]) - after["pot_pose"][:3])
                row = {
                    "episode": episode, "seed": log["seed"], "step": step, "target_frame": frame,
                    "before_tcp_error_cm": (100 * np.linalg.norm(initial_tcp - target_tcp, axis=1)).tolist(),
                    "after_tcp_error_cm": final_error.tolist(), "pot_translation_cm": float(pot_shift),
                    "initial_contacts": list(baseline_contacts.values()), "plans": plans,
                    "passed": len(plans) == 2 and all(plan["status"] == "executed" for plan in plans)
                    and bool(np.all(final_error <= 1)) and bool(pot_shift <= 0.5),
                }
                if prefix and row["passed"]:
                    # The recovery gate precedes expert grasp contact; the suffix uses task success.
                    with patch.object(task, "scene", SampledScene(task.scene, lambda: sample_step("expert_suffix"))):
                        for action in expert[frame + 1:]:
                            if task.eval_success:
                                break
                            task.take_action(action, action_type="qpos")
                        if task.eval_success and sample_ticks[-1] != physics_steps:
                            # Hold existing drive targets until the next 24 fps boundary.
                            last_sample = sampled_at
                            while sampled_at == last_sample:
                                task.scene.step()
                    row["suffix_success"] = bool(task.eval_success and task.check_success())
                    row["suffix_final_pot_height_m"] = float(task.pot.get_pose().p[2])
                    if row["suffix_success"]:
                        fields = ("qpos", "head_camera", "left_camera", "right_camera", "stage")
                        candidate = output / f"episode{episode}_step{step}.npz"
                        np.savez_compressed(candidate, **{
                            key: np.stack(values) for key, values in zip(fields, zip(*samples))
                        }, physics_step=np.asarray(sample_ticks),
                            physics_dt=task.scene.get_timestep())
                        row["candidate"] = str(candidate)
                        row["frames"] = len(samples)
                        row["instruction"] = log["instruction"]
                save_json(output / f"episode{episode}_step{step}.json", row)
                rows.append({**row, "plans": [
                    {k: v for k, v in plan.items() if k not in ("position", "velocity")} for plan in plans
                ]})
                print(f"\nepisode={episode} step={step} status={[p['status'] for p in plans]} "
                      f"TCP cm={final_error.round(2)} passed={row['passed']}", flush=True)
            finally:
                task.close_env(clear_cache=True)
    save_json(output / "summary.json", {
        "prefix_dir": str(prefix) if prefix else None,
        "server_metadata": manifest.get("server_metadata") if prefix else None,
        "passed": sum(row["passed"] for row in rows),
        "suffix_success": sum(bool(row.get("suffix_success")) for row in rows),
        "cases": rows,
    })


if __name__ == "__main__":
    main()
