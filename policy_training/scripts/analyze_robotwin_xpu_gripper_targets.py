"""Measure predicted TCP targets at gripper threshold crossings, without executing them."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml

from evaluate_robotwin_xpu_expert_tcp import tcp_positions


def first_crossing(initial, targets, threshold=0.1):
    if initial < threshold:
        return None
    for index, value in enumerate(targets):
        if value < threshold:
            return index
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    args = parser.parse_args()
    root = args.output_dir.resolve(strict=True)
    destination = root / "predicted_target_geometry.json"
    if destination.exists():
        raise FileExistsError(destination)
    capture = json.loads((root / "capture.json").read_text())
    predictions = {label: json.loads((root / f"predictions_{label}.json").read_text())
                   for label in ("control", "recovery")}
    records = {(r["episode"], r["frame"], r["offset_cm"]): r for r in capture["records"]}
    if len(records) != len(capture["records"]):
        raise ValueError("Duplicate captured input")
    os.chdir(args.robotwin_root)
    import sapien
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(task_name="lift_pot", task_config="demo_clean", render_freq=0, save_data=False,
                  need_plan=False, dual_arm_embodied=True, left_robot_file=robot_dir,
                  right_robot_file=robot_dir, left_embodiment_config=robot_config,
                  right_embodiment_config=robot_config)
    results = []
    for episode in capture["episodes"]:
        episode_records = [r for r in capture["records"] if r["episode"] == episode]
        seeds = {r["scene_seed"] for r in episode_records}
        if len(seeds) != 1:
            raise ValueError(f"Unexpected scene seeds for episode {episode}")
        task = lift_pot()
        task.setup_demo(now_ep_num=episode, seed=seeds.pop(), **config)
        try:
            if task.model_id != 0:
                raise ValueError("Unexpected pot model")
            for label, prediction in predictions.items():
                for row in prediction["rows"]:
                    if row["episode"] != episode:
                        continue
                    record = records[(episode, row["frame"], row["offset_cm"])]
                    pose = record["input_state"]["pot_pose"]
                    task.pot.actor.set_pose(sapien.Pose(pose[:3], pose[3:]))
                    grasp = np.asarray([task.pot.get_contact_point(i)[:3] for i in (0, 1)])
                    initial_distance = np.linalg.norm(np.asarray(record["tcp_m"]) - grasp, axis=1)
                    np.testing.assert_allclose(
                        initial_distance, [record["input_state"]["left_tcp_to_grasp"],
                                           record["input_state"]["right_tcp_to_grasp"]], atol=1e-6, rtol=0)
                    action = np.asarray(row["action"])
                    if action.shape != (8, 14) or not np.isfinite(action).all():
                        raise ValueError("Invalid prediction")
                    distance = np.linalg.norm(tcp_positions(task.robot, action) - grasp, axis=2)
                    initial = np.asarray(record["input_state"]["qpos"])[[6, 13]]
                    crossings = [first_crossing(initial[side], action[:, column])
                                 for side, column in enumerate((6, 13))]
                    results.append({
                        "label": label, "episode": episode, "frame": row["frame"],
                        "offset_cm": row["offset_cm"], "seed": row["seed"],
                        "initial_gripper": initial.tolist(), "initial_distance_m": initial_distance.tolist(),
                        "first_crossing_action_index": crossings,
                        "target_distance_at_crossing_m": [
                            None if index is None else float(distance[index, side])
                            for side, index in enumerate(crossings)],
                    })
        finally:
            task.close_env(clear_cache=True)
    expected = sum(len(prediction["rows"]) for prediction in predictions.values())
    if len(results) != expected:
        raise ValueError("Missing predicted target geometry")
    with destination.open("x") as stream:
        json.dump({"note": "Forward kinematics of predicted joint targets against the fixed input pot pose; "
                           "not executed motion or measured contact.", "rows": results},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
