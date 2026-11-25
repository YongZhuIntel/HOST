"""Locate sustained right-TCP lag and test open-loop recovery from logged rollouts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np
import yaml

from evaluate_robotwin_xpu_expert_tcp import tcp_positions

WINDOW_STEPS = (32, 40, 48, 56, 64)


def project_path(points, path):
    segments = np.diff(path, axis=0)
    offsets = points[:, None] - path[:-1]
    lengths_sq = np.sum(segments**2, axis=-1)
    fraction = np.clip(np.sum(offsets * segments, axis=-1) / np.maximum(lengths_sq, 1e-12), 0, 1)
    residual = offsets - fraction[..., None] * segments
    index = np.argmin(np.sum(residual**2, axis=-1), axis=1)
    return residual[np.arange(len(points)), index]


def window_geometry(task, states, expert_qpos, *, steps=WINDOW_STEPS):
    expert = tcp_positions(task.robot, expert_qpos)
    model = tcp_positions(task.robot, physical_targets(states))
    result = {}
    # Match phase using the left TCP only, with a bounded search near action-count alignment.
    for step in steps:
        candidates = np.arange(max(0, step - 17), min(64, step + 8) + 1)
        frame = int(candidates[np.argmin(np.linalg.norm(
            expert[candidates, 0] - model[step, 0], axis=1
        ))])
        # Limit geometric matching to the approach/closure path, excluding the subsequent lift.
        path = expert[:73]
        residual = np.stack([project_path(model[step:step + 1, arm], path[:, arm])[0]
                             for arm in range(2)])
        inward = np.asarray([task.pot.get_contact_point(0)[:3], task.pot.get_contact_point(1)[:3]])
        inward[:, 2] = model[step, :, 2]
        inward -= model[step]
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-12)
        result[str(step)] = {
            "expert_frame": frame,
            "phase_match_left_error_cm": float(100 * np.linalg.norm(expert[frame, 0] - model[step, 0])),
            "path_error_cm": (100 * np.linalg.norm(residual, axis=1)).tolist(),
            "inward_shortfall_cm": (-100 * (residual * inward).sum(axis=1)).tolist(),
            "inward": inward.tolist(),
            "tcp": model[step].tolist(),
        }
    return result


def score_windows(task, qpos, geometry, predictions):
    expert = tcp_positions(task.robot, qpos[:73])
    results = {}
    for step, row in predictions.items():
        case = geometry[step]
        results[step] = {}
        for label, variant in row.items():
            position = tcp_positions(task.robot, np.asarray(variant["action"]))
            errors = np.stack([np.linalg.norm(project_path(position[:, arm], expert[:, arm]), axis=1)
                               for arm in range(2)], axis=1)
            inward = 100 * ((position - np.asarray(case["tcp"])) * np.asarray(case["inward"])).sum(axis=2)
            results[step][label] = {
                "path_error_cm_by_step": (100 * errors).tolist(),
                "endpoint_inward_motion_cm": inward[-1].tolist(),
                "window_indices": variant["indices"],
            }
    return results


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def right_tcp(robot, targets):
    return tcp_positions(robot, targets)[:, 1]


def physical_targets(states):
    targets = np.asarray([state["qpos"] for state in states])
    arms = np.asarray([state["physical_arm_qpos"] for state in states])
    targets[:, :6], targets[:, 7:13] = arms[:, :6], arms[:, 6:]
    return targets


def first_sustained_lag(lag, threshold_cm=2.0, run_length=3):
    for step in range(1, len(lag) - run_length + 1):
        if np.all(lag[step:step + run_length] >= threshold_cm):
            return step
    return None


def recovery_metrics(robot, qpos, frame, start_tcp, action):
    expert = right_tcp(robot, qpos[frame + 1:frame + 9])
    predicted = right_tcp(robot, action)
    prediction_error = 100 * np.linalg.norm(predicted - expert, axis=1)
    hold_error = 100 * np.linalg.norm(start_tcp - expert, axis=1)
    same_target_start_error = 100 * np.linalg.norm(start_tcp - expert[-1])
    return {
        "start_tcp_error_cm": float(100 * np.linalg.norm(
            start_tcp - right_tcp(robot, qpos[frame:frame + 1])[0]
        )),
        "prediction_error_cm": prediction_error.tolist(),
        "hold_error_cm": hold_error.tolist(),
        "start_to_same_endpoint_cm": float(same_target_start_error),
        "endpoint_gain_vs_hold_cm": float(hold_error[-1] - prediction_error[-1]),
    }


def simulate(args, manifest, score=False):
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot
    from evaluate_robotwin_xpu_execution import observe_task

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
    analysis = read_json(args.output_dir / "onset.json") if score else {}
    prediction_name = "expert_control_predictions.json" if args.expert_control_replay else "predictions.json"
    predictions = read_json(args.output_dir / prediction_name) if score else {}
    results = {}
    for episode in manifest["episodes"]:
        log = read_json(args.log_dir / f"episode{episode}.json")
        with np.load(args.replay_dir / f"episode{episode}.npz") as replay:
            expert_qpos = replay["original_qpos"]
            np.testing.assert_array_equal(log["source_indices"], replay["source_indices"])
        task = lift_pot()
        task.setup_demo(now_ep_num=episode, seed=log["seed"], is_test=True, **config)
        try:
            task.set_instruction(log["instruction"])
            actual = observe_task(task)
            for key in ("pot_pose", "qpos", "physical_arm_qpos"):
                np.testing.assert_allclose(actual[key], log["initial"][key], atol=1e-5, rtol=0)
            if score:
                row = analysis[str(episode)]
                if args.expert_control_replay:
                    paired = {
                        step: {"expert_state": variant}
                        for step, variant in predictions[str(episode)].items()
                    }
                    scored = score_windows(task, expert_qpos, row["geometry"], paired)
                    for step, case in scored.items():
                        frame = row["geometry"][step]["expert_frame"]
                        expert_tcp = tcp_positions(task.robot, expert_qpos[frame + 1:frame + 9])
                        pred_tcp = tcp_positions(task.robot, np.asarray(paired[step]["expert_state"]["action"]))
                        case["expert_state"]["matched_endpoint_error_cm"] = (
                            100 * np.linalg.norm(pred_tcp[-1] - expert_tcp[-1], axis=1)
                        ).tolist()
                    results[str(episode)] = scored
                    continue
                if args.window_ab:
                    results[str(episode)] = score_windows(
                        task, expert_qpos, row["geometry"], predictions[str(episode)],
                    )
                    continue
                frame = row["capture_step"] - 1
                action = np.asarray(predictions[str(episode)]["action"])
                results[str(episode)] = recovery_metrics(
                    task.robot, expert_qpos, frame, np.asarray(row["capture_right_tcp"]), action,
                )
                continue

            states = [log["initial"]] + [step["after"] for step in log["steps"][:64]]
            if args.window_ab:
                geometry = window_geometry(task, states, expert_qpos)
            model = right_tcp(task.robot, physical_targets(states))
            commanded = right_tcp(task.robot, np.asarray([state["qpos"] for state in states]))
            # Log step n means n actions executed. The expert's initial drive pose is frame 0.
            frames = np.maximum(0, np.arange(len(states)) - 1)
            expert = right_tcp(task.robot, expert_qpos)
            tangent = expert[frames + 4] - expert[np.maximum(0, frames - 4)]
            length = np.linalg.norm(tangent, axis=1)
            direction = tangent / np.maximum(length[:, None], 1e-10)
            lag = 100 * np.sum((expert[frames] - model) * direction, axis=1)
            lag[length < 0.002] = 0
            onset = first_sustained_lag(lag)
            if onset is None:
                raise ValueError(f"No sustained right-TCP lag detected for episode {episode}")
            chunk = next(chunk for chunk in log["chunks"] if chunk["start_action"] >= onset)
            capture_step = WINDOW_STEPS[-1] if args.window_ab else chunk["start_action"]
            frames_to_capture = range(0, capture_step + 1, 8)
            images = {camera: [] for camera in ("head_camera", "left_camera", "right_camera")}
            captured_states = []
            for step in range(capture_step + 1):
                if step in frames_to_capture:
                    obs = task.get_obs()
                    state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                    np.testing.assert_allclose(state, states[step]["qpos"], atol=1e-5, rtol=0)
                    if args.window_ab:
                        actual = observe_task(task)
                        for key in ("physical_arm_qpos", "pot_pose"):
                            np.testing.assert_allclose(actual[key], states[step][key], atol=1e-4, rtol=0)
                    captured_states.append(state)
                    for camera in images:
                        images[camera].append(obs["observation"][camera]["rgb"].copy())
                if step < capture_step:
                    task.take_action(log["steps"][step]["target"], action_type="qpos")
            reconstructed = observe_task(task)
            reconstruction_error = {}
            for key in ("qpos", "physical_arm_qpos", "pot_pose"):
                reconstruction_error[key] = float(np.max(
                    np.abs(np.asarray(reconstructed[key]) - states[capture_step][key])
                ))
                np.testing.assert_allclose(reconstructed[key], states[capture_step][key], atol=1e-4, rtol=0)
            np.testing.assert_allclose(task.robot.get_right_tcp_pose()[:3], model[capture_step], atol=1e-4, rtol=0)
            np.savez_compressed(
                args.output_dir / f"episode{episode}.npz", states=np.stack(captured_states),
                **{key: np.stack(value) for key, value in images.items()},
            )
            analysis[str(episode)] = {
                "onset_step": onset, "capture_step": capture_step, "instruction": log["instruction"],
                "onset_lag_cm": float(lag[onset]), "capture_lag_cm": float(lag[capture_step]),
                "capture_right_tcp": model[capture_step].tolist(),
                "reconstruction_max_abs_difference": reconstruction_error,
                "signed_lag_cm": lag.tolist(),
                "tcp_distance_cm": (100 * np.linalg.norm(expert[frames] - model, axis=1)).tolist(),
                "model_tracking_error_cm": (100 * np.linalg.norm(commanded - model, axis=1)).tolist(),
                "model_right_tcp_m": model.tolist(), "expert_right_tcp_m": expert[frames].tolist(),
                "logged_prediction": recovery_metrics(
                    task.robot, expert_qpos, chunk["start_action"] - 1,
                    model[chunk["start_action"]], chunk["predicted_actions"],
                ),
            }
            if args.window_ab:
                analysis[str(episode)]["geometry"] = geometry
        finally:
            task.close_env(clear_cache=True)
    output_name = "expert_control.json" if args.expert_control_replay else "recovery.json"
    save_json(args.output_dir / (output_name if score else "onset.json"), results if score else analysis)


def predict(args, manifest):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "deploy"), str(root / "policy_training/eval/real_openloop")]
    import _ensure_project_src

    _ensure_project_src.ensure()
    from host_robotwin_policy import HostRobotwinPolicy
    from policy.host_wrapper import _load_demo_frames
    from self_grounded_predictor_eval import SelfGroundedPredictorEval
    import torch

    torch.use_deterministic_algorithms(True)
    views = ["head_camera", "wrist_camera"]
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint), dataset_name="robotwin_aloha_joint", views=views,
        diffusion_steps=1, device="xpu:0", text_device="xpu:1", task_window_mode="centered_uniform",
    )
    evaluator.model.num_inference_steps_progress = 10
    policy = HostRobotwinPolicy(evaluator, views, execute_steps=8, deterministic_seed=True)
    with zipfile.ZipFile(manifest["archive"]) as archive, tempfile.TemporaryDirectory() as temp:
        demo = Path(temp) / "episode3.hdf5"
        demo.write_bytes(archive.read("aloha-agilex_clean_50/data/episode3.hdf5"))
        reset = {"reset": True, "demo_frames": _load_demo_frames(demo, 30, 24)}
    analysis = read_json(args.output_dir / "onset.json")
    rows = {}
    if args.expert_control_replay:
        from evaluate_robotwin_xpu_expert_replay import input_request

        saved = read_json(args.output_dir / "predictions.json")
        for episode in manifest["episodes"]:
            label = str(episode)
            row = analysis[label]
            policy.infer(reset)
            rows[label] = {}
            with np.load(args.expert_control_replay / f"episode{episode}.npz") as replay:
                np.testing.assert_allclose(replay["qpos"], replay["original_qpos"], atol=1e-4, rtol=0)
                for step, case in row["geometry"].items():
                    frame = case["expert_frame"]
                    old = saved[label][step]["aligned_expert"]
                    indices = old["indices"]
                    if not indices or min(indices) < 0 or max(indices) >= evaluator.task_total_frames:
                        raise ValueError("Invalid saved expert window indices")

                    def fixed_window(max_frames):
                        expected = 1 + (max_frames - 1) * (evaluator.n_per_seg - 1)
                        if len(indices) != expected:
                            raise ValueError("Saved expert window has an unexpected shape")
                        evaluator.current_video_indices = indices
                        return evaluator._frames_to_video_tensor([
                            [np.asarray(view[index], dtype=np.uint8) for index in indices]
                            for view in evaluator._task_frames
                        ])

                    payload = input_request(replay, {}, frame, "raster", row["instruction"], 0)
                    with patch.object(evaluator, "_get_task_video_window", side_effect=fixed_window):
                        action = policy.infer(payload)["action"]
                    rows[label][step] = {"action": action.tolist(), "indices": indices, "frame": frame}
        save_json(args.output_dir / "expert_control_predictions.json", rows)
        return
    if args.window_ab:
        prepared = Path(manifest["prepared_dir"]) / "train" / "lift_pot"

        def load_progress(episode):
            values = read_json(prepared / f"episode{episode}" / "info_dtw.json")["aligned_progress"]
            return np.asarray([values[str(index)] for index in range(len(values))], dtype=float)

        demo_progress = load_progress(3)
    for episode in manifest["episodes"]:
        row = analysis[str(episode)]
        policy.infer(reset)
        if args.window_ab:
            expert_progress = load_progress(episode)
            if len(demo_progress) != evaluator.task_total_frames:
                raise ValueError("Demo progress and decoded frames differ in length")
            evaluator._task_aligned_progress = demo_progress
            rows[str(episode)] = {}
        with np.load(args.output_dir / f"episode{episode}.npz") as obs:
            for i, state in enumerate(obs["states"]):
                payload = {
                    "observation.images.cam_high": obs["head_camera"][i],
                    "observation.images.cam_left_wrist": obs["left_camera"][i],
                    "observation.images.cam_right_wrist": obs["right_camera"][i],
                    "observation.state": state, "task": row["instruction"], "seed": 0,
                }
                free_frame = evaluator.predicted_task_frame_idx
                result = policy.infer(payload)
                if not args.window_ab or 8 * i not in WINDOW_STEPS:
                    continue
                step = str(8 * i)
                native_next = evaluator.predicted_task_frame_idx
                native_indices = list(evaluator.current_video_indices)
                if free_frame is None:
                    raise ValueError("Missing self-estimated frame at the comparison step")
                case = row["geometry"][step]
                frame = case["expert_frame"]
                self_end = min(free_frame + evaluator.action_frames, len(demo_progress) - 1)
                expert_end = min(frame + evaluator.action_frames, len(expert_progress) - 1)
                variants = {"native": {"action": result["action"].tolist(), "indices": native_indices}}
                for label, pair in (
                    ("aligned_self", demo_progress[[free_frame, self_end]]),
                    ("aligned_expert", expert_progress[[frame, expert_end]]),
                ):
                    def aligned_window(max_frames):
                        return evaluator._get_training_dtw_window(max_frames, pair)

                    evaluator.predicted_task_frame_idx = free_frame
                    with patch.object(evaluator, "_get_task_video_window", side_effect=aligned_window):
                        action = policy.infer(payload)["action"]
                    indices = list(evaluator.current_video_indices)
                    if len(indices) != len(native_indices):
                        raise ValueError("Window shape changed between variants")
                    variants[label] = {"action": action.tolist(), "indices": indices}
                evaluator.predicted_task_frame_idx = native_next
                rows[str(episode)][step] = variants
        if args.window_ab:
            continue
        rows[str(episode)] = {
            "action": result["action"].tolist(), "video_indices": evaluator.current_video_indices,
        }
    save_json(args.output_dir / "predictions.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "predict", "score"))
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expert-control-replay", type=Path, help="Exact-frame expert replay for the saved window A/B")
    parser.add_argument("--window-ab", action="store_true", help="Capture and compare windows at steps 32–64")
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    args = parser.parse_args()
    if args.expert_control_replay and args.mode == "capture":
        parser.error("--expert-control-replay applies only to predict and score")
    for key in ("replay_dir", "log_dir", "output_dir"):
        setattr(args, key, getattr(args, key).resolve())
    manifest = read_json(args.replay_dir / "manifest.json")
    if args.mode == "predict":
        if args.checkpoint is None:
            parser.error("predict requires --checkpoint")
        predict(args, manifest)
    else:
        if args.mode == "capture":
            args.output_dir.mkdir()
        simulate(args, manifest, score=args.mode == "score")


if __name__ == "__main__":
    main()
