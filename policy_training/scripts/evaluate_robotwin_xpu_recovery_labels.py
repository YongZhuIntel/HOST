"""Test recovery-label fitting on exact training inputs, with paired expert controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np

from evaluate_robotwin_xpu_recovery import save_json as write_json


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qpos_array(episode):
    return np.asarray([
        row["left_arm"] + [row["left_gripper"]] + row["right_arm"] + [row["right_gripper"]]
        for row in read_json(episode / f"{episode.name}.json")["data"]
    ], dtype=np.float32)


def moving_frames(qpos, boundary):
    if not 8 <= boundary <= len(qpos):
        raise ValueError("Recovery must contain at least eight frames")
    return [
        int(np.argmax(np.abs(qpos[7:boundary, columns] - qpos[:boundary - 7, columns]).mean(axis=1)))
        for columns in (slice(0, 6), slice(7, 13))
    ]


def dataset_case(dataset, index, frame, demo):
    """Pin sampling without fixed_samples, which changes the training target indices."""
    import torch
    from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    sample_frames = dataset.random_frames_to_tensor
    select_peer = dataset._preselect_task_video_peer
    normalize = dataset._normalize_qpos_delta_actions
    evidence = {}

    def frames(*args, **kwargs):
        if kwargs.get("forced_start_idx") is not None:
            raise ValueError("Expected ordinary tail-enabled training sampling")
        def choose_frame(low, high):
            if not low <= frame <= high:
                raise ValueError(f"Requested frame {frame} outside training sample bounds [{low}, {high}]")
            return frame

        with patch("random.randint", side_effect=choose_frame) as choose:
            result = sample_frames(*args, **kwargs)
        if choose.call_count != 1 or result[1] != frame:
            raise ValueError("Could not pin only the training start-index draw")
        evidence["agent_frames"] = list(map(int, result[2]))
        return result

    def peer(*args, **kwargs):
        return select_peer(*args, **{**kwargs, "fixed_demo_path": str(demo)})

    def targets(actions, reference, *args, **kwargs):
        if "raw_target" in evidence:
            raise ValueError("Multiple target normalization calls")
        evidence["raw_target"] = np.asarray(actions).copy()
        evidence["reference"] = np.asarray(reference).copy()
        return normalize(actions, reference, *args, **kwargs)

    with patch.object(dataset, "random_frames_to_tensor", frames), \
            patch.object(dataset, "_preselect_task_video_peer", peer), \
            patch.object(dataset, "_normalize_qpos_delta_actions", targets):
        batch = CustomCollator(512)([dataset._get_single_item(index)])
    if any(batch["task_video_dropped"]) or not batch["context_mask"].any() or batch["action_is_pad"].any():
        raise ValueError("Missing or padded training conditioning/targets")
    return batch, evidence


def prepare(args):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from evaluate_robotwin_xpu_openloop import path_targets

    run, output = args.run_dir, args.output_dir
    config_path = args.training_config or run / "ab/recovery/config.yaml"
    candidates = args.candidates_dir or run / "candidates"
    augmented = args.augmented_dir or run / "augmented"
    config = OmegaConf.load(config_path)
    if args.augmented_dir is not None:
        augmented_data = OmegaConf.load(augmented / "data_config.yaml").data.train
        for field in ("data_path", "cam_mapping_dir", "joint_action_mapping_dir"):
            config.data.train[field] = augmented_data[field]
    dataset = instantiate(config.data.train)
    if not dataset.sample_episode_tail or dataset.fixed_samples or dataset.T != 2 or dataset.action_frames != 24:
        raise ValueError("Expected the actual tail-enabled, fixed-span training configuration")
    paths = [Path(p) for p in read_json(Path(config.data.train.data_path))]
    accepted = [r for r in read_json(candidates / "summary.json")["cases"] if r.get("suffix_success")]
    if args.limit:
        accepted = [accepted[i] for i in np.linspace(0, len(accepted) - 1, min(args.limit, len(accepted)), dtype=int)]
    output.mkdir()
    (output / "inputs").mkdir()
    cases = []
    for row in accepted:
        episode = augmented / "train/lift_pot" / f"recovery_episode{row['episode']}_step{row['step']}"
        source = read_json(episode / "source.json")
        expert = Path(source["source_episode"])
        common_peers = set(read_json(episode / "task_paths.json")["same"]) & set(
            read_json(expert / "task_paths.json")["same"]
        )
        preferred = str(expert.parent / "episode3")
        demo = Path(preferred if preferred in common_peers else sorted(common_peers)[0])
        with np.load(candidates / f"episode{row['episode']}_step{row['step']}.npz") as arrays:
            boundary = int(np.flatnonzero(arrays["stage"] == "expert_suffix")[0])
            peaks = moving_frames(arrays["qpos"], boundary)
        if boundary < 10:
            raise ValueError(f"Recovery too short for unpadded first-eight scoring: {episode}")
        pair = f"episode{row['episode']}_step{row['step']}"
        shared = None
        points = (
            ("recovery_start", episode, 0),
            ("recovery_middle", episode, min(boundary // 2, boundary - 9)),
            ("expert_control", expert, source["target_frame"]),
        ) if not args.moving_only else (
            ("moving_left", episode, peaks[0]), ("moving_right", episode, peaks[1]),
        )
        for kind, path, frame in points:
            batch, evidence = dataset_case(dataset, paths.index(path), frame, demo)
            qpos = qpos_array(path)
            expected = path_targets(qpos, frame, 24, 24)
            np.testing.assert_array_equal(evidence["raw_target"], expected)
            np.testing.assert_array_equal(evidence["reference"], qpos[frame])
            if kind == "recovery_start":
                shared = {key: batch[key].clone() for key in ("task_video", "progress_gt")}
            elif kind == "expert_control":
                # Only image and proprio change; use the recovery-start window/progress.
                batch.update({key: value.clone() for key, value in shared.items()})
            case = {
                "id": f"{pair}_{kind}", "pair": pair, "kind": kind, "episode": row["episode"],
                "branch_step": row["step"], "frame": frame, "path": str(path), "demo": str(demo),
                "agent_frames": evidence["agent_frames"],
                "reference": qpos[frame].tolist(), "target": expected.tolist(),
                "next_target": qpos[np.minimum(np.arange(frame + 1, frame + 25), len(qpos) - 1)].tolist(),
                "instruction": (path / "instruction.txt").read_text().strip(),
            }
            input_path = output / "inputs" / f"{case['id']}.pt"
            torch.save({
                "input_image": batch["video"][:, :, 0].clone(),
                "proprio": batch["proprio"].reshape(1, -1),
                "context": batch["context"], "context_mask": batch["context_mask"],
                "task_video": batch["task_video"][0], "progress": batch["progress_gt"][0] * 2 - 1,
                "target": batch["action"][0],
            }, input_path)
            case["input_sha256"] = sha256(input_path)
            cases.append(case)
        print(f"Prepared {pair} ({len(cases)} cases)", flush=True)
    write_json(output / "cases.json", {
        "run_dir": str(run), "cases": cases,
        "target_semantics": "Exact ordinary Dataset sample: round(linspace(t,t+24,24)), end-clipped",
        "control": "Expert image/qpos, recovery-start demo window and progress; own expert action labels",
        "training_config_sha256": sha256(config_path),
        "augmented_data_config_sha256": sha256(augmented / "data_config.yaml"),
    })


def decode(evaluator, normalized, reference):
    from action_utils import add_qpos_reference, denormalize_action
    from diagnose_robotwin_xpu_sampling_confirmation import action_bounds, normalization_bounds

    low, high = normalization_bounds(evaluator)
    bounds = action_bounds(14, evaluator._qpos_delta_columns, evaluator.qpos_delta_clip)
    clipped = np.clip(normalized[:, :14], -bounds, bounds)
    return add_qpos_reference(
        denormalize_action(clipped, low, high, use_6d_rotation=False,
                           action_col_map=evaluator._action_col_map),
        np.asarray(reference, dtype=np.float32), evaluator._qpos_delta_columns,
    )


def predict(args):
    import torch
    from compare_robotwin_xpu_train_infer import tensor_diff
    from evaluate_robotwin_xpu_openloop import joints_dict
    from prepare_robotwin_xpu_data import DATASET, VIEWS

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "policy_training/eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    model_root = "/llm/models/HOST"
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=f"{model_root}/diffsynth", DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=f"{model_root}/.cache/huggingface",
        TORCH_HOME=f"{model_root}/.cache/torch", XFORMERS_DISABLED="1",
    )
    torch.use_deterministic_algorithms(True)
    manifest = read_json(args.output_dir / "cases.json")
    cases = manifest["cases"][:args.limit] if args.limit else manifest["cases"]
    destination = args.output_dir / f"predictions_{args.label}.jsonl"
    if destination.exists():
        raise FileExistsError(destination)
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint), dataset_name=DATASET, views=VIEWS,
        diffusion_steps=1, device="xpu:0", text_device="cpu",
    )
    evaluator.model.num_inference_steps_progress = 10
    with torch.inference_mode(), destination.open("x") as stream:
        for case in cases:
            input_path = args.output_dir / "inputs" / f"{case['id']}.pt"
            if sha256(input_path) != case["input_sha256"]:
                raise ValueError(f"Changed input: {input_path}")
            inputs = torch.load(input_path, map_location="cpu", weights_only=True)
            reference = np.asarray(case["reference"], dtype=np.float32)
            target = np.asarray(case["target"], dtype=np.float32)
            decoded_target = decode(evaluator, inputs["target"].numpy(), reference)
            clipping = float(np.abs(decoded_target - target).max())
            expected_proprio = evaluator._normalize_joints(joints_dict(reference)).cpu()
            np.testing.assert_allclose(inputs["proprio"].numpy(), expected_proprio.float().numpy(), atol=0.005, rtol=0)
            for mode in args.progress_modes:
                for seed in args.seeds:
                    torch.xpu.synchronize()
                    start = time.monotonic()
                    kwargs = dict(
                        prompt=None, input_image=inputs["input_image"], num_video_frames=5,
                        action_horizon=24, context=inputs["context"].clone(),
                        context_mask=inputs["context_mask"].clone(), proprio=inputs["proprio"],
                        task_video=inputs["task_video"], num_inference_steps=1, seed=seed,
                        test_action_with_infer_action=False, task_video_dropped=False,
                        progress_override=inputs["progress"] if mode == "teacher" else None,
                    )
                    result = evaluator.model.infer_joint(**kwargs)
                    torch.xpu.synchronize()
                    normalized = result["action"].float().cpu().numpy()
                    prediction = decode(evaluator, normalized, reference)
                    if prediction.shape != (24, 14) or not np.isfinite(prediction).all():
                        raise ValueError("Invalid prediction")
                    repeat_diff = None
                    if case == cases[0] and seed == args.seeds[0]:
                        repeated = evaluator.model.infer_joint(**kwargs)["action"].float().cpu().numpy()
                        repeat_diff = float(np.abs(repeated - normalized).max())
                        if repeat_diff != 0:
                            raise ValueError(f"Seeded inference did not reproduce exactly: {repeat_diff}")
                    row = {
                        "case": case["id"], "checkpoint": str(args.checkpoint), "label": args.label,
                        "mode": mode, "seed": seed, "seconds": time.monotonic() - start,
                        "input_sha256": case["input_sha256"], "action": prediction.tolist(),
                        "target_clip_max_abs": clipping,
                        "normalized_first8_mse": float(np.square(
                            normalized[:8, :14] - inputs["target"][:8, :14].numpy()
                        ).mean()),
                        "proprio_diff": tensor_diff(inputs["proprio"], expected_proprio),
                        "repeat_max_abs": repeat_diff,
                    }
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"{args.label} {case['id']} {mode} seed={seed}: {row['seconds']:.2f}s", flush=True)
    write_json(args.output_dir / f"complete_{args.label}.json", {
        "checkpoint": str(args.checkpoint), "cases": len(cases), "seeds": args.seeds,
        "modes": args.progress_modes, "predictions_sha256": sha256(destination),
        "checkpoint_config_sha256": sha256(args.checkpoint.parent / "config.yaml"),
    })


def error_metrics(prediction, target, reference, tcp):
    if (prediction.shape != (24, 14) or target.shape != (24, 14) or reference.shape != (14,)
            or not all(np.isfinite(a).all() for a in (prediction, target, reference))):
        raise ValueError("Expected finite 24x14 qpos chunks and a 14-dimensional reference")
    predicted_tcp, target_tcp = tcp(np.vstack((prediction, target))).reshape(2, 24, 2, 3)
    reference_tcp = tcp(reference[None])[0]
    error = np.abs(prediction - target)
    return {
        "first8_arm_mae_rad_left_right": [float(error[:8, col].mean()) for col in (slice(0, 6), slice(7, 13))],
        "first8_gripper_mae_left_right": error[:8, [6, 13]].mean(axis=0).tolist(),
        "tcp_error_cm_at_1_4_8": (100 * np.linalg.norm(predicted_tcp - target_tcp, axis=-1))[[0, 3, 7]].tolist(),
        "first8_mean_tcp_error_cm_left_right": (100 * np.linalg.norm(
            predicted_tcp[:8] - target_tcp[:8], axis=-1
        )).mean(axis=0).tolist(),
        "endpoint24_tcp_error_cm_left_right": (
            100 * np.linalg.norm(predicted_tcp[-1] - target_tcp[-1], axis=-1)
        ).tolist(),
        "endpoint8_predicted_movement_cm_left_right": (
            100 * np.linalg.norm(predicted_tcp[7] - reference_tcp, axis=-1)
        ).tolist(),
        "endpoint8_label_movement_cm_left_right": (
            100 * np.linalg.norm(target_tcp[7] - reference_tcp, axis=-1)
        ).tolist(),
        "endpoint24_predicted_movement_cm_left_right": (
            100 * np.linalg.norm(predicted_tcp[-1] - reference_tcp, axis=-1)
        ).tolist(),
        "endpoint24_label_movement_cm_left_right": (
            100 * np.linalg.norm(target_tcp[-1] - reference_tcp, axis=-1)
        ).tolist(),
        "label_displacement8_arm_rad_left_right": [
            float(np.abs(target[7, col] - reference[col]).mean()) for col in (slice(0, 6), slice(7, 13))
        ],
    }


def score(args):
    from evaluate_robotwin_xpu_expert_tcp import tcp_positions
    import yaml

    manifest = read_json(args.output_dir / "cases.json")
    cases = {c["id"]: c for c in manifest["cases"]}
    predictions = []
    paired_keys = None
    for label in args.score_labels:
        complete = read_json(args.output_dir / f"complete_{label}.json")
        path = args.output_dir / f"predictions_{label}.jsonl"
        if sha256(path) != complete["predictions_sha256"]:
            raise ValueError(f"Incomplete prediction file: {label}")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        keys = {(r["case"], r["mode"], r["seed"]) for r in rows}
        if (len(rows) != len(keys) or len(rows) != complete["cases"] * len(complete["seeds"]) * len(complete["modes"])
                or (paired_keys is not None and keys != paired_keys)):
            raise ValueError(f"Incomplete paired predictions: {label}")
        paired_keys = keys
        predictions.extend(rows)
    os.chdir(args.robotwin_root)
    from envs import CONFIGS_PATH
    from envs.lift_pot import lift_pot

    config = yaml.safe_load(Path("task_config/demo_clean.yml").read_text())
    robot_dir = yaml.safe_load((Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    robot_config = yaml.safe_load((Path(robot_dir) / "config.yml").read_text())
    config.update(
        task_name="lift_pot", task_config="demo_clean", render_freq=0, save_data=False,
        need_plan=False, dual_arm_embodied=True, left_robot_file=robot_dir, right_robot_file=robot_dir,
        left_embodiment_config=robot_config, right_embodiment_config=robot_config,
    )
    task = lift_pot()
    task.setup_demo(now_ep_num=0, seed=0, **config)
    scored = []
    try:
        tcp = lambda qpos: tcp_positions(task.robot, qpos)
        for row in predictions:
            case = cases[row["case"]]
            reference = np.asarray(case["reference"])
            target = np.asarray(case["target"])
            prediction = np.asarray(row["action"])
            hold = np.repeat(reference[None], 24, axis=0)
            scored.append({
                **{k: row[k] for k in ("case", "label", "mode", "seed", "target_clip_max_abs", "normalized_first8_mse")},
                "kind": case["kind"],
                **error_metrics(prediction, target, reference, tcp),
                "hold": error_metrics(hold, target, reference, tcp),
                "next8": error_metrics(prediction, np.asarray(case["next_target"]), reference, tcp),
            })
    finally:
        task.close_env(clear_cache=True)
    summary = {}
    metrics = ("first8_arm_mae_rad_left_right", "first8_gripper_mae_left_right",
               "tcp_error_cm_at_1_4_8", "first8_mean_tcp_error_cm_left_right",
               "endpoint24_tcp_error_cm_left_right", "endpoint8_predicted_movement_cm_left_right",
               "endpoint8_label_movement_cm_left_right", "endpoint24_predicted_movement_cm_left_right",
               "endpoint24_label_movement_cm_left_right",
               "label_displacement8_arm_rad_left_right", "normalized_first8_mse")
    for kind in sorted({r["kind"] for r in scored}):
        summary[kind] = {}
        for mode in sorted({r["mode"] for r in scored}):
            selection = [r for r in scored if r["kind"] == kind and r["mode"] == mode]
            by_label = {}
            for label in args.score_labels:
                selected = [r for r in selection if r["label"] == label]
                by_label[label] = {"runs": len(selected), **{
                    name: np.mean([r[name] for r in selected], axis=0).tolist() for name in metrics
                }}
            hold_label = "control" if "control" in args.score_labels else args.score_labels[0]
            selected = [r for r in selection if r["label"] == hold_label]
            by_label["hold"] = {name: np.mean([r["hold"][name] for r in selected], axis=0).tolist()
                                for name in metrics if name != "normalized_first8_mse"}
            if "control" in args.score_labels and "recovery" in args.score_labels:
                a = {(r["case"], r["seed"]): r for r in selected}
                b = {(r["case"], r["seed"]): r for r in selection if r["label"] == "recovery"}
                by_label["recovery_beats_control_fraction_endpoint_left_right"] = np.mean([
                    np.asarray(b[key]["tcp_error_cm_at_1_4_8"])[-1] < np.asarray(a[key]["tcp_error_cm_at_1_4_8"])[-1]
                    for key in a
                ], axis=0).tolist()
            summary[kind][mode] = by_label
    write_json(args.output_dir / "summary.json", {
        "summary": summary, "rows": scored, "cases_manifest_sha256": sha256(args.output_dir / "cases.json"),
        "note": "In-sample label fitting, not closed-loop success; primary target is the exact training target.",
    })
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "predict", "score"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label", choices=("baseline", "control", "recovery"))
    parser.add_argument("--score-labels", nargs="+", choices=("baseline", "control", "recovery"),
                        default=["baseline", "control", "recovery"])
    parser.add_argument("--training-config", type=Path,
                        help="Use this pre-training config instead of the recovery branch config")
    parser.add_argument("--candidates-dir", type=Path, help="Audited candidate directory")
    parser.add_argument("--augmented-dir", type=Path, help="Prepared dataset root")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--progress-modes", nargs="+", choices=("teacher", "predicted"), default=["teacher", "predicted"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--moving-only", action="store_true",
                        help="Prepare peak eight-step arm-motion windows instead of start/middle controls")
    parser.add_argument("--robotwin-root", type=Path, default=Path("/llm/zhuyong/RoboTwin"))
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    for name in ("training_config", "candidates_dir", "augmented_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve(strict=True))
    if len(set(args.score_labels)) != len(args.score_labels):
        parser.error("--score-labels must not contain duplicates")
    if args.mode == "predict":
        if args.checkpoint is None or args.label is None:
            parser.error("predict requires --checkpoint and --label")
        args.checkpoint = args.checkpoint.resolve(strict=True)
    {"prepare": prepare, "predict": predict, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
