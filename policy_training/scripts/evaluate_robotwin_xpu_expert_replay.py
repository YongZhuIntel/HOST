"""Compare paired raster/RT expert observations through the deployed HOST server."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import sys

import _ensure_project_src

_ensure_project_src.ensure()

import numpy as np

from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, chunk_metrics, joints_dict, load_prepared_episode
from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
from robotwin_motion_diagnostics import motion_group


CAMERAS = ("head_camera", "left_camera", "right_camera")


def demo_request(frames: dict) -> dict:
    head, wrist = frames[VIEWS[0]], frames[VIEWS[1]]
    if not head or len(head) != len(wrist) or any(image.shape[1] % 2 for image in wrist):
        raise ValueError("Invalid prepared demonstration views")
    return {
        "reset": True,
        "demo_frames": {
            "head_camera": head,
            "left_camera": [image[:, :image.shape[1] // 2] for image in wrist],
            "right_camera": [image[:, image.shape[1] // 2:] for image in wrist],
        },
    }


def input_request(replay, prepared_frames: dict, frame: int, mode: str, instruction: str, seed: int) -> dict:
    if mode == "raster":
        matches = np.flatnonzero(replay["sampled_frames"] == frame)
        if len(matches) != 1:
            raise ValueError(f"Expected one raster capture for frame {frame}, got {len(matches)}")
        images = [replay[camera][matches[0]] for camera in CAMERAS]
    elif mode == "rt":
        head = prepared_frames[VIEWS[0]][frame]
        wrist = prepared_frames[VIEWS[1]][frame]
        midpoint = wrist.shape[1] // 2
        # Prepared RT images already use the training channel order; the server swaps once.
        images = [np.ascontiguousarray(image[..., ::-1]) for image in (
            head, wrist[:, :midpoint], wrist[:, midpoint:],
        )]
    else:
        raise ValueError(f"Unknown observation mode {mode!r}")
    return {
        "observation.images.cam_high": images[0],
        "observation.images.cam_left_wrist": images[1],
        "observation.images.cam_right_wrist": images[2],
        "observation.state": replay["qpos"][frame],
        "task": instruction,
        "seed": seed,
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    for mode in ("raster", "rt"):
        result[mode] = {}
        for group in ("static", "medium", "large"):
            subset = [row for row in rows if row["mode"] == mode and row["motion_group"] == group]
            if not subset:
                result[mode][group] = {"count": 0}
                continue
            mae = statistics.mean(row["mae_model"] for row in subset)
            hold = statistics.mean(row["mae_hold"] for row in subset)
            result[mode][group] = {
                "count": len(subset), "mae_model": mae, "mae_hold": hold,
                "model_hold_ratio": mae / hold if hold else None,
                "predicted_offset": statistics.mean(row["predicted_offset"] for row in subset),
                "gripper_mae": statistics.mean(row["gripper_mae_model"] for row in subset),
            }
    return result


def paired_summary(rows: list[dict]) -> dict:
    raster = {}
    rt = {}
    for row in rows:
        key = (row["episode"], row["seed"], row["frame"])
        target = raster if row["mode"] == "raster" else rt if row["mode"] == "rt" else None
        if target is None or key in target:
            raise ValueError(f"Unknown mode or duplicate paired case: {key}")
        target[key] = row
    if not raster or set(raster) != set(rt):
        raise ValueError("Raster and RT predictions do not contain the same paired cases")
    result = {}
    for group in ("static", "medium", "large"):
        pairs = [(raster[key], rt[key]) for key in raster if raster[key]["motion_group"] == group]
        if any(left["motion_group"] != right["motion_group"] for left, right in pairs):
            raise ValueError(f"Motion groups differ between paired {group} cases")
        result[group] = {
            "count": len(pairs),
            "mean_raster_minus_rt_mae": statistics.mean(
                left["mae_model"] - right["mae_model"] for left, right in pairs
            ) if pairs else None,
            "fraction_raster_worse": statistics.mean(
                left["mae_model"] > right["mae_model"] for left, right in pairs
            ) if pairs else None,
        }
    return result


def historical_comparison(rows: list[dict], historical_rows: list[dict]) -> dict:
    current = {
        (row["episode"], row["seed"], row["frame"]): row
        for row in rows if row["mode"] == "rt"
    }
    pairs = []
    for episode in historical_rows:
        episode_path = Path(episode["episode"])
        if episode_path.parent.name != "lift_pot":
            continue
        episode_id = int(episode_path.name.removeprefix("episode"))
        for chunk in episode["free"]["chunks"]:
            key = (episode_id, episode["seed"], chunk["frame"])
            if key not in current:
                continue
            row = current[key]
            if Path(row["demo"]) != Path(episode["demo_episode"]):
                raise ValueError(f"Historical demo mismatch for {key}")
            if row["motion_group"] != chunk["motion_group"]:
                raise ValueError(f"Historical motion group mismatch for {key}")
            reference = np.asarray(chunk["reference_qpos"], dtype=np.float32)
            target = np.asarray(chunk["current_expert"], dtype=np.float32)
            prediction = np.asarray(chunk["prediction"], dtype=np.float32)[:8]
            metrics = chunk_metrics(prediction, np.vstack((reference, target)), 0)
            if not np.isclose(metrics["mae_hold"], row["mae_hold"], atol=1e-6, rtol=0):
                raise ValueError(f"Historical expert target differs for {key}")
            offset = float(np.abs(prediction[:, ARM_COLUMNS] - reference[ARM_COLUMNS]).mean())
            pairs.append((row, metrics, offset))
    if not pairs:
        raise ValueError("No matching historical RT cases")
    result = {}
    for group in ("static", "medium", "large"):
        subset = [(row, metrics, offset) for row, metrics, offset in pairs if row["motion_group"] == group]
        result[group] = {
            "count": len(subset),
            "historical_mae": statistics.mean(metrics["mae_model"] for _, metrics, _ in subset) if subset else None,
            "deployment_rt_mae": statistics.mean(row["mae_model"] for row, _, _ in subset) if subset else None,
            "historical_predicted_offset": statistics.mean(
                offset for _, _, offset in subset) if subset else None,
            "deployment_rt_predicted_offset": statistics.mean(
                row["predicted_offset"] for row, _, _ in subset) if subset else None,
        }
    return {
        "groups": result,
        "note": "Same episode, demo, seed and frame; historical DTW/1-step progress/24-frame stride "
                "differs from deployment centered/10-step progress/8-frame stride.",
    }


def metadata_check(metadata: dict, args, *, allow_legacy_determinism: bool = False) -> None:
    expected = {
        "policy": "HOST", "views": VIEWS, "action_dim": 14, "execute_steps": 8,
        "checkpoint_dir": str(args.checkpoint_dir.resolve()), "checkpoint_step": None,
        "dataset_name": DATASET, "diffusion_steps": 1,
        "progress_diffusion_steps": args.progress_diffusion_steps,
        "task_window_mode": "centered_uniform", "deterministic": args.deterministic,
    }
    for key, value in expected.items():
        if key == "deterministic" and key not in metadata and allow_legacy_determinism and not value:
            logging.warning("Legacy server metadata did not record deterministic mode; it cannot be verified")
            continue
        if metadata.get(key) != value:
            raise ValueError(f"Server metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")


def evaluate_server(args, manifest: dict) -> None:
    import urllib.request

    with urllib.request.urlopen(f"http://{args.host}:{args.port}/healthz", timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"Server health check returned {response.status}")
    sys.path.insert(0, str(args.lingbot_root))
    from deploy.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = client.get_server_metadata()
    metadata_check(metadata, args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    episodes = args.episodes or manifest["episodes"]
    for episode_id in episodes:
        episode = args.prepared_dir / "val" / "lift_pot" / f"episode{episode_id}"
        demo_path = Path(json.loads((episode / "task_paths.json").read_text())["same"][0])
        original_qpos, frames, _ = load_prepared_episode(episode)
        _, demo_frames, _ = load_prepared_episode(demo_path)
        instruction = (episode / "instruction.txt").read_text().strip()
        with np.load(args.replay_dir / f"episode{episode_id}.npz") as replay:
            if replay["qpos"].shape != original_qpos.shape:
                raise ValueError(f"Replay and original qpos shape mismatch: {episode}")
            qpos_difference = np.abs(replay["qpos"] - original_qpos)
            if qpos_difference.max() > args.max_qpos_difference:
                raise ValueError(f"Replay qpos differs from original by {qpos_difference.max():.6g}: {episode}")
            for seed in args.seeds:
                for mode in ("raster", "rt"):
                    response = client.infer(demo_request(demo_frames))
                    if not response.get("reset"):
                        raise RuntimeError(f"Server rejected reset: {response}")
                    for frame in replay["sampled_frames"].tolist():
                        request = input_request(replay, frames, frame, mode, instruction, seed)
                        action = np.asarray(client.infer(request)["action"], dtype=np.float32)
                        if action.shape != (8, 14) or not np.isfinite(action).all():
                            raise ValueError(f"Invalid server output: {action.shape}")
                        qpos = replay["qpos"]
                        # 9.27.9 defines motion groups by the full 24-step expert hold.
                        hold24 = chunk_metrics(np.repeat(qpos[frame:frame + 1], 24, axis=0), qpos, frame)["mae_hold"]
                        metrics = chunk_metrics(action, qpos, frame)
                        rows.append({
                            "episode": episode_id, "demo": str(demo_path), "frame": frame,
                            "seed": seed, "mode": mode, "motion_group": motion_group(hold24),
                            "hold24": hold24, **metrics,
                            "predicted_offset": float(np.abs(action[:, ARM_COLUMNS] - qpos[frame, ARM_COLUMNS]).mean()),
                            "action": action.tolist(),
                        })
                    write_json(args.output_dir / "rows.json", rows)
                    logging.info("Evaluated episode%d seed=%d mode=%s", episode_id, seed, mode)
            logging.info("episode%d replay/original qpos max difference %.6g", episode_id, qpos_difference.max())
    write_json(args.output_dir / "rows.json", rows)
    summary = {
        "server_metadata": metadata, "replay_manifest": manifest, "episodes": episodes,
        "seeds": args.seeds, "stride": manifest["stride"], "score_steps": 8,
        "grouping": "24-step expert hold thresholds: static < .05, large >= .2",
        "modes": summarize(rows), "paired_raster_minus_rt": paired_summary(rows),
        "note": "Paired modes use replay qpos and the same prepared demo; not the historical DTW-window baseline.",
    }
    if args.reference_rows:
        summary["historical_same_frames"] = historical_comparison(
            rows, json.loads(args.reference_rows.read_text())
        )
    write_json(args.output_dir / "summary.json", summary)


def evaluate_parity(args, manifest: dict) -> None:
    rows = json.loads((args.output_dir / "rows.json").read_text())
    summary = json.loads((args.output_dir / "summary.json").read_text())
    metadata_check(summary["server_metadata"], args, allow_legacy_determinism=True)
    if summary["replay_manifest"] != manifest or summary["seeds"] != args.seeds:
        raise ValueError("Parity inputs differ from the completed server evaluation")
    root = args.model_root
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    import torch
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        diffusion_steps=1, device=args.device, text_device=args.text_device,
        task_window_mode="centered_uniform",
    )
    evaluator.model.num_inference_steps_progress = args.progress_diffusion_steps
    differences = []
    parity_episodes = summary.get("episodes", manifest["episodes"])[:args.parity_episodes]
    for episode_id in parity_episodes:
        episode = args.prepared_dir / "val" / "lift_pot" / f"episode{episode_id}"
        _, frames, _ = load_prepared_episode(episode)
        demo_path = Path(json.loads((episode / "task_paths.json").read_text())["same"][0])
        _, demo_frames, _ = load_prepared_episode(demo_path)
        instruction = (episode / "instruction.txt").read_text().strip()
        with np.load(args.replay_dir / f"episode{episode_id}.npz") as replay:
            for seed in args.seeds:
                for mode in ("raster", "rt"):
                    evaluator.set_task_video_frames(demo_frames)
                    selected = [row for row in rows if row["episode"] == episode_id
                                and row["seed"] == seed and row["mode"] == mode]
                    expected_frames = replay["sampled_frames"].tolist()
                    if [row["frame"] for row in selected] != expected_frames:
                        raise ValueError("Server result order does not match replay captures")
                    for row in selected:
                        request = input_request(replay, frames, row["frame"], mode, instruction, seed)
                        if args.deterministic:
                            torch.manual_seed(seed)
                            if torch.xpu.is_available():
                                torch.xpu.manual_seed_all(seed)
                        high, left, right = [
                            np.ascontiguousarray(request[key][..., ::-1]) for key in (
                                "observation.images.cam_high", "observation.images.cam_left_wrist",
                                "observation.images.cam_right_wrist",
                            )
                        ]
                        actual = evaluator.infer_real(
                            observations={VIEWS[0]: high, VIEWS[1]: np.concatenate((left, right), axis=1)},
                            joints=joints_dict(request["observation.state"]),
                            instruction=instruction, seed=seed,
                        )["action_raw"][:8]
                        expected = np.asarray(row["action"], dtype=np.float32)
                        differences.append({
                            "episode": episode_id, "frame": row["frame"], "seed": seed, "mode": mode,
                            "exact": bool(np.array_equal(actual, expected)),
                            "max_abs_difference": float(np.max(np.abs(actual - expected))),
                        })
                    logging.info("Checked offline parity episode%d seed=%d mode=%s", episode_id, seed, mode)
    if not differences:
        raise ValueError("No predictions available for parity comparison")
    parity = {
        "episodes": parity_episodes,
        "cases": len(differences), "exact_cases": sum(row["exact"] for row in differences),
        "max_abs_difference": max(row["max_abs_difference"] for row in differences),
        "all_exact": all(row["exact"] for row in differences), "details": differences,
    }
    write_json(args.output_dir / "parity.json", parity)
    if not parity["all_exact"]:
        raise RuntimeError(f"Server/offline outputs differ; see {args.output_dir / 'parity.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("server", "parity"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lingbot-root", type=Path, default=Path("/llm/zhuyong/vla/lingbot-vla"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--progress-diffusion-steps", type=int, default=10,
                        help="Expected deployed progress steps; used for offline parity")
    parser.add_argument("--parity-episodes", type=int, default=1,
                        help="Number of replay episodes to verify in the parity phase")
    parser.add_argument("--episodes", type=int, nargs="+", help="Replay episode subset for server phase")
    parser.add_argument("--deterministic", action="store_true",
                        help="Require a deterministic server and enable deterministic offline parity")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-qpos-difference", type=float, default=1e-4)
    parser.add_argument("--reference-rows", type=Path,
                        help="Optional historical Scheme B rows.json for matched-frame comparison")
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0
            or args.progress_diffusion_steps < 1
            or not np.isfinite(args.max_qpos_difference) or args.max_qpos_difference < 0):
        parser.error("Seeds must be distinct and nonnegative; qpos tolerance must be finite and nonnegative")
    manifest = json.loads((args.replay_dir / "manifest.json").read_text())
    if (Path(manifest["prepared_dir"]).resolve() != args.prepared_dir.resolve()
            or manifest["stride"] != 8 or manifest["camera_shader"] != "default"
            or manifest["camera_near"] != 0.02):
        raise ValueError("Replay manifest does not match the paired evaluation configuration")
    if not 1 <= args.parity_episodes <= len(manifest["episodes"]):
        parser.error("--parity-episodes must fit the replay episode count")
    if args.episodes is not None and (
        len(set(args.episodes)) != len(args.episodes)
        or not set(args.episodes).issubset(manifest["episodes"])
        or args.phase != "server"
    ):
        parser.error("--episodes must be a distinct replay subset and is only valid for the server phase")
    if args.phase == "parity":
        saved = json.loads((args.output_dir / "summary.json").read_text())
        if args.parity_episodes > len(saved.get("episodes", manifest["episodes"])):
            parser.error("--parity-episodes exceeds the number of evaluated episodes")
    if args.phase == "server":
        evaluate_server(args, manifest)
    else:
        evaluate_parity(args, manifest)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
