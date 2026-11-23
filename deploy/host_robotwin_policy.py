#!/usr/bin/env python3
"""WebSocket policy server for closed-loop RoboTwin evaluation."""
from __future__ import annotations

import argparse
import json
import logging
import os
import os.path as osp
import sys

import numpy as np


def _rgb(value, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be uint8 RGB [H,W,3], got {image.dtype} {image.shape}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty")
    return image


def _swap_red_blue(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image[..., ::-1])


class HostRobotwinPolicy:
    def __init__(self, evaluator, views: list[str], execute_steps: int = 24,
                 deterministic_seed: bool = False):
        if len(views) != 2:
            raise ValueError(f"RoboTwin policy requires exactly two model views, got {views}")
        max_action_len = int(getattr(evaluator, "max_action_len", 24))
        if type(execute_steps) is not int or not 1 <= execute_steps <= max_action_len:
            raise ValueError(
                f"execute_steps must be an integer in [1, {max_action_len}], got {execute_steps!r}"
            )
        self.evaluator = evaluator
        self.views = views
        self.execute_steps = execute_steps
        self.deterministic_seed = deterministic_seed
        mapping_path = osp.join(
            evaluator.joint_action_mapping_dir,
            f"{evaluator.dataset_name}_joint_action_mapping.json",
        )
        with open(mapping_path, encoding="utf-8") as mapping_file:
            mapping = json.load(mapping_file)
        if not mapping:
            raise ValueError(f"Joint-action mapping is empty: {mapping_path}")
        entry = next(iter(mapping.values()))
        norms = entry["norm_min_delta"]
        qpos_keys = ["left_arm", "left_gripper", "right_arm", "right_gripper"]
        if (
            evaluator._joint_keys != qpos_keys
            or entry["action_keys"] != qpos_keys
            or evaluator.use_6d_rotation
            or evaluator.use_relative_action
        ):
            raise ValueError(
                "RoboTwin requires absolute qpos joint/action keys "
                f"{qpos_keys}; end-effector/relative checkpoints cannot be executed as qpos."
            )
        self.joint_dims = [len(norms[key]["min"]) for key in evaluator._joint_keys]
        if self.joint_dims != [6, 1, 6, 1]:
            raise ValueError(
                f"RoboTwin requires qpos dimensions [6,1,6,1], got {self.joint_dims}"
            )
        self.ready = False

    def infer(self, request: dict) -> dict:
        if request.get("reset"):
            self._reset(request)
            return {"reset": True}

        if not self.ready:
            raise RuntimeError("Reset with a multi-camera demonstration before inference")
        try:
            # HDF5 demos were JPEG-encoded with OpenCV from RGB arrays; match that decoded order.
            high = _swap_red_blue(_rgb(request["observation.images.cam_high"], "head camera"))
            left = _swap_red_blue(_rgb(request["observation.images.cam_left_wrist"], "left wrist"))
            right = _swap_red_blue(_rgb(request["observation.images.cam_right_wrist"], "right wrist"))
            state = np.asarray(request["observation.state"], dtype=np.float32)
            instruction = request["task"]
        except KeyError as exc:
            raise ValueError(f"Missing RoboTwin observation field: {exc.args[0]}") from exc

        if state.shape != (14,):
            raise ValueError(f"RoboTwin qpos must have shape (14,), got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("RoboTwin qpos contains non-finite values")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("RoboTwin task instruction must be a non-empty string")
        seed = request.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed must be a nonnegative integer less than 2**63")

        wrist_pair = np.concatenate((left, right), axis=1)
        observations = {
            self.views[0]: high,
            self.views[1]: wrist_pair,
        }
        joints = {}
        offset = 0
        for key, width in zip(self.evaluator._joint_keys, self.joint_dims):
            values = state[offset:offset + width]
            joints[key] = values.tolist() if width > 1 else float(values[0])
            offset += width

        infer_options = {} if seed is None else {"seed": seed}
        if seed is not None and self.deterministic_seed:
            import torch

            torch.manual_seed(seed)
            if torch.xpu.is_available():
                torch.xpu.manual_seed_all(seed)
        result = self.evaluator.infer_real(
            observations=observations,
            joints=joints,
            instruction=instruction,
            **infer_options,
        )
        actions = np.asarray(result["action_raw"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 14:
            raise ValueError(
                f"Checkpoint must return [K, 14] qpos actions, got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("Checkpoint returned non-finite qpos actions")
        if len(actions) < self.execute_steps:
            raise ValueError(
                f"Checkpoint returned {len(actions)} actions, fewer than execute_steps="
                f"{self.execute_steps}"
            )
        return {"action": actions[:self.execute_steps]}

    def _reset(self, request: dict) -> None:
        self.ready = False
        self.evaluator.reset()
        demo_frames = request.get("demo_frames")
        if not isinstance(demo_frames, dict) or set(demo_frames) != {
            "head_camera", "left_camera", "right_camera",
        }:
            raise ValueError("demo_frames must contain head_camera, left_camera and right_camera")
        lengths = [len(demo_frames[camera]) for camera in demo_frames]
        if min(lengths) == 0 or len(set(lengths)) != 1:
            raise ValueError(f"Demonstration camera frame counts must match and be nonzero: {lengths}")
        head_frames, wrist_frames = [], []
        for high, left, right in zip(
            demo_frames["head_camera"], demo_frames["left_camera"], demo_frames["right_camera"],
        ):
            head_frames.append(_rgb(high, "demo head"))
            wrist_frames.append(np.concatenate(
                (_rgb(left, "demo left wrist"), _rgb(right, "demo right wrist")), axis=1,
            ))
        self.evaluator.set_task_video_frames(
            {self.views[0]: head_frames, self.views[1]: wrist_frames}
        )
        self.ready = True
        logging.info("Loaded multi-camera RoboTwin demo (%d frames)", len(head_frames))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--views", required=True, help="Two comma-separated model view names")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--diffusion-steps", type=int, default=20)
    parser.add_argument("--execute-steps", type=int, default=24,
                        help="Return only the first K actions before replanning (1..action horizon)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Enable deterministic PyTorch algorithms for seeded diagnostics")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text-device", help="Separate device for the text encoder, e.g. xpu:1")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.deterministic:
        import torch

        torch.use_deterministic_algorithms(True)
    lingbot_root = os.environ.get(
        "LINGBOT_VLA_ROOT", "/llm/zhuyong/vla/lingbot-vla"
    )
    if not osp.isdir(lingbot_root):
        raise FileNotFoundError(
            f"LingBot WebSocket protocol package not found: {lingbot_root}. "
            "Set LINGBOT_VLA_ROOT to its repository root."
        )
    sys.path.insert(0, lingbot_root)

    from deploy.websocket_policy_server import WebsocketPolicyServer

    project_root = osp.abspath(osp.join(osp.dirname(__file__), ".."))
    sys.path.insert(0, osp.join(project_root, "policy_training"))
    # The evaluator imports its sibling helpers (action_utils, action_viz) by bare name.
    sys.path.insert(0, osp.join(project_root, "policy_training", "eval", "real_openloop"))
    from eval.real_openloop.self_grounded_predictor_eval import SelfGroundedPredictorEval

    views = [view.strip() for view in args.views.split(",") if view.strip()]
    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=args.checkpoint_dir,
        dataset_name=args.dataset_name,
        views=views,
        checkpoint_step=args.checkpoint_step,
        diffusion_steps=args.diffusion_steps,
        device=args.device,
        text_device=args.text_device,
        use_task_video=True,
        use_task_description=True,
    )
    policy = HostRobotwinPolicy(
        evaluator, views, execute_steps=args.execute_steps, deterministic_seed=args.deterministic,
    )
    logging.info("HOST RoboTwin server listening on %s:%d", args.host, args.port)
    WebsocketPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        metadata={
            "policy": "HOST", "views": views, "action_dim": 14,
            "execute_steps": args.execute_steps,
            "checkpoint_dir": osp.abspath(args.checkpoint_dir),
            "checkpoint_step": args.checkpoint_step,
            "dataset_name": args.dataset_name,
            "diffusion_steps": args.diffusion_steps,
            "task_window_mode": evaluator.task_window_mode,
            "progress_diffusion_steps": (
                evaluator.model.num_inference_steps_progress or args.diffusion_steps
            ),
            "deterministic": args.deterministic,
        },
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()
