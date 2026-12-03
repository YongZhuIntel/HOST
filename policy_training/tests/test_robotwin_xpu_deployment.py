import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "policy_training/scripts"))
sys.path.insert(0, str(ROOT / "policy_training/eval/real_openloop"))

from host_robotwin_policy import HostRobotwinPolicy
import download_robotwin_xpu_data as downloader
from validate_robotwin_xpu import build_config, load_released_weights
from prepare_robotwin_xpu_data import dtw_progress, resample_indices
from self_grounded_prediction.models.wan22.self_grounded_predictor import SelfGroundedPredictor
from self_grounded_predictor_eval import SelfGroundedPredictorEval
from self_grounded_prediction.trainer import Wan22Trainer
from self_grounded_prediction.utils.stage1_checkpoint import (
    file_sha256, load_trainable_checkpoint, save_trainable_checkpoint,
    trainable_names, verify_frozen_base,
)
from train_robotwin_xpu_stage1 import (
    build_optimizer,
    build_resume_data_transition,
    dump_spike_case,
    initialize_qpos_encoder,
    resolve_action_sampling_shift_transition,
    resolve_feedback_policy,
    resolve_resume_data_change,
)
from replay_robotwin_xpu_spike import LORA_GROUPS, lora_group, replay_attention_fp32
from evaluate_robotwin_xpu_video import score_chunk
from evaluate_robotwin_xpu_scheme_b import summarize_validation
from evaluate_robotwin_xpu_expert_replay import (
    demo_request, historical_comparison, input_request, metadata_check, paired_summary,
    summarize as summarize_replay,
)
from evaluate_robotwin_xpu_instructions import paired_inference, summarize as summarize_instructions
from evaluate_robotwin_xpu_execution import expert_targets, instrument_topp, policy_inference_seed
from summarize_robotwin_xpu_paired_rollouts import summarize as summarize_paired_rollouts
from diagnose_robotwin_xpu_gripper_position import open_grippers, perturb_tcp
from analyze_robotwin_xpu_gripper_targets import first_crossing
from evaluate_robotwin_xpu_late_recovery import ClosureTooFar, check_closure, physical_gripper_values
from diagnose_robotwin_xpu_gripper_dtw import load_progress, oracle_pair
from diagnose_robotwin_xpu_sampling_confirmation import target_pair
from robotwin_motion_diagnostics import action_diagnostic
from prepare_robotwin_xpu_data import (
    DELTA_KEYS, qpos_delta_horizon_rms_fields, qpos_delta_norm_fields,
)
from action_utils import (
    add_qpos_reference,
    denormalize_action,
    load_action_norm_bounds,
    load_action_norm_bounds_by_horizon,
    qpos_delta_columns,
)
from self_grounded_prediction.datasets.custom.joint_action_mapping_norms import (
    build_horizon_norm_bounds,
    build_norm_vectors,
)
from self_grounded_prediction.datasets.custom.mydatasets import CustomDataset
from self_grounded_prediction.models.wan22.lora import LORA_EXPERTS, BlockLoRA, DEFAULT_TARGETS
from self_grounded_prediction.models.wan22.wan_video_dit import CrossAttention, DiTBlock
from self_grounded_prediction.models.wan22.mot import MoT
from self_grounded_prediction.runtime import create_self_grounded_predictor
from evaluate_robotwin_xpu_openloop import chunk_metrics, joints_dict, summarize


class RobotwinDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.keys = ["left_arm", "left_gripper", "right_arm", "right_gripper"]
        mapping = {"episode": {
            "action_keys": self.keys,
            "norm_min_delta": {
                key: {"min": [0] * width}
                for key, width in zip(self.keys, [6, 1, 6, 1])
            },
        }}
        (self.root / "robotwin_joint_action_mapping.json").write_text(json.dumps(mapping))
        self.evaluator = SimpleNamespace(
            joint_action_mapping_dir=str(self.root),
            dataset_name="robotwin",
            _joint_keys=self.keys,
            use_6d_rotation=False,
            use_relative_action=False,
            max_action_len=24,
            reset=lambda: None,
            set_task_video_frames=self.set_frames,
            infer_real=self.infer_real,
        )
        self.image = np.zeros((4, 4, 3), dtype=np.uint8)
        self.request = {
            "observation.images.cam_high": self.image,
            "observation.images.cam_left_wrist": self.image,
            "observation.images.cam_right_wrist": self.image,
            "observation.state": np.arange(14, dtype=np.float32),
            "task": "Click the bell.",
        }

    def set_frames(self, frames):
        self.frames = frames

    def infer_real(self, **kwargs):
        self.inputs = kwargs
        return {"action_raw": np.zeros((24, 14), dtype=np.float32)}

    def policy(self):
        policy = HostRobotwinPolicy(self.evaluator, ["head", "wrist"])
        policy.infer({"reset": True, "demo_frames": {
            camera: [self.image.copy()] for camera in (
                "head_camera", "left_camera", "right_camera",
            )
        }})
        return policy

    def test_reset_preserves_head_and_concatenates_wrists(self):
        policy = self.policy()
        self.assertTrue(policy.ready)
        self.assertEqual(self.frames["head"][0].shape, (4, 4, 3))
        self.assertEqual(self.frames["wrist"][0].shape, (4, 8, 3))

    def test_inference_preserves_qpos_field_order(self):
        response = self.policy().infer(self.request)
        self.assertEqual(response["action"].shape, (24, 14))
        joints = self.inputs["joints"]
        self.assertEqual(joints["left_arm"], list(range(6)))
        self.assertEqual(joints["left_gripper"], 6)
        self.assertEqual(joints["right_arm"], list(range(7, 13)))
        self.assertEqual(joints["right_gripper"], 13)

    def test_inference_swaps_live_red_blue_channels_to_match_demo_frames(self):
        image = np.empty((4, 4, 3), dtype=np.uint8)
        image[:] = [11, 22, 33]
        request = {
            **self.request,
            "observation.images.cam_high": image,
            "observation.images.cam_left_wrist": image,
            "observation.images.cam_right_wrist": image,
        }
        policy = self.policy()
        policy.infer(request)

        observations = self.inputs["observations"]
        np.testing.assert_array_equal(observations["head"][0, 0], [33, 22, 11])
        np.testing.assert_array_equal(observations["wrist"][0, 0], [33, 22, 11])
        np.testing.assert_array_equal(observations["wrist"][0, 4], [33, 22, 11])
        np.testing.assert_array_equal(self.frames["head"][0], self.image)

    def test_inference_optional_seed_is_validated_and_forwarded(self):
        policy = self.policy()
        policy.infer({**self.request, "seed": 42})
        self.assertEqual(self.inputs["seed"], 42)
        policy.infer(self.request)
        self.assertNotIn("seed", self.inputs)
        for value in (-1, 2**63, 1.5, True, "42"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "seed"):
                policy.infer({**self.request, "seed": value})

    def test_deterministic_policy_resets_global_rng_only_for_seeded_requests(self):
        policy = HostRobotwinPolicy(self.evaluator, ["head", "wrist"], deterministic_seed=True)
        policy.infer({"reset": True, "demo_frames": {
            camera: [self.image.copy()] for camera in ("head_camera", "left_camera", "right_camera")
        }})
        with patch("torch.manual_seed") as manual_seed, patch("torch.xpu.is_available", return_value=False):
            policy.infer(self.request)
            manual_seed.assert_not_called()
            policy.infer({**self.request, "seed": 42})
            manual_seed.assert_called_once_with(42)

    def test_legacy_parity_metadata_does_not_claim_determinism(self):
        args = SimpleNamespace(checkpoint_dir=self.root, progress_diffusion_steps=10, deterministic=False)
        metadata = {
            "policy": "HOST", "views": ["head_camera", "wrist_camera"], "action_dim": 14,
            "execute_steps": 8, "checkpoint_dir": str(self.root.resolve()), "checkpoint_step": None,
            "dataset_name": "robotwin_aloha_joint", "diffusion_steps": 1,
            "progress_diffusion_steps": 10, "task_window_mode": "centered_uniform",
        }
        with self.assertRaisesRegex(ValueError, "deterministic"):
            metadata_check(metadata, args)
        with self.assertLogs(level="WARNING"):
            metadata_check(metadata, args, allow_legacy_determinism=True)
        args.deterministic = True
        with self.assertRaisesRegex(ValueError, "deterministic"):
            metadata_check(metadata, args, allow_legacy_determinism=True)

    def test_instruction_comparison_uses_same_window_and_preserves_baseline_progress(self):
        class FakeEvaluator:
            predicted_task_frame_idx = 12

            def infer_real(self, *, observations, joints, instruction, seed):
                initial = self.predicted_task_frame_idx
                self.predicted_task_frame_idx = initial + (1 if instruction == "training" else 10)
                return {"video_indices": [initial], "action_raw": np.zeros((24, 14))}

        evaluator = FakeEvaluator()
        _, comparisons, windows = paired_inference(
            evaluator, {}, {}, 0, "training", {"unseen_0": "unseen", "seen_0": "seen"},
        )
        self.assertEqual(windows, [12])
        self.assertEqual(set(comparisons), {"unseen_0", "seen_0"})
        self.assertEqual(evaluator.predicted_task_frame_idx, 13)

    def test_instruction_summary_aggregates_only_unseen_labels(self):
        def row(label, error):
            return {
                "label": label, "motion_group": "static", "training_mae": 0.1,
                "comparison_mae": error, "action_difference": 0.02,
                "training_offset": 0.03, "comparison_offset": 0.04,
            }
        summary = summarize_instructions([row("unseen_0", 0.2), row("unseen_1", 0.1), row("seen_0", 0.5)])
        self.assertEqual(summary["unseen_all"]["static"]["count"], 2)
        self.assertAlmostEqual(summary["unseen_all"]["static"]["mae_difference"], 0.05)

    def test_execution_diagnostic_records_topp_fallbacks_without_suppressing_errors(self):
        def empty(*args, **kwargs):
            return (None, np.empty((0, 6)))

        def fail(*args, **kwargs):
            raise RuntimeError("planning failed")

        task = SimpleNamespace(
            take_action_cnt=3,
            robot=SimpleNamespace(
                left_mplib_planner=SimpleNamespace(TOPP=empty),
                right_mplib_planner=SimpleNamespace(TOPP=fail),
            ),
        )
        events = []
        instrument_topp(task, events)
        path = np.array([[0.0] * 6, [0.1] * 6])
        task.robot.left_mplib_planner.TOPP(path)
        with self.assertRaisesRegex(RuntimeError, "planning failed"):
            task.robot.right_mplib_planner.TOPP(path)
        self.assertEqual([event["side"] for event in events], ["left", "right"])
        self.assertEqual([event["step"] for event in events], [3, 3])
        self.assertAlmostEqual(events[0]["path_max_delta"], 0.1)

    def test_execution_policy_seeds_are_paired_per_repeat_episode_and_chunk(self):
        seed = policy_inference_seed(0, 2, 0)
        self.assertEqual(seed, policy_inference_seed(0, 2, 0))
        self.assertEqual(len({seed, policy_inference_seed(1, 2, 0),
                              policy_inference_seed(0, 3, 0), policy_inference_seed(0, 2, 1)}), 4)
        self.assertTrue(0 <= seed < 2**63)
        with self.assertRaises(ValueError):
            policy_inference_seed(-1, 2, 0)

    def test_gripper_position_perturbation_checks_actual_tcp(self):
        class Entity:
            def __init__(self):
                self.joints = [object() for _ in range(6)]
                self.position = np.zeros(6)

            def get_active_joints(self):
                return self.joints

            def get_qpos(self):
                return self.position.copy()

            def set_qpos(self, value):
                self.position = value.copy()

        entity = Entity()
        robot = SimpleNamespace(left_entity=entity, left_arm_joints=entity.joints,
                                get_left_tcp_pose=lambda: [*entity.position[:3], 1, 0, 0, 0])
        delta, error, angle, _, _ = perturb_tcp(SimpleNamespace(robot=robot), "left", 9)
        self.assertAlmostEqual(delta[0], -0.09, places=4)
        self.assertLess(error, 0.002)
        self.assertLess(angle, 5)
        entity.position[:] = 0
        delta, error, _, _, _ = perturb_tcp(SimpleNamespace(robot=robot), "left", 9, "backward_y")
        self.assertAlmostEqual(delta[1], -0.09, places=4)
        self.assertLess(error, 0.002)
        robot.get_left_tcp_pose = lambda: [0, 0, 0, 1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "IK error"):
            perturb_tcp(SimpleNamespace(robot=robot), "left", 9)

    def test_gripper_counterfactual_changes_physical_and_observed_state(self):
        class Joint:
            def set_drive_target(self, value):
                self.target = value

        class Entity:
            def __init__(self):
                self.joints = [Joint(), Joint()]
                self.position = np.zeros(2)

            def get_active_joints(self):
                return self.joints

            def get_qpos(self):
                return self.position.copy()

            def set_qpos(self, value):
                self.position = value.copy()

        entity = Entity()
        robot = SimpleNamespace(left_entity=entity, left_gripper_scale=[0.0, 2.0],
                                right_gripper_scale=[1.0, 3.0],
                                left_gripper=[(entity.joints[0], 1, 0)],
                                right_gripper=[(entity.joints[1], -1, 0.25)])
        open_grippers(robot, 0.5)
        np.testing.assert_allclose(entity.position, [1.0, -1.75])
        self.assertEqual([joint.target for joint in entity.joints], [1.0, -1.75])
        self.assertEqual((robot.left_gripper_val, robot.right_gripper_val), (0.5, 0.5))

    def test_closure_crossing_excludes_already_closed_inputs(self):
        self.assertIsNone(first_crossing(0.0, [0.0, 0.08]))
        self.assertEqual(first_crossing(0.1, [0.09]), 0)
        self.assertIsNone(first_crossing(0.5, [0.1, 0.2]))
        self.assertEqual(first_crossing(0.5, [0.3, 0.1, 0.09]), 2)

    def test_recovery_closure_requires_both_hands_within_one_cm(self):
        check_closure(0.5, 0.5, [0.2, 0.2])
        check_closure(0.5, 0.4, [0.009, 0.009])
        with self.assertRaises(ClosureTooFar):
            check_closure(0.5, 0.49, [0.009, 0.01])

    def test_recovery_checks_physical_not_commanded_gripper(self):
        joint = object()
        entity = SimpleNamespace(get_qpos=lambda: np.array([0.3]), get_active_joints=lambda: [joint])
        robot = SimpleNamespace(left_entity=entity, right_entity=entity,
                                left_gripper=[(joint, 1, 0)], right_gripper=[(joint, 1, 0)],
                                left_gripper_scale=[0.1, 0.5], right_gripper_scale=[0.1, 0.5],
                                left_gripper_val=0.9, right_gripper_val=0.9)
        np.testing.assert_allclose(physical_gripper_values(robot), [0.5, 0.5])

    def test_short_demo_uses_same_window_for_gripper_progress_comparison(self):
        windows = []
        for pointer in (56, 66, 75, 84):
            start, step = SelfGroundedPredictorEval._frame_to_window_center_impl(
                SimpleNamespace(action_frames=24), pointer, 85, 6)
            keyframes = [min(start + i * step, 84) for i in range(6)]
            windows.append(SelfGroundedPredictorEval._downsample_segments_to_vae_indices(
                keyframes, 24, 6, 85))
        self.assertTrue(all(window == windows[0] for window in windows))
        self.assertEqual(windows[0], [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60,
                                      66, 72, 75, 78, 81, 84, 84, 84, 84, 84])

    def test_gripper_dtw_oracle_pair_and_metadata_validation(self):
        path = self.root / "info_dtw.json"
        path.write_text(json.dumps({"ref_path": "reference", "aligned_progress": {"0": 0.0, "1": 0.5, "2": 1.0}}))
        reference, progress = load_progress(path)
        self.assertEqual(reference, "reference")
        self.assertEqual(oracle_pair(progress, 1, 24), [0.5, 1.0])
        path.write_text(json.dumps({"ref_path": "reference", "aligned_progress": {"0": 0.5, "1": 0.2}}))
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            load_progress(path)

    def test_paired_rollout_summary_rejects_bad_seed_and_truncated_failure(self):
        checkpoints = {name: self.root / name for name in ("control", "recovery")}
        for branch in checkpoints:
            directory = self.root / branch / "repeat0/episode2"
            directory.mkdir(parents=True)
            row = {
                "episode": 2, "seed": 123, "policy_repeat_seed": 0, "instruction": "lift",
                "model_id": 0, "source_indices": [0, 1], "step_limit": 400,
                "initial": {"qpos": [0], "physical_arm_qpos": [0], "pot_pose": [0]},
                "success": branch == "recovery", "actions_executed": 400,
                "approach_metrics": {}, "topp_events": [],
            }
            summary = {
                "episodes": [row], "mode": "model", "policy_repeat_seed": 0,
                "policy_seed_scheme": "sha256 robotwin-policy-v1 repeat:episode:chunk",
                "server_metadata": {"deterministic": True, "checkpoint_dir": str(checkpoints[branch]),
                                    "execute_steps": 8, "diffusion_steps": 1},
            }
            (directory / "summary.json").write_text(json.dumps(summary))
            detail = {**row, "chunks": [{"policy_seed": policy_inference_seed(0, 2, 0)}]}
            (directory / "episode2.json").write_text(json.dumps(detail))
        result = summarize_paired_rollouts(self.root, checkpoints, [2], [0], {2})
        self.assertEqual(result["groups"]["all"]["discordant"]["recovery_only"], 1)
        path = self.root / "control/repeat0/episode2/episode2.json"
        detail = json.loads(path.read_text())
        detail["chunks"][0]["policy_seed"] += 1
        path.write_text(json.dumps(detail))
        with self.assertRaisesRegex(ValueError, "seeded inference"):
            summarize_paired_rollouts(self.root, checkpoints, [2], [0], {2})
        detail["chunks"][0]["policy_seed"] -= 1
        path.write_text(json.dumps(detail))
        path = self.root / "control/repeat0/episode2/summary.json"
        summary = json.loads(path.read_text())
        summary["episodes"][0]["actions_executed"] = 8
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "rollout metadata"):
            summarize_paired_rollouts(self.root, checkpoints, [2], [0], {2})

    def test_execution_diagnostic_reads_exact_prepared_resampling_indices(self):
        member = "aloha-agilex_clean_50/data/episode0.hdf5"
        (self.root / "source.json").write_text(json.dumps({
            "member": member, "source_fps": 30, "target_fps": 24, "source_indices": [0, 1, 3],
        }))
        buffer = BytesIO()
        with h5py.File(buffer, "w") as data:
            data["joint_action/vector"] = np.arange(70, dtype=np.float32).reshape(5, 14)
        archive = SimpleNamespace(read=lambda name: buffer.getvalue() if name == member else None)
        targets, indices = expert_targets(archive, self.root, 0)
        np.testing.assert_array_equal(indices, [0, 1, 3])
        np.testing.assert_array_equal(targets[:, 0], [0, 14, 42])

    def test_replay_requests_match_training_channel_order_without_changing_demo(self):
        image = np.full((2, 2, 3), [10, 20, 30], dtype=np.uint8)
        wrist = np.concatenate((image, image), axis=1)
        frames = {"head_camera": [image], "wrist_camera": [wrist]}
        demo = demo_request(frames)["demo_frames"]
        np.testing.assert_array_equal(demo["head_camera"][0], image)
        np.testing.assert_array_equal(demo["left_camera"][0], image)
        np.testing.assert_array_equal(demo["right_camera"][0], image)
        replay = {
            "qpos": np.zeros((1, 14), dtype=np.float32),
            "sampled_frames": np.array([0]),
            **{camera: np.asarray([image]) for camera in demo},
        }
        raster = input_request(replay, frames, 0, "raster", "task", 7)
        rt = input_request(replay, frames, 0, "rt", "task", 7)
        for field in ("observation.images.cam_high", "observation.images.cam_left_wrist",
                      "observation.images.cam_right_wrist"):
            np.testing.assert_array_equal(raster[field][0, 0], [10, 20, 30])
            np.testing.assert_array_equal(rt[field][0, 0], [30, 20, 10])

    def test_replay_summary_reports_group_ratio_of_mean_errors(self):
        rows = [
            {"mode": "raster", "motion_group": "large", "mae_model": model,
             "mae_hold": hold, "predicted_offset": 0.1, "gripper_mae_model": 0.0}
            for model, hold in ((0.1, 0.2), (0.3, 0.4))
        ]
        result = summarize_replay(rows)
        self.assertAlmostEqual(result["raster"]["large"]["model_hold_ratio"], 2 / 3)
        self.assertEqual(result["rt"]["large"]["count"], 0)

    def test_replay_summary_checks_and_scores_paired_cases(self):
        row = {"episode": 45, "seed": 0, "frame": 8, "motion_group": "large"}
        rows = [{**row, "mode": "raster", "mae_model": 0.3},
                {**row, "mode": "rt", "mae_model": 0.2}]
        result = paired_summary(rows)
        self.assertAlmostEqual(result["large"]["mean_raster_minus_rt_mae"], 0.1)
        self.assertEqual(result["large"]["fraction_raster_worse"], 1)
        with self.assertRaisesRegex(ValueError, "same paired cases"):
            paired_summary(rows[:1])

    def test_replay_historical_comparison_matches_episode_demo_and_frame(self):
        prediction = np.full((24, 14), 0.1, dtype=np.float32)
        history = [{
            "episode": "/data/lift_pot/episode45", "demo_episode": "/data/lift_pot/episode46",
            "seed": 0, "free": {"chunks": [{
                "frame": 0, "motion_group": "static", "reference_qpos": [0.0] * 14,
                "current_expert": np.zeros((24, 14)).tolist(), "prediction": prediction.tolist(),
            }]},
        }]
        rows = [{
            "episode": 45, "seed": 0, "frame": 0, "mode": "rt",
            "demo": "/data/lift_pot/episode46", "motion_group": "static",
            "mae_hold": 0.0, "mae_model": 0.2, "predicted_offset": 0.2,
        }]
        group = historical_comparison(rows, history)["groups"]["static"]
        self.assertEqual(group["count"], 1)
        self.assertAlmostEqual(group["historical_mae"], 0.1)
        self.assertAlmostEqual(group["deployment_rt_mae"], 0.2)

    def test_execute_steps_returns_prefix_and_default_keeps_full_chunk(self):
        actions = np.arange(24 * 14, dtype=np.float32).reshape(24, 14)
        self.evaluator.infer_real = lambda **kwargs: {"action_raw": actions}
        policy = HostRobotwinPolicy(self.evaluator, ["head", "wrist"], execute_steps=8)
        policy.infer({"reset": True, "demo_frames": {
            camera: [self.image.copy()] for camera in (
                "head_camera", "left_camera", "right_camera",
            )
        }})
        response = policy.infer(self.request)
        self.assertEqual(response["action"].shape, (8, 14))
        np.testing.assert_array_equal(response["action"], actions[:8])

        full_chunk = self.policy().infer(self.request)
        self.assertEqual(full_chunk["action"].shape, (24, 14))
        np.testing.assert_array_equal(full_chunk["action"], actions)

    def test_execute_steps_must_fit_action_horizon(self):
        for value in (0, 25, 8.0, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "execute_steps"):
                HostRobotwinPolicy(self.evaluator, ["head", "wrist"], execute_steps=value)

    def test_execute_steps_rejects_short_inference_chunk(self):
        self.evaluator.infer_real = lambda **kwargs: {
            "action_raw": np.zeros((7, 14), dtype=np.float32)
        }
        policy = HostRobotwinPolicy(self.evaluator, ["head", "wrist"], execute_steps=8)
        policy.infer({"reset": True, "demo_frames": {
            camera: [self.image.copy()] for camera in (
                "head_camera", "left_camera", "right_camera",
            )
        }})
        with self.assertRaisesRegex(ValueError, "fewer than execute_steps"):
            policy.infer(self.request)

    def test_rejects_end_effector_checkpoint(self):
        self.evaluator.use_6d_rotation = True
        with self.assertRaisesRegex(ValueError, "end-effector"):
            HostRobotwinPolicy(self.evaluator, ["head", "wrist"])

    def test_requires_reset(self):
        policy = HostRobotwinPolicy(self.evaluator, ["head", "wrist"])
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            policy.infer(self.request)

    def test_failed_reset_invalidates_previous_demo(self):
        policy = self.policy()
        with self.assertRaises(ValueError):
            policy.infer({"reset": True, "demo_frames": {}})
        self.assertFalse(policy.ready)

    def test_rejects_nonfinite_qpos(self):
        self.request["observation.state"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.policy().infer(self.request)

    def test_rejects_non_rgb_image(self):
        self.request["observation.images.cam_high"] = self.image.astype(np.float32)
        with self.assertRaisesRegex(ValueError, "uint8 RGB"):
            self.policy().infer(self.request)

    def test_rejects_empty_action_chunk(self):
        policy = self.policy()
        self.evaluator.infer_real = lambda **kwargs: {"action_raw": np.empty((0, 14))}
        with self.assertRaisesRegex(ValueError, "qpos actions"):
            policy.infer(self.request)

    def test_config_uses_training_task_headwise_gates_and_local_assets(self):
        hub = self.root / ".cache/torch/hub"
        (hub / "facebookresearch_dinov2_main").mkdir(parents=True)
        (hub / "checkpoints").mkdir()
        (hub / "checkpoints/dinov2_vitb14_pretrain.pth").touch()
        siglip = (
            self.root / ".cache/huggingface/hub"
            / "models--timm--vit_so400m_patch14_siglip_224.v2_webli/snapshots/test"
        )
        siglip.mkdir(parents=True)
        (siglip / "model.safetensors").touch()
        cfg = build_config(self.root, 10)
        for expert in (cfg.model.video_dit_config, cfg.model.action_dit_config):
            self.assertEqual(expert.attn_gate_mode, "headwise")
            self.assertEqual(expert.task_video_cross_attn_gate_mode, "headwise")
        self.assertEqual(cfg.model.proprio_dim, 20)
        self.assertEqual(cfg.model.action_dit_config.action_dim, 22)
        self.assertTrue(cfg.model.skip_dit_load_from_pretrain)
        self.assertFalse(cfg.model.load_text_encoder)

    def test_checkpoint_loading_is_strict(self):
        names = ["mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder"]
        model = SimpleNamespace(**{name: torch.nn.Linear(2, 2) for name in names})
        payload = {name: getattr(model, name).state_dict() for name in names}
        checkpoint = self.root / "model.pt"
        torch.save(payload, checkpoint)
        self.assertEqual(load_released_weights(model, checkpoint), dict.fromkeys(names, 2))
        del payload["mot"]["bias"]
        torch.save(payload, checkpoint)
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            load_released_weights(model, checkpoint)

    def test_trainable_checkpoint_restores_weights_and_rejects_bad_base(self):
        names = ["mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder"]
        model = torch.nn.Module()
        for name in names:
            setattr(model, name, torch.nn.Linear(2, 2))
        model.visual_encoder.requires_grad_(False)
        base = self.root / "base.pt"
        torch.save({name: getattr(model, name).state_dict() for name in names}, base)
        original = self.root / "original.pt"
        with torch.no_grad():
            model.mot.weight.add_(1)
        torch.save({name: getattr(model, name).state_dict() for name in names}, original)
        verify_frozen_base(model, original, base)
        checkpoint = self.root / "delta.pt"
        save_trainable_checkpoint(model, checkpoint, 12, base, file_sha256(base))
        expected = trainable_names(model)
        with torch.no_grad():
            model.mot.weight.zero_()
            model.visual_encoder.weight.zero_()
        payload = load_trainable_checkpoint(model, checkpoint, expected_names=expected)
        self.assertEqual(payload["step"], 12)
        restored = torch.load(original, weights_only=True)
        for name in names:
            for key, tensor in getattr(model, name).state_dict().items():
                torch.testing.assert_close(tensor, restored[name][key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "freeze policy"):
            load_trainable_checkpoint(model, checkpoint, expected_names={})
        with base.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "hash differs"):
            load_trainable_checkpoint(model, checkpoint, expected_names=expected)

    def test_trainable_checkpoint_rejects_changed_frozen_weights(self):
        names = ["mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder"]
        model = torch.nn.Module()
        for name in names:
            setattr(model, name, torch.nn.Linear(2, 2))
        model.visual_encoder.requires_grad_(False)
        base, source = self.root / "base.pt", self.root / "source.pt"
        torch.save({name: getattr(model, name).state_dict() for name in names}, base)
        with torch.no_grad():
            model.visual_encoder.weight.add_(1)
        torch.save({name: getattr(model, name).state_dict() for name in names}, source)
        with self.assertRaisesRegex(ValueError, "Frozen checkpoint tensor differs"):
            verify_frozen_base(model, source, base)

    def test_download_archive_integrity(self):
        data = b"test archive content"
        path = self.root / "archive.zip"
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        downloader.verify_archive(path, len(data), digest)
        with self.assertRaisesRegex(ValueError, "Incorrect archive size"):
            downloader.verify_archive(path, len(data) + 1, digest)
        path.write_bytes(b"x" * len(data))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            downloader.verify_archive(path, len(data), digest)

    def test_download_dry_run_does_not_create_output_or_include_heldout_task(self):
        output = self.root / "not_created"
        with patch.object(sys, "argv", ["download", "--dry-run", "--output-dir", str(output)]):
            downloader.main()
        self.assertFalse(output.exists())
        self.assertNotIn("click_bell", downloader.TRAIN_TASKS)
        self.assertEqual(len(downloader.TRAIN_TASKS), 4)

    def test_masked_action_loss_ignores_padding_and_preserves_auxiliary_channels(self):
        prediction = torch.ones(2, 3, 22, requires_grad=True)
        mask = torch.tensor([[True] * 14 + [False] * 6 + [True] * 2] * 2)
        with torch.no_grad():
            prediction[:, :, 14:20] = 1000
        loss = SelfGroundedPredictor._action_loss_per_token(prediction, torch.zeros_like(prediction), mask)
        torch.testing.assert_close(loss, torch.ones(2, 3))
        loss.sum().backward()
        self.assertEqual(torch.count_nonzero(prediction.grad[:, :, 14:20]), 0)
        self.assertTrue(torch.all(prediction.grad[:, :, :14] != 0))
        self.assertTrue(torch.all(prediction.grad[:, :, -2:] != 0))

    def test_unmasked_action_loss_preserves_original_mean(self):
        prediction, target = torch.randn(2, 3, 22), torch.randn(2, 3, 22)
        actual = SelfGroundedPredictor._action_loss_per_token(prediction, target)
        torch.testing.assert_close(actual, (prediction - target).square().mean(dim=-1))

    def test_invalid_dimension_masks_fail_explicitly(self):
        prediction = torch.zeros(2, 3, 22)
        for mask in (torch.zeros(2, 22, dtype=torch.bool), torch.ones(22, dtype=torch.bool),
                     torch.ones(2, 22)):
            with self.subTest(shape=mask.shape, dtype=mask.dtype):
                with self.assertRaisesRegex(ValueError, "action_dim_mask"):
                    SelfGroundedPredictor._action_loss_per_token(prediction, prediction, mask)

    def test_inference_proprio_padding_is_opt_in_and_zero_after_normalization(self):
        from omegaconf import OmegaConf
        evaluator = SimpleNamespace(
            j_nm=np.zeros(14, dtype=np.float32), j_nd=np.ones(14, dtype=np.float32),
            _joint_keys=self.keys, use_6d_rotation=False, proprio_dim=20,
            config=OmegaConf.create({"data": {"train": {}}}),
        )
        joints = dict(zip(self.keys, [[0.5] * 6, 0.5, [0.5] * 6, 0.5]))
        unpadded = SelfGroundedPredictorEval._normalize_joints(evaluator, joints)
        self.assertEqual(unpadded.shape, (1, 14))
        evaluator.config.data.train.pad_to_model_dims = True
        padded = SelfGroundedPredictorEval._normalize_joints(evaluator, joints)
        self.assertEqual(padded.shape, (1, 20))
        torch.testing.assert_close(padded[:, :14], unpadded)
        self.assertEqual(torch.count_nonzero(padded[:, 14:]), 0)
        evaluator.proprio_dim = 10
        with self.assertRaisesRegex(ValueError, "larger"):
            SelfGroundedPredictorEval._normalize_joints(evaluator, joints)

    def test_dtw_progress_is_nonlinear_when_episode_timing_differs(self):
        reference = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        query = np.array([0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0])
        cost = (query[:, None] - reference[None, :]) ** 2
        progress = dtw_progress(cost)
        np.testing.assert_allclose(progress, query)
        self.assertTrue(np.all(np.diff(progress) >= 0))
        self.assertFalse(np.allclose(progress, np.linspace(0, 1, len(query))))

    def test_resampling_is_explicit_and_never_upsamples(self):
        indices = resample_indices(31, 30, 24)
        self.assertEqual(len(indices), 25)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 30)
        self.assertTrue(np.all(np.diff(indices) > 0))
        for count, source, target in ((1, 30, 24), (10, 24, 30), (10, 30, 0)):
            with self.assertRaises(ValueError):
                resample_indices(count, source, target)

    def test_existing_stage1_policy_freezes_only_the_intended_modules(self):
        model = torch.nn.Module()
        model.dit = torch.nn.Module()
        model.dit.mixtures = torch.nn.ModuleDict({
            "video": torch.nn.Linear(2, 2),
            "action": torch.nn.ModuleDict({
                "blocks": torch.nn.ModuleList([torch.nn.Linear(2, 2)]),
                "action_encoder": torch.nn.Linear(2, 2),
                "head": torch.nn.Linear(2, 2),
            }),
        })
        model.proprio_encoder = torch.nn.Linear(2, 2)
        model.progress_encoder = torch.nn.Linear(2, 2)
        model.progress_decoder = torch.nn.Linear(2, 2)
        model.visual_encoder = torch.nn.Linear(2, 2)
        model.vae = torch.nn.Linear(2, 2)
        Wan22Trainer._apply_stage_train_mode(model, 1)
        for name, parameter in model.named_parameters():
            frozen = name.startswith((
                "dit.mixtures.video.", "dit.mixtures.action.blocks.", "visual_encoder.", "vae.",
            ))
            self.assertEqual(parameter.requires_grad, not frozen, name)
        self.assertFalse(model.visual_encoder.training)
        self.assertTrue(model.dit.training)
        Wan22Trainer._apply_stage_train_mode(model, 2)
        self.assertTrue(model.dit.mixtures["action"]["blocks"][0].weight.requires_grad)
        self.assertFalse(model.dit.mixtures["video"].weight.requires_grad)
        Wan22Trainer._apply_stage_train_mode(model, 3)
        self.assertTrue(model.dit.mixtures["video"].weight.requires_grad)
        self.assertTrue(model.visual_encoder.weight.requires_grad)
        self.assertFalse(model.vae.weight.requires_grad)

    def test_invalid_training_stage_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown unfreeze stage"):
            Wan22Trainer._apply_stage_train_mode(torch.nn.Linear(2, 2), 0)

    def test_neutral_qpos_encoder_preserves_bias_and_learns_from_real_state(self):
        encoder = torch.nn.Linear(20, 4096)
        model = SimpleNamespace(proprio_encoder=encoder)
        bias = encoder.bias.detach().clone()
        initialize_qpos_encoder(model, "neutral", resuming=False)
        self.assertEqual(torch.count_nonzero(encoder.weight), 0)
        torch.testing.assert_close(encoder.bias, bias)
        state = torch.cat([torch.ones(1, 14), torch.zeros(1, 6)], dim=-1)
        output = encoder(state)
        torch.testing.assert_close(output[0], bias)
        output.sum().backward()
        self.assertTrue(torch.all(encoder.weight.grad[:, :14] != 0))
        self.assertEqual(torch.count_nonzero(encoder.weight.grad[:, 14:]), 0)
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-5)
        optimizer.step()
        self.assertTrue(torch.any(encoder.weight[:, :14] != 0))
        self.assertFalse(torch.equal(encoder(state), encoder(torch.zeros_like(state))))

    def test_resuming_never_reinitializes_qpos_weights(self):
        model = SimpleNamespace(proprio_encoder=torch.nn.Linear(20, 4096))
        original = model.proprio_encoder.weight.detach().clone()
        initialize_qpos_encoder(model, "neutral", resuming=True)
        torch.testing.assert_close(model.proprio_encoder.weight, original)
        initialize_qpos_encoder(model, "released", resuming=False)
        torch.testing.assert_close(model.proprio_encoder.weight, original)

    def test_invalid_qpos_initialization_fails_explicitly(self):
        model = SimpleNamespace(proprio_encoder=torch.nn.Linear(14, 4096))
        with self.assertRaisesRegex(ValueError, "20-input"):
            initialize_qpos_encoder(model, "neutral", resuming=False)
        with self.assertRaisesRegex(ValueError, "Unknown qpos"):
            initialize_qpos_encoder(model, "unknown", resuming=False)

    def test_action_sampling_shift_resume_requires_explicit_change_and_keeps_weight_shift(self):
        old = {"train_shift": 5.0, "infer_shift": 5.0, "num_train_timesteps": 1000}
        same = {**old, "sampling_shift": 5.0}
        changed = {**old, "sampling_shift": 1.0}
        self.assertIsNone(resolve_action_sampling_shift_transition(old, same, None))
        with self.assertRaisesRegex(ValueError, "specify --action-noise-sampling-shift"):
            resolve_action_sampling_shift_transition(old, changed, None)
        self.assertEqual(
            resolve_action_sampling_shift_transition(old, changed, 1.0),
            {"from": 5.0, "to": 1.0, "weight_shift_unchanged": 5.0},
        )

    def test_resume_data_switch_is_explicit_and_limited_to_paths(self):
        previous = {
            "train": {
                "data_path": "/old/train.json", "cam_mapping_dir": "/old/mappings",
                "joint_action_mapping_dir": "/old/mappings", "frames": 2,
            },
            "val": {
                "data_path": "/old/val.json", "cam_mapping_dir": "/old/mappings",
                "joint_action_mapping_dir": "/old/mappings", "frames": 2,
            },
        }
        current = {
            "train": {
                "data_path": "/new/train.json", "cam_mapping_dir": "/new/mappings",
                "joint_action_mapping_dir": "/new/mappings", "qpos_delta_norm_mode": "per_horizon_rms",
                "frames": 2,
            },
            "val": {
                "data_path": "/new/val.json", "cam_mapping_dir": "/new/mappings",
                "joint_action_mapping_dir": "/new/mappings", "qpos_delta_norm_mode": "per_horizon_rms",
                "frames": 2,
            },
        }
        with self.assertRaisesRegex(ValueError, "--allow-data-change"):
            resolve_resume_data_change(previous, current, allow_data_change=False)
        changed = resolve_resume_data_change(previous, current, allow_data_change=True)
        self.assertEqual(set(changed), {
            f"{split}.{field}"
            for split in ("train", "val")
            for field in ("data_path", "cam_mapping_dir", "joint_action_mapping_dir")
        } | {f"{split}.qpos_delta_norm_mode" for split in ("train", "val")})
        current["train"]["frames"] = 4
        with self.assertRaisesRegex(ValueError, "incompatible fields.*train.frames"):
            resolve_resume_data_change(previous, current, allow_data_change=True)

    def test_resume_data_transition_records_config_and_mapping_fingerprints(self):
        previous_root = self.root / "old_data"
        current_root = self.root / "new_data"
        previous, current = {}, {}
        for root, values, label in (
            (previous_root, previous, "old"), (current_root, current, "new"),
        ):
            mappings = root / "mappings"
            mappings.mkdir(parents=True)
            data_config = root / "data_config.yaml"
            data_config.write_text(f"data: {label}\n")
            (root / "data_validation_report.json").write_text(json.dumps({
                "status": "passed",
                "data_config_sha256": hashlib.sha256(data_config.read_bytes()).hexdigest(),
            }))
            (mappings / "camera.json").write_text(label)
            (mappings / "joint_action.json").write_text(label)
            values.update({
                "train": {
                    "data_path": str(root / "train.json"),
                    "cam_mapping_dir": str(mappings),
                    "joint_action_mapping_dir": str(mappings),
                },
                "val": {
                    "data_path": str(root / "val.json"),
                    "cam_mapping_dir": str(mappings),
                    "joint_action_mapping_dir": str(mappings),
                },
            })
        changed = resolve_resume_data_change(previous, current, allow_data_change=True)
        transition = build_resume_data_transition(
            previous, current, previous_root, current_root, changed, self.root / "step_10",
        )
        self.assertEqual(transition["kind"], "explicit_data_and_normalization_switch")
        self.assertEqual(transition["sampler_state"], "reset_for_new_dataset")
        self.assertNotEqual(
            transition["from"]["mapping_sha256"]["train"]["joint_action"],
            transition["to"]["mapping_sha256"]["train"]["joint_action"],
        )
        self.assertEqual(transition["to"]["data_dir"], str(current_root.resolve()))

    def test_scheme_b_validation_summary_applies_all_gates(self):
        rows = []
        for index in range(20):
            episode = f"episode{index}"
            free_chunks, oracle_chunks, zero_chunks = [], [], []
            for true_start, true_progress, expert_offset in ((0.2, 0.25, 0.0), (0.7, 0.75, 0.3)):
                qpos = np.zeros((50, 14))
                qpos[1:] = expert_offset
                prediction = np.full((24, 14), 0.01 if expert_offset == 0 else 0.2)
                action_metrics = action_diagnostic(prediction, qpos, 0)
                free_chunks.append({
                    **action_metrics,
                    "true_start_progress": true_start,
                    "estimated_start_progress": true_start + 0.05,
                    "true_end_progress": true_progress,
                    "estimated_end_progress": 0.05 + 0.9 * true_progress,
                    "action_mae_arm_rad": action_metrics["mae_model"],
                    "hold_mae_arm_rad": action_metrics["mae_hold"],
                })
                oracle_prediction = qpos[1:25] + 0.95 * (prediction - qpos[1:25])
                oracle_metrics = action_diagnostic(oracle_prediction, qpos, 0)
                zero_metrics = action_diagnostic(np.full((24, 14), -0.1), qpos, 0)
                oracle_chunks.append({
                    **oracle_metrics, "action_mae_arm_rad": oracle_metrics["mae_model"]})
                zero_chunks.append({
                    **zero_metrics, "action_mae_arm_rad": zero_metrics["mae_model"]})
            rows.append({
                "seed": 0,
                "free": {"episode": episode, "chunks": free_chunks},
                "oracle": {"episode": episode, "chunks": oracle_chunks},
                "zero_demo": {"episode": episode, "chunks": zero_chunks},
            })
        summary = summarize_validation(rows)
        self.assertAlmostEqual(summary["progress_intercept"], 0.05)
        self.assertAlmostEqual(summary["progress_slope"], 0.9)
        self.assertAlmostEqual(summary["progress_start_mae"], 0.05)
        self.assertTrue(summary["all_gates_passed"])

    def test_oracle_progress_maps_dtw_progress_to_window_positions(self):
        evaluator = SimpleNamespace(
            _task_aligned_progress=np.linspace(0.0, 1.0, 101),   # demo frame i has progress i/100
            current_video_indices=list(range(40, 81, 2)),        # 21-frame window over frames 40..80
        )
        evaluator._nearest_task_frame = lambda progress: SelfGroundedPredictorEval._nearest_task_frame(
            evaluator, progress)
        override = SelfGroundedPredictorEval._oracle_progress_override(evaluator, (0.4, 0.6))
        torch.testing.assert_close(override, torch.tensor([-1.0, 0.0]))
        # Progress outside the window clamps to its nearest edge.
        override = SelfGroundedPredictorEval._oracle_progress_override(evaluator, (0.1, 0.95))
        torch.testing.assert_close(override, torch.tensor([-1.0, 1.0]))
        evaluator._task_aligned_progress = None
        with self.assertRaisesRegex(RuntimeError, "aligned_progress"):
            SelfGroundedPredictorEval._nearest_task_frame(evaluator, 0.5)

    def test_video_check_scores_views_separately_against_copy_baseline(self):
        rng = np.random.default_rng(0)
        # Head view moves (new random image per frame); wrist view is static.
        head = [rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for _ in range(60)]
        wrist = [np.full((8, 8, 3), 100, dtype=np.uint8)] * 60
        frames = {"head_camera": head, "wrist_camera": wrist}
        stack = lambda index: np.concatenate([head[index], wrist[index]], axis=0)
        perfect = [stack(min(round(k * 24 / 4), 59)) for k in range(5)]   # exact 24-frame future
        scores = score_chunk(perfect, frames, t=0, size=(8, 8))
        self.assertGreater(scores["recon"]["head_camera"], 90)
        self.assertGreater(scores["pred_span24"]["head_camera"], 90)
        self.assertLess(scores["copy_span24"]["head_camera"], 20)       # copying misses the motion
        self.assertGreater(scores["copy_span24"]["wrist_camera"], 90)   # static view: copy is exact
        self.assertEqual(scores["best_span"], 24)

    def test_openloop_hold_baseline_scores_zero_for_static_expert(self):
        qpos = np.tile(np.arange(14, dtype=np.float32), (30, 1))
        metrics = chunk_metrics(qpos[:24] + 0.5, qpos, t=0)
        self.assertEqual(metrics["mae_hold"], 0.0)
        self.assertAlmostEqual(metrics["mae_model"], 0.5)
        self.assertAlmostEqual(metrics["pred_motion"], 0.5)
        self.assertEqual(metrics["expert_motion"], 0.0)

    def test_openloop_pads_short_expert_tail_with_last_frame(self):
        qpos = np.zeros((5, 14), dtype=np.float32)
        qpos[-1, :6] = 1.0
        metrics = chunk_metrics(np.zeros((24, 14), dtype=np.float32), qpos, t=2)
        # Two remaining expert frames; the last (arm=1 on 6 of 12 arm joints) fills the tail.
        self.assertAlmostEqual(metrics["mae_hold"], 23 / 24 * 0.5)

    def test_openloop_path_metric_is_speed_invariant(self):
        qpos = np.zeros((100, 14), dtype=np.float32)
        qpos[:, :6] = (np.arange(100) * 0.01)[:, None]        # steady arm motion
        # The prediction covers 48 frames of the path in 24 points (2x the default span).
        predicted = qpos[np.rint(np.linspace(10, 58, 24)).astype(int)]
        metrics = chunk_metrics(predicted, qpos, t=10, spans=range(12, 49))
        self.assertGreater(metrics["mae_model"], 0.05)          # fixed 24-frame target disagrees
        self.assertAlmostEqual(metrics["path_mae_model"], 0.0, places=6)
        self.assertEqual(metrics["path_span"], 48)
        self.assertGreater(metrics["path_mae_hold"], 0.0)       # hold still has to explain motion

    def test_openloop_summary_gates_on_seen_tasks(self):
        cases = [
            {"group": "seen", "observed": "a/ep45", "t": 0, "mae_model": 0.1, "mae_hold": 0.2, "pred_motion": 0, "expert_motion": 0,
             "gripper_mae_model": 0, "gripper_mae_hold": 0},
            {"group": "heldout", "observed": "bell/ep10", "t": 0, "mae_model": 0.9, "mae_hold": 0.2, "pred_motion": 0, "expert_motion": 0,
             "gripper_mae_model": 0, "gripper_mae_hold": 0},
        ]
        summary = summarize(cases)
        self.assertTrue(summary["beats_hold_on_seen_tasks"])
        self.assertEqual(summary["heldout"]["chunks_worse_than_hold"], 1)
        cases[0]["mae_model"] = 0.3
        self.assertFalse(summarize(cases)["beats_hold_on_seen_tasks"])

    def test_openloop_wrong_demo_is_compared_on_matching_observations(self):
        base = {"pred_motion": 0, "expert_motion": 0, "gripper_mae_model": 0,
                "gripper_mae_hold": 0, "mae_hold": 0.1}
        cases = [
            {**base, "group": "heldout", "observed": "bell/ep10", "t": 0, "mae_model": 0.2},
            {**base, "group": "heldout", "observed": "bell/ep20", "t": 0, "mae_model": 0.9},
            {**base, "group": "wrong_demo", "observed": "bell/ep10", "t": 0, "mae_model": 0.6},
        ]
        paired = summarize(cases)["wrong_demo_vs_correct"]
        self.assertEqual(paired["chunks"], 1)
        self.assertAlmostEqual(paired["mae_correct_demo"], 0.2)
        self.assertAlmostEqual(paired["mae_wrong_demo"], 0.6)

    def test_openloop_joints_follow_robotwin_qpos_order(self):
        joints = joints_dict(np.arange(14, dtype=np.float32))
        self.assertEqual(joints["left_arm"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(joints["left_gripper"], 6.0)
        self.assertEqual(joints["right_gripper"], 13.0)

    def _delta_mapping(self):
        nmd = {key: {"min": [-1.0] * width, "delta": [2.0] * width}
               for key, width in zip(self.keys, [6, 1, 6, 1])}
        nmd["left_gripper"] = nmd["right_gripper"] = {"min": [0.0], "delta": [1.0]}
        nmd["left_arm_delta"] = {"min": [-0.5] * 6, "delta": [1.0] * 6}
        nmd["right_arm_delta"] = {"min": [-0.25] * 6, "delta": [0.5] * 6}
        return nmd

    def test_norm_helper_copies_stay_identical(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            (root / "src/self_grounded_prediction/datasets/custom/joint_action_mapping_norms.py").read_text(),
            (root / "eval/real_openloop/tools/joint_action_mapping_norms.py").read_text(),
        )

    def test_qpos_delta_norms_use_delta_entries_and_keep_grippers_absolute(self):
        nmd = self._delta_mapping()
        nm, nd = build_norm_vectors(self.keys, nmd, qpos_delta_keys=DELTA_KEYS)
        np.testing.assert_allclose(nm, [-0.5] * 6 + [0.0] + [-0.25] * 6 + [0.0])
        np.testing.assert_allclose(nd, [1.0] * 6 + [1.0] + [0.5] * 6 + [1.0])
        del nmd["right_arm_delta"]
        with self.assertRaisesRegex(RuntimeError, "right_arm_delta"):
            build_norm_vectors(self.keys, nmd, qpos_delta_keys=DELTA_KEYS)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            build_norm_vectors(self.keys, nmd, use_relative=True, qpos_delta_keys=DELTA_KEYS)
        with self.assertRaisesRegex(ValueError, "not in action_keys"):
            build_norm_vectors(self.keys, nmd, qpos_delta_keys=["head"])

    def test_qpos_delta_norm_fields_are_symmetric_and_bounded_by_offset(self):
        qpos = np.zeros((10, 14))
        qpos[:, 0] = np.arange(10) * 0.1       # left arm joint 0 moves 0.1 rad per frame
        qpos[:, 7] = np.arange(10) * -0.2      # right arm joint 0 moves -0.2 rad per frame
        qpos[:, 6] = np.arange(10) % 2         # gripper is never a delta key
        fields = qpos_delta_norm_fields([qpos], max_offset=3, scale="max")
        self.assertEqual(set(fields), {"left_arm_delta", "right_arm_delta"})
        np.testing.assert_allclose(fields["left_arm_delta"]["min"][0], -0.3)
        np.testing.assert_allclose(fields["right_arm_delta"]["delta"][0], 1.2)
        # Static joints get the floor range; zero offset normalises to exactly zero.
        self.assertAlmostEqual(fields["left_arm_delta"]["min"][1], -1e-3)
        for field in fields.values():
            for low, width in zip(field["min"], field["delta"]):
                self.assertAlmostEqual(2 * (0 - low) / width - 1, 0.0)

    def test_rms_qpos_delta_norms_give_unit_scale_offsets(self):
        qpos = np.zeros((10, 14))
        qpos[:, 0] = np.arange(10) * 0.1
        fields = qpos_delta_norm_fields([qpos], max_offset=2, scale="rms")
        offsets = np.concatenate([qpos[1:, 0] - qpos[:-1, 0], qpos[2:, 0] - qpos[:-2, 0]])
        rms = np.sqrt(np.mean(offsets ** 2))
        np.testing.assert_allclose(fields["left_arm_delta"]["min"][0], -rms)
        np.testing.assert_allclose(fields["left_arm_delta"]["delta"][0], 2 * rms)
        # Normalised offsets (x / rms) have unit root mean square.
        np.testing.assert_allclose(np.sqrt(np.mean((offsets / rms) ** 2)), 1.0)
        with self.assertRaisesRegex(ValueError, "Unknown delta scale"):
            qpos_delta_norm_fields([qpos], max_offset=2, scale="std")

    def test_per_horizon_rms_normalization_round_trips_dataset_targets(self):
        qpos = np.zeros((5, 14), dtype=np.float64)
        qpos[:, 0] = np.arange(5) * 0.1
        qpos[:, 7] = np.arange(5) * -0.2
        horizon_rms = qpos_delta_horizon_rms_fields([qpos], horizon=3)
        np.testing.assert_allclose(np.asarray(horizon_rms["left_arm"])[:, 0], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(np.asarray(horizon_rms["right_arm"])[:, 0], [0.2, 0.4, 0.6])

        nmd = self._delta_mapping()
        entry = {
            "action_keys": self.keys,
            "joint_keys": self.keys,
            "norm_min_delta": nmd,
            "qpos_delta_horizon_rms": horizon_rms,
        }
        (self.root / "robotwin_joint_action_mapping.json").write_text(
            json.dumps({"episode": entry})
        )
        low, high = load_action_norm_bounds_by_horizon(
            "robotwin", str(self.root), horizon=3, qpos_delta_keys=DELTA_KEYS,
        )
        expected_low, expected_high = build_horizon_norm_bounds(
            self.keys, nmd, horizon_rms, horizon=3, qpos_delta_keys=DELTA_KEYS,
        )
        np.testing.assert_allclose(low, expected_low)
        np.testing.assert_allclose(high, expected_high)
        raw_target, clipped_target = target_pair(
            qpos.astype(np.float32), 0, 3, low, high, [(0, 6), (7, 6)], 5.0,
        )
        np.testing.assert_allclose(clipped_target, raw_target, atol=1e-6)
        reference = qpos[0].astype(np.float32)
        chunk = qpos[1:4].astype(np.float32)
        dataset = SimpleNamespace(
            qpos_delta_keys=DELTA_KEYS, qpos_delta_clip=5.0,
            qpos_delta_norm_mode="per_horizon_rms",
            _build_norm_vectors=lambda *args, **kwargs: CustomDataset._build_norm_vectors(None, *args, **kwargs),
        )
        col_map = {"left_arm": (0, 6), "left_gripper": (6, 1),
                   "right_arm": (7, 6), "right_gripper": (13, 1)}
        ep_raw = {
            "action_keys": self.keys, "joint_keys": self.keys, "col_map": col_map,
            "nmd": nmd, "qpos_delta_horizon_rms": horizon_rms,
        }
        normalized = CustomDataset._normalize_qpos_delta_actions(dataset, chunk, reference, ep_raw)
        np.testing.assert_allclose(normalized[:, 0], 1.0, atol=1e-6)
        np.testing.assert_allclose(normalized[:, 7], -1.0, atol=1e-6)
        decoded = add_qpos_reference(
            denormalize_action(normalized, low, high), reference, [(0, 6), (7, 6)],
        )
        np.testing.assert_allclose(decoded, chunk, atol=1e-5)

    def test_qpos_delta_clip_widens_only_offset_columns(self):
        nmd = self._delta_mapping()
        reference = np.zeros(14, dtype=np.float32)
        chunk = np.zeros((2, 14), dtype=np.float32)
        chunk[1, :6] = 3.0                      # 6x the left-arm half range of 0.5
        chunk[1, 6] = 5.0                       # gripper far outside its absolute range
        col_map = {"left_arm": (0, 6), "left_gripper": (6, 1), "right_arm": (7, 6), "right_gripper": (13, 1)}
        ep_raw = {"action_keys": self.keys, "joint_keys": self.keys, "col_map": col_map, "nmd": nmd}
        for clip, expected in ((1.0, 1.0), (5.0, 5.0), (8.0, 6.0)):
            dataset = SimpleNamespace(
                qpos_delta_keys=DELTA_KEYS, qpos_delta_clip=clip,
                _build_norm_vectors=lambda *a, **k: CustomDataset._build_norm_vectors(None, *a, **k),
            )
            normalized = CustomDataset._normalize_qpos_delta_actions(dataset, chunk, reference, ep_raw)
            np.testing.assert_allclose(normalized[1, :6], expected)
            self.assertEqual(normalized[1, 6], 1.0)   # grippers keep the [-1, 1] clip

    def test_qpos_delta_actions_round_trip_from_dataset_to_evaluator(self):
        nmd = self._delta_mapping()
        (self.root / "robotwin_joint_action_mapping.json").write_text(json.dumps({"episode": {
            "action_keys": self.keys, "joint_keys": self.keys, "norm_min_delta": nmd,
        }}))
        reference = np.linspace(-0.4, 0.4, 14).astype(np.float32)
        chunk = np.repeat(reference[None], 24, axis=0)
        chunk[:, :6] += np.linspace(0, 0.3, 24)[:, None]
        chunk[:, 7:13] -= np.linspace(0, 0.2, 24)[:, None]
        chunk[:, [6, 13]] = np.linspace(0, 1, 24)[:, None]
        dataset = SimpleNamespace(
            qpos_delta_keys=DELTA_KEYS, qpos_delta_clip=1.0,
            _build_norm_vectors=lambda *args, **kwargs: CustomDataset._build_norm_vectors(None, *args, **kwargs),
        )
        col_map = {"left_arm": (0, 6), "left_gripper": (6, 1), "right_arm": (7, 6), "right_gripper": (13, 1)}
        ep_raw = {"action_keys": self.keys, "joint_keys": self.keys, "col_map": col_map, "nmd": nmd}
        normalized = CustomDataset._normalize_qpos_delta_actions(dataset, chunk, reference, ep_raw)
        np.testing.assert_allclose(normalized[0, :6], 0.0, atol=1e-6)    # no motion yet -> 0
        np.testing.assert_allclose(normalized[0, 7:13], 0.0, atol=1e-6)

        low, high = load_action_norm_bounds(
            "robotwin", str(self.root), use_6d_rotation=False, use_relative_action=False,
            qpos_delta_keys=DELTA_KEYS,
        )
        columns = qpos_delta_columns("robotwin", str(self.root), DELTA_KEYS)
        self.assertEqual(columns, [(0, 6), (7, 6)])
        decoded = add_qpos_reference(denormalize_action(normalized, low, high), reference, columns)
        np.testing.assert_allclose(decoded, chunk, atol=1e-5)

        ep_raw["joint_keys"] = self.keys[:2]
        with self.assertRaisesRegex(ValueError, "identical"):
            CustomDataset._normalize_qpos_delta_actions(dataset, chunk, reference, ep_raw)

    def test_random_qpos_encoder_matches_released_scale_with_new_directions(self):
        encoder = torch.nn.Linear(20, 4096)
        with torch.no_grad():
            encoder.weight.normal_(0.0, 0.12)
        released = encoder.weight.detach().clone()
        bias = encoder.bias.detach().clone()
        torch.manual_seed(0)
        initialize_qpos_encoder(SimpleNamespace(proprio_encoder=encoder), "random", resuming=False)
        torch.testing.assert_close(encoder.weight[:, :14].std(dim=0), released[:, :14].std(dim=0),
                                   rtol=0.1, atol=0)
        self.assertEqual(torch.count_nonzero(encoder.weight[:, 14:]), 0)
        torch.testing.assert_close(encoder.bias, bias)
        correlation = torch.corrcoef(torch.stack([encoder.weight[:, 0], released[:, 0]]))[0, 1]
        self.assertLess(abs(correlation.item()), 0.1)

    def test_proprio_encoder_gets_its_own_learning_rate(self):
        model = torch.nn.Module()
        model.proprio_encoder = torch.nn.Linear(20, 8)
        model.head = torch.nn.Linear(8, 8)
        optimizer = build_optimizer(model, 1e-4, 10.0)
        lrs = [group["lr"] for group in optimizer.param_groups]
        self.assertEqual(lrs, [1e-4, 1e-3])
        proprio_ids = {id(parameter) for parameter in model.proprio_encoder.parameters()}
        self.assertEqual({id(parameter) for parameter in optimizer.param_groups[1]["params"]}, proprio_ids)
        self.assertFalse(proprio_ids & {id(parameter) for parameter in optimizer.param_groups[0]["params"]})

    def _tiny_action_expert(self, task_video=True):
        torch.manual_seed(0)
        expert = torch.nn.Module()
        expert.blocks = torch.nn.ModuleList([
            DiTBlock(hidden_dim=16, attn_head_dim=8, num_heads=2, ffn_dim=32,
                     use_task_video_cross_attn=task_video, task_video_ctx_dim=24)
            for _ in range(2)
        ])
        return expert

    def test_lora_targets_every_block_linear_and_skips_missing_task_video(self):
        self.assertEqual(len(BlockLoRA(self._tiny_action_expert(), 4, 8).adapters), 2 * len(DEFAULT_TARGETS))
        self.assertEqual(len(BlockLoRA(self._tiny_action_expert(False), 4, 8).adapters), 2 * 10)
        with self.assertRaisesRegex(ValueError, "rank"):
            BlockLoRA(self._tiny_action_expert(), 0, 8)

    def test_lora_adds_low_rank_update_without_touching_base_weights(self):
        expert = self._tiny_action_expert()
        layer = expert.blocks[0].task_video_cross_attn.k          # 24 -> 16
        weight = layer.weight.detach().clone()
        x = torch.randn(3, 24)
        reference = layer(x)
        lora = BlockLoRA(expert, rank=4, alpha=8).attach()
        torch.testing.assert_close(layer(x), reference)             # B starts at zero
        adapter = lora.adapters["blocks__0__task_video_cross_attn__k"]
        with torch.no_grad():
            adapter.lora_B.normal_()
        merged = weight + 2.0 * adapter.lora_B @ adapter.lora_A
        torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, merged, layer.bias))
        torch.testing.assert_close(layer.weight, weight)
        self.assertNotIn("lora", " ".join(expert.state_dict()))   # checkpoint format unchanged
        lora.detach()
        torch.testing.assert_close(layer(x), reference)

    def test_lora_trains_only_adapters_when_base_is_frozen(self):
        expert = self._tiny_action_expert()
        expert.requires_grad_(False)
        lora = BlockLoRA(expert, rank=4, alpha=8).attach()
        expert.blocks[1].ffn(torch.randn(5, 16)).sum().backward()
        adapter = lora.adapters["blocks__1__ffn__0"]
        self.assertIsNotNone(adapter.lora_B.grad)
        self.assertTrue(torch.any(adapter.lora_B.grad != 0))
        self.assertTrue(all(parameter.grad is None for parameter in expert.parameters()))

    def test_lora_save_load_round_trip_and_evaluator_checks(self):
        expert = self._tiny_action_expert()
        lora = BlockLoRA(expert, rank=4, alpha=8)
        with torch.no_grad():
            for parameter in lora.parameters():
                parameter.normal_()
        lora.save(self.root / "action_lora.pt")
        loaded = BlockLoRA.load(self._tiny_action_expert(), self.root / "action_lora.pt")
        self.assertEqual(loaded.config, lora.config)
        for name, value in lora.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name], value)

        evaluator = SimpleNamespace(model=SimpleNamespace(action_expert=self._tiny_action_expert()), device="cpu")
        attach = lambda cfg: SelfGroundedPredictorEval._attach_lora(evaluator, str(self.root), "action_lora", cfg)
        attached = attach(lora.config)
        self.assertEqual(attached.config, lora.config)
        with self.assertRaisesRegex(ValueError, "does not match"):
            attach({**lora.config, "rank": 8})
        with self.assertRaisesRegex(ValueError, "no action_lora"):
            attach(None)
        (self.root / "action_lora.pt").unlink()
        self.assertIsNone(attach(None))
        with self.assertRaises(FileNotFoundError):
            attach(lora.config)
        # The video LoRA file is looked up independently and loads onto the video expert.
        lora.save(self.root / "video_lora.pt")
        evaluator.model.video_expert = self._tiny_action_expert()
        video = SelfGroundedPredictorEval._attach_lora(evaluator, str(self.root), "video_lora", lora.config)
        self.assertEqual(len(video.adapters), len(lora.adapters))
        self.assertEqual(set(LORA_EXPERTS), {"action_lora", "video_lora"})

    def test_optimizer_adds_lora_group(self):
        model = torch.nn.Module()
        model.proprio_encoder = torch.nn.Linear(20, 8)
        model.head = torch.nn.Linear(8, 8)
        lora = BlockLoRA(self._tiny_action_expert(), rank=4, alpha=8)
        video = BlockLoRA(self._tiny_action_expert(), rank=2, alpha=4)
        optimizer = build_optimizer(model, 1e-4, 1.0, [lora, video])
        self.assertEqual(len(optimizer.param_groups), 4)
        self.assertEqual({id(p) for p in optimizer.param_groups[2]["params"]},
                         {id(p) for p in lora.parameters()})
        self.assertEqual({id(p) for p in optimizer.param_groups[3]["params"]},
                         {id(p) for p in video.parameters()})

    def test_lora_keys_map_to_replay_groups(self):
        lora = BlockLoRA(self._tiny_action_expert(), rank=4, alpha=8)
        groups = {lora_group(key) for key in lora.adapters}
        self.assertEqual(groups, set(LORA_GROUPS))

    def test_attention_fp32_replay_preserves_snapshot_and_masks_progress_key(self):
        module = CrossAttention(8, 4, 2, gate_mode="headwise")
        with torch.no_grad():
            for linear in (module.q, module.k, module.v, module.o, module.gate_proj):
                linear.weight.zero_()
                linear.bias.zero_()
            module.v.weight.copy_(torch.eye(8))
            module.o.weight.copy_(torch.eye(8))
            module.gate_proj.bias.fill_(5)
        query = torch.zeros(1, 2, 8)
        context = torch.zeros(1, 3, 8)
        context[:, 0] = 32
        mask = torch.ones(1, 1, 2, 3, dtype=torch.bool)
        with torch.no_grad():
            output, _ = module(query, context, ctx_mask=mask)
        path = self.root / "attention.pt"
        torch.save({
            "state_dict": module.state_dict(), "inputs": [query, context],
            "kwargs": {"ctx_mask": mask, "q_freqs": None, "k_freqs": None},
            "output": output, "hidden_dim": 8, "attn_head_dim": 4, "num_heads": 2,
            "gate_mode": "headwise", "eps": module.norm_q.eps,
        }, path)
        report = replay_attention_fp32(path)
        self.assertGreater(report["cpu_fp32_absmax"], 10)
        self.assertEqual(report["cpu_fp32_progress_key_off_absmax"], 0)
        self.assertLess(report["max_absolute_difference"], 1e-5)
        self.assertAlmostEqual(report["offending_query_progress_attention_by_head"][0], 1 / 3)
        saved = torch.load(path, weights_only=True)
        self.assertTrue(saved["kwargs"]["ctx_mask"].all())
        self.assertTrue(torch.equal(saved["inputs"][1], context))

    def test_feedback_policy_legacy_inheritance_and_explicit_migration(self):
        from omegaconf import OmegaConf
        config = OmegaConf.create({"model": {}})
        old = OmegaConf.create({"model": {}})
        self.assertIsNone(resolve_feedback_policy(config, old, None))
        self.assertEqual(config.model.video_progress_keys, "legacy")
        self.assertEqual(resolve_feedback_policy(config, old, "mask"), {"from": "legacy", "to": "mask"})
        checkpoint = OmegaConf.create(OmegaConf.to_container(config))
        config.model.video_progress_keys = "legacy"
        self.assertIsNone(resolve_feedback_policy(config, checkpoint, None))
        self.assertEqual(config.model.video_progress_keys, "mask")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            resolve_feedback_policy(config, checkpoint, "invalid")

    def test_runtime_forwards_feedback_policy_from_checkpoint_config(self):
        target = "self_grounded_prediction.models.wan22.self_grounded_predictor_joint.SelfGroundedPredictorJoint"
        with patch(f"{target}.from_wan22_pretrained") as factory:
            create_self_grounded_predictor(
                model_id="wan", tokenizer_model_id="wan", video_dit_config={"text_dim": 16},
                action_dit_config={}, video_progress_keys="mask",
                action_scheduler={"train_shift": 5, "infer_shift": 5, "num_train_timesteps": 1000},
            )
        self.assertEqual(factory.call_args.kwargs["video_progress_keys"], "mask")

    def test_feedback_mask_train_eval_checkpoint_and_action_path(self):
        experts = {}
        for name in ("video", "action"):
            expert = torch.nn.Module()
            expert.num_heads, expert.attn_head_dim = 2, 8
            expert.blocks = torch.nn.ModuleList([
                DiTBlock(hidden_dim=16, attn_head_dim=8, num_heads=2, ffn_dim=32,
                         use_task_video_cross_attn=True, task_video_ctx_dim=16)
            ])
            experts[name] = expert
        mot = MoT(experts, mot_checkpoint_mixed_attn=False, video_progress_keys="mask")
        state_keys = set(mot.state_dict())
        x = torch.randn(1, 4, 16)
        zeros = torch.zeros_like(x)
        for training in (True, False):
            for mask_dim in (None, 3, 4):
                with self.subTest(training=training, mask_dim=mask_dim):
                    mot.train(training)
                    mask = None if mask_dim is None else torch.ones(
                        (1, 4, 3) if mask_dim == 3 else (1, 1, 4, 3), dtype=torch.bool,
                    )
                    if mask is not None:
                        mask[..., -1] = False
                        original = mask.clone()
                    seen = []
                    block = experts["video"].blocks[0]
                    def capture(_module, _inputs, kwargs):
                        seen.append(kwargs["ctx_mask"].clone())
                    handle = block.task_video_cross_attn.register_forward_pre_hook(capture, with_kwargs=True)
                    try:
                        value = x.clone().requires_grad_()
                        out = mot._apply_post_with_optional_checkpoint(
                            block=block, residual_x=value, mixed_slice=zeros, gate_msa=zeros,
                            shift_mlp=zeros, scale_mlp=zeros, gate_mlp=zeros,
                            use_gradient_checkpointing=True,
                            context_payload={"prepend_cross_attn_slice": (0, 3), "task_video_mask": mask},
                        )
                        out.square().mean().backward()
                    finally:
                        handle.remove()
                    self.assertTrue(torch.isfinite(value.grad).all())
                    for captured in seen:
                        self.assertFalse(captured[..., 0].any())
                        self.assertTrue(captured[..., 1].all())
                        if mask is not None:
                            self.assertFalse(captured[..., -1].any())
                    if mask is not None:
                        self.assertTrue(torch.equal(mask, original))
        action_masks = []
        block = experts["action"].blocks[0]
        mask = torch.ones(1, 4, 3, dtype=torch.bool)
        handle = block.task_video_cross_attn.register_forward_pre_hook(
            lambda _module, _inputs, kwargs: action_masks.append(kwargs["ctx_mask"].clone()),
            with_kwargs=True,
        )
        try:
            mot._apply_expert_post_block(
                block, x, zeros, zeros, zeros, zeros, zeros,
                {"task_video_context": x[:, :3], "task_video_mask": mask},
            )
        finally:
            handle.remove()
        self.assertTrue(action_masks[0][..., 0].all())
        self.assertEqual(state_keys, set(mot.state_dict()))
        mot.video_progress_keys = "legacy"
        legacy_masks = []
        block = experts["video"].blocks[0]
        handle = block.task_video_cross_attn.register_forward_pre_hook(
            lambda _module, _inputs, kwargs: legacy_masks.append(kwargs["ctx_mask"].clone()),
            with_kwargs=True,
        )
        try:
            mot._apply_expert_post_block(
                block, x, zeros, zeros, zeros, zeros, zeros,
                {"prepend_cross_attn_slice": (0, 3), "task_video_mask": mask},
            )
        finally:
            handle.remove()
        self.assertTrue(legacy_masks[0][..., 0].all())

    def test_feedback_policy_rejects_invalid_or_inapplicable_configuration(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            MoT({"video": torch.nn.Module(), "action": torch.nn.Module()}, video_progress_keys="invalid")
        with self.assertRaisesRegex(ValueError, "requires prepend_cross_attn"):
            SelfGroundedPredictor.from_wan22_pretrained(video_progress_keys="mask")

    def test_spike_case_keeps_only_trainable_tensors_and_lora(self):
        from omegaconf import OmegaConf
        model = torch.nn.Module()
        model.frozen = torch.nn.Linear(4, 4).requires_grad_(False)
        model.head = torch.nn.Linear(4, 2)
        lora = BlockLoRA(self._tiny_action_expert(), rank=4, alpha=8)
        sample = {"proprio": torch.ones(1, 20)}
        rng = (torch.get_rng_state(), torch.get_rng_state())
        dump_spike_case(self.root / "spike.pt", model, {"action_lora": lora}, OmegaConf.create({"a": 1}),
                        sample, rng, 41, 1.6e7)
        case = torch.load(self.root / "spike.pt", weights_only=False)
        self.assertEqual(set(case["trainable"]), {"head.weight", "head.bias"})
        self.assertEqual(case["loras"]["action_lora"]["config"], lora.config)
        self.assertEqual((case["step"], case["config"]), (41, {"a": 1}))
        torch.testing.assert_close(case["sample"]["proprio"], sample["proprio"])


if __name__ == "__main__":
    unittest.main()
