import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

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
from train_robotwin_xpu_stage1 import initialize_qpos_encoder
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


if __name__ == "__main__":
    unittest.main()
