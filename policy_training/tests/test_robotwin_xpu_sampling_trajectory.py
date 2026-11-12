from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_robotwin_xpu_sampling_trajectory import (
    action_metrics, summarize, teacher_prediction, trace_sampling,
)
from diagnose_robotwin_xpu_noise_levels import teacher_prediction_and_noisy_input_baseline
from self_grounded_prediction.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


class SamplingTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.low = np.full(14, -1.0, dtype=np.float32)
        self.high = np.ones(14, dtype=np.float32)
        self.target = np.zeros((24, 16), dtype=np.float32)

    def test_metrics_use_arm_offsets_and_absolute_grippers(self):
        prediction = self.target.copy()
        prediction[:, :14] = 0.1
        prediction[:, 14:] = 999
        metrics = action_metrics(prediction, self.target, self.low, self.high)
        self.assertAlmostEqual(metrics["arm_mae_rad"], 0.1, places=6)
        self.assertAlmostEqual(metrics["gripper_mae"], 0.1, places=6)
        self.assertEqual(metrics["arm_hold_mae_rad"], 0)
        self.assertIsNone(metrics["arm_motion_ratio"])

    def test_metrics_report_terminal_motion_ratio(self):
        target = self.target + 0.4
        metrics = action_metrics(target * 0.5, target, self.low, self.high)
        self.assertAlmostEqual(metrics["arm_motion_ratio"], 0.5, places=6)

    def test_metrics_reject_nonfinite_and_wrong_shapes(self):
        with self.assertRaisesRegex(ValueError, "shapes"):
            action_metrics(self.target[:1], self.target, self.low, self.high)
        prediction = self.target.copy()
        prediction[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            action_metrics(prediction, self.target, self.low, self.high)

    def fake_model(self):
        model = SimpleNamespace(
            device="cpu",
            infer_action_scheduler=SimpleNamespace(num_train_timesteps=1000),
            infer_video_scheduler=SimpleNamespace(num_train_timesteps=1000),
        )
        model._predict_joint_noise = lambda **kwargs: (
            None, kwargs["latents_action"] * 0.5, None)

        def infer_joint(**kwargs):
            self.infer_kwargs = kwargs
            action = torch.ones(1, 24, 16)
            for step in range(kwargs["num_inference_steps"]):
                _, action, _ = model._predict_joint_noise(
                    latents_action=action,
                    timestep_action=torch.tensor([1000.0 / (step + 1)]),
                    timestep_video=torch.tensor([500.0 / (step + 1)]),
                )
            return {"action": action[0]}

        model.infer_joint = infer_joint
        return model

    def batch(self):
        return {
            "video": torch.zeros(1, 3, 5, 16, 16),
            "context": torch.zeros(1, 2, 4), "context_mask": torch.ones(1, 2),
            "proprio": torch.zeros(1, 14), "task_video": [torch.zeros(3, 5, 16, 16)],
            "progress_gt": torch.tensor([[0.25, 0.75]]),
        }

    def test_trace_is_observational_and_restores_method(self):
        model = self.fake_model()
        original = model._predict_joint_noise
        result, trace = trace_sampling(model, self.batch(), 2, 5.0, 42, 24)
        self.assertIs(model._predict_joint_noise, original)
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[1]["action_sigma"], 0.5)
        self.assertEqual(trace[1]["video_sigma"], 0.25)
        self.assertTrue(torch.equal(result, torch.full((24, 16), 0.25)))
        self.assertEqual(self.infer_kwargs["sigma_shift"], 5.0)
        self.assertEqual(self.infer_kwargs["seed"], 42)
        self.assertTrue(torch.equal(
            self.infer_kwargs["progress_override"], torch.tensor([-0.5, 0.5])))
        self.assertFalse(self.infer_kwargs["test_action_with_infer_action"])

    def test_trace_restores_method_after_inference_failure(self):
        model = self.fake_model()
        original = model._predict_joint_noise
        with patch.object(model, "infer_joint", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                trace_sampling(model, self.batch(), 2, 5.0, 0, 24)
        self.assertIs(model._predict_joint_noise, original)

    def test_teacher_forces_both_sigmas_and_restores_methods(self):
        original = lambda *args, **kwargs: None
        model = SimpleNamespace(
            train_action_scheduler=SimpleNamespace(
                num_train_timesteps=1000, sample_training_t=original),
            train_video_scheduler=SimpleNamespace(
                num_train_timesteps=2000, sample_training_t=original),
            action_expert=SimpleNamespace(post_dit=lambda x: x),
        )
        post_dit = model.action_expert.post_dit

        def training_loss(batch):
            action_t = model.train_action_scheduler.sample_training_t(1, "cpu", torch.float32)
            video_t = model.train_video_scheduler.sample_training_t(1, "cpu", torch.float32)
            self.assertEqual(action_t.item(), 250)
            self.assertEqual(video_t.item(), 1000)
            model.action_expert.post_dit(torch.ones(1, 24, 16))

        model.training_loss = training_loss
        with patch("torch.autocast", return_value=nullcontext()):
            result = teacher_prediction(model, {}, 0.25, 0.5, 0)
        self.assertEqual(tuple(result.shape), (24, 16))
        self.assertIs(model.train_action_scheduler.sample_training_t, original)
        self.assertIs(model.train_video_scheduler.sample_training_t, original)
        self.assertIs(model.action_expert.post_dit, post_dit)

    def test_noisy_input_baseline_uses_actual_scheduler_input_and_sigma(self):
        scheduler = WanContinuousFlowMatchScheduler()
        expert = SimpleNamespace(post_dit=lambda x: x * 0.25)
        model = SimpleNamespace(train_action_scheduler=scheduler, action_expert=expert)
        clean = torch.tensor([[[0.25, -0.5]]], dtype=torch.bfloat16)
        noise = torch.tensor([[[1.5, 0.75]]], dtype=torch.bfloat16)
        timestep = torch.tensor([100.0], dtype=torch.bfloat16)
        actual_noisy = scheduler.add_noise(clean, noise, timestep)
        model.training_loss = lambda batch: expert.post_dit(
            scheduler.add_noise(clean, noise, timestep))
        original_add_noise = scheduler.add_noise
        original_post_dit = expert.post_dit
        prediction, baseline, sigma = teacher_prediction_and_noisy_input_baseline(model, {})
        self.assertEqual(sigma, (timestep / 1000).item())
        self.assertTrue(torch.equal(prediction, (actual_noisy * 0.25).float()))
        self.assertTrue(torch.equal(baseline, actual_noisy.float() / (1.0 - sigma)))
        self.assertEqual(scheduler.add_noise, original_add_noise)
        self.assertIs(expert.post_dit, original_post_dit)

    def test_noisy_input_baseline_is_undefined_at_full_noise(self):
        scheduler = WanContinuousFlowMatchScheduler()
        expert = SimpleNamespace(post_dit=lambda x: x)
        model = SimpleNamespace(train_action_scheduler=scheduler, action_expert=expert)
        clean = torch.ones(1, 1, 2)
        noise = torch.zeros_like(clean)
        model.training_loss = lambda batch: expert.post_dit(
            scheduler.add_noise(clean, noise, torch.tensor([1000.0])))
        prediction, baseline, sigma = teacher_prediction_and_noisy_input_baseline(model, {})
        self.assertEqual(sigma, 1.0)
        self.assertIsNone(baseline)
        self.assertTrue(torch.equal(prediction, noise))

    def test_summary_uses_ratio_of_mean_motion_not_mean_ratios(self):
        rows = []
        for target, scale in [(self.target + 0.2, 0.5), (self.target + 0.6, 1.0)]:
            rows.append({
                "steps": 20, "shift": 5.0, "motion_class": "moving",
                "final": action_metrics(target * scale, target, self.low, self.high),
            })
        summary = summarize(rows)
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["cases"], 2)
        self.assertAlmostEqual(summary[0]["arm_motion_ratio"], 0.875, places=6)

    def test_scheduler_preserves_perfect_x0_at_all_sweep_settings(self):
        scheduler = WanContinuousFlowMatchScheduler()
        target = torch.full((1, 24, 16), 0.4)
        for steps in (1, 2, 5, 10, 20):
            for shift in (1, 3, 5):
                with self.subTest(steps=steps, shift=shift):
                    timesteps, deltas = scheduler.build_inference_schedule(
                        steps, torch.device("cpu"), torch.float32, shift_override=shift)
                    latent = torch.full_like(target, 2.0)
                    for index, (timestep, delta) in enumerate(zip(timesteps, deltas)):
                        latent = scheduler.step(
                            target, delta, latent, timestep=timestep,
                            prediction_type="sample", is_last_step=index == steps - 1)
                    self.assertTrue(torch.equal(latent, target))


if __name__ == "__main__":
    unittest.main()
