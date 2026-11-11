from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _ensure_project_src

_ensure_project_src.ensure()

from self_grounded_prediction.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


class ActionNoiseSamplingShiftTests(unittest.TestCase):
    def test_override_changes_only_sampled_timestep_distribution(self):
        scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
        reference = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)

        torch.manual_seed(31)
        lower_shift = scheduler.sample_training_t(
            64, torch.device("cpu"), torch.float32, shift_override=1.0,
        )
        torch.manual_seed(31)
        uniform = torch.rand((64,), dtype=torch.float32) * 1000.0
        torch.testing.assert_close(lower_shift, uniform)

        torch.manual_seed(31)
        default = scheduler.sample_training_t(64, torch.device("cpu"), torch.float32)
        torch.manual_seed(31)
        expected_default = scheduler._phi(torch.rand((64,)), 5.0) * 1000.0
        torch.testing.assert_close(default, expected_default)
        torch.manual_seed(31)
        original_shift = scheduler.sample_training_t(
            64, torch.device("cpu"), torch.float32, shift_override=5.0,
        )
        torch.testing.assert_close(default, original_shift)
        self.assertEqual(scheduler.shift, 5.0)

        for timesteps in (lower_shift, original_shift):
            torch.testing.assert_close(
                scheduler.training_weight(timesteps),
                reference.training_weight(timesteps),
            )
        self.assertEqual(scheduler._y_min, reference._y_min)
        self.assertEqual(scheduler._weight_norm_const, reference._weight_norm_const)

    def test_lower_sampling_shift_increases_low_sigma_draws(self):
        scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
        counts = {}
        for shift in (1.0, 5.0):
            torch.manual_seed(2026)
            sigma = scheduler.sample_training_t(
                50_000, torch.device("cpu"), torch.float32, shift_override=shift,
            ) / 1000.0
            counts[shift] = float((sigma < 0.25).float().mean())
        self.assertGreater(counts[1.0], 3.0 * counts[5.0])
        self.assertAlmostEqual(counts[1.0], 0.25, delta=0.01)
        self.assertAlmostEqual(counts[5.0], 0.0625, delta=0.005)

    def test_invalid_sampling_shift_raises(self):
        scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
        for shift in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "sampling shift"):
                scheduler.sample_training_t(
                    1, torch.device("cpu"), torch.float32, shift_override=shift,
                )


if __name__ == "__main__":
    unittest.main()
