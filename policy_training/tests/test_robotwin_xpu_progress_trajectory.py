import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_robotwin_xpu_progress_trajectory import (
    matched_noisy_progress,
    progress_errors,
    summarize_rows,
)
from self_grounded_prediction.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


class ProgressTrajectoryDiagnosticTests(unittest.TestCase):
    def test_inference_schedule_first_sigma_matches_initial_noise(self):
        scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
        timesteps, deltas = scheduler.build_inference_schedule(
            num_inference_steps=10, device=torch.device("cpu"), dtype=torch.float32,
        )
        self.assertEqual(len(timesteps), 10)
        self.assertEqual(len(deltas), 10)
        self.assertAlmostEqual(float(timesteps[0] / 1000), 1.0)
        self.assertGreater(float(timesteps[-1]), 0.0)

    def test_matched_noising_uses_scheduler_sigma_and_shared_noise(self):
        scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
        target = torch.tensor([[-0.4, 0.6]], dtype=torch.float32)
        noise = torch.tensor([[0.8, -0.2]], dtype=torch.float32)
        timestep = torch.tensor([500.0], dtype=torch.float32)
        actual = matched_noisy_progress(scheduler, target, noise, timestep)
        expected = 0.5 * target + 0.5 * noise
        torch.testing.assert_close(actual, expected)

    def test_matched_noising_rejects_misaligned_inputs(self):
        scheduler = WanContinuousFlowMatchScheduler()
        with self.assertRaises(ValueError):
            matched_noisy_progress(
                scheduler, torch.zeros((1, 2)), torch.zeros((1, 1)),
                torch.zeros((1,)),
            )
        with self.assertRaises(ValueError):
            matched_noisy_progress(
                scheduler, torch.zeros((1, 2)), torch.zeros((1, 2)),
                torch.zeros((2,)),
            )

    def test_progress_errors_report_start_end_and_mean(self):
        errors = progress_errors(
            torch.tensor([[-0.1, 0.7]]), torch.tensor([[-0.5, 0.2]]),
        )
        self.assertAlmostEqual(errors["local_start_abs_error"], 0.4)
        self.assertAlmostEqual(errors["local_end_abs_error"], 0.5)
        self.assertAlmostEqual(errors["local_mean_abs_error"], 0.45)
        with self.assertRaises(ValueError):
            progress_errors(torch.tensor([[float("nan"), 0.0]]), torch.zeros((1, 2)))

    def test_summary_pairs_step_counts_and_matches_each_trajectory_iteration(self):
        rows = []
        for steps, error in ((1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4), (10, 0.5)):
            rows.append({
                "source": "final", "sample_index": 0, "progress_steps": steps,
                "local_start_abs_error": error, "local_end_abs_error": error,
                "local_mean_abs_error": error,
            })
        for step in range(1, 11):
            rows.append({
                "source": "trajectory", "sample_index": 0, "progress_steps": 10,
                "step": step, "sigma": 1.0 - step / 11,
                "local_mean_abs_error": 0.2,
            })
            rows.append({
                "source": "matched_sigma", "sample_index": 0, "progress_steps": 10,
                "step": step, "latent_gap_mean_abs": 0.1,
                "teacher_inference_condition_local_mean_abs_error": 0.3,
                "teacher_training_condition_local_mean_abs_error": 0.4,
            })
        summary = summarize_rows(rows)
        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual([row["progress_steps"] for row in summary["step_count_results"]],
                         [1, 2, 3, 5, 10])
        self.assertEqual(len(summary["ten_step_iteration_results"]), 10)
        self.assertAlmostEqual(
            summary["ten_step_iteration_results"][0]["rollout_vs_matched_input_mae"], 0.1,
        )
        self.assertAlmostEqual(
            summary["ten_step_iteration_results"][0][
                "teacher_training_condition_local_mae"
            ], 0.4,
        )
        self.assertAlmostEqual(
            summary["ten_step_iteration_results"][0][
                "teacher_inference_minus_rollout_local_mae"
            ], 0.1,
        )

    def test_summary_rejects_unpaired_step_count_samples(self):
        rows = [
            {"source": "final", "sample_index": 0, "progress_steps": 1,
             "local_start_abs_error": 0.0, "local_end_abs_error": 0.0,
             "local_mean_abs_error": 0.0},
            {"source": "final", "sample_index": 1, "progress_steps": 2,
             "local_start_abs_error": 0.0, "local_end_abs_error": 0.0,
             "local_mean_abs_error": 0.0},
        ]
        with self.assertRaises(ValueError):
            summarize_rows(rows)


if __name__ == "__main__":
    unittest.main()
