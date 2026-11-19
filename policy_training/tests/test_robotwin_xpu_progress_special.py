import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_robotwin_xpu_progress_special import (
    _paired_step_summary,
    frame_grid,
    leading_boundary_fill_frames,
    progress_errors,
)
from prepare_robotwin_xpu_data import build_data_config


class ProgressSpecialDiagnosticTests(unittest.TestCase):
    def test_frame_grid_includes_each_stride_and_last_valid_position(self):
        self.assertEqual(frame_grid(50, 24), [0, 24, 48])
        self.assertEqual(frame_grid(49, 24), [0, 24, 48])

    def test_frame_grid_rejects_invalid_dimensions(self):
        for frame_count, stride in [(0, 24), (10, 0)]:
            with self.assertRaises(ValueError):
                frame_grid(frame_count, stride)

    def test_boundary_fill_counts_only_repeated_start_boundary_frames(self):
        self.assertEqual(leading_boundary_fill_frames([0, 0, 0, 5, 10]), 2)
        self.assertEqual(leading_boundary_fill_frames([0, 5, 10]), 0)
        self.assertEqual(leading_boundary_fill_frames([4, 4, 8]), 0)
        self.assertEqual(leading_boundary_fill_frames([]), 0)

    def test_progress_errors_preserve_start_and_end_dimensions(self):
        self.assertEqual(progress_errors([-0.5, 0.25], [-0.25, 0.75]), (0.25, 0.5))
        with self.assertRaises(ValueError):
            progress_errors([0.0], [0.0, 1.0])
        with self.assertRaises(ValueError):
            progress_errors([float("nan"), 1.0], [0.0, 1.0])

    def test_paired_summary_compares_only_matching_one_and_ten_step_samples(self):
        rows = []
        for steps, start_error, end_error in ((1, 0.2, 0.4), (10, 0.3, 0.6)):
            rows.append({
                "source": "oracle_eval", "episode": "episode0", "frame": 24,
                "anchor": 2, "leading_boundary_fill_frames": 3,
                "progress_steps": steps, "local_start_abs_error": start_error,
                "local_end_abs_error": end_error,
            })
        summary = _paired_step_summary(rows)
        self.assertEqual(summary[0]["paired_samples"], 1)
        self.assertAlmostEqual(summary[0]["local_start_abs_error_10_minus_1"], 0.1)
        self.assertAlmostEqual(summary[0]["local_end_abs_error_10_minus_1"], 0.2)

    def test_paired_summary_keeps_distinct_training_draws_with_same_frame(self):
        rows = []
        for sample_index, steps in ((3, 1), (3, 10), (4, 1), (4, 10)):
            rows.append({
                "source": "training_sample", "sample_index": sample_index,
                "episode": "episode0", "frame": 24, "anchor": 2,
                "leading_boundary_fill_frames": 0, "progress_steps": steps,
                "local_start_abs_error": 0.1 * steps,
                "local_end_abs_error": 0.2 * steps,
            })
        summary = _paired_step_summary(rows)
        self.assertEqual(summary[0]["paired_samples"], 2)

    def test_rms_preparation_config_matches_fixed_qpos_delta_training(self):
        config = build_data_config(Path("/tmp/robotwin-rms-test"), 24, "rms")
        train = config.data.train
        self.assertEqual(train.qpos_delta_keys, ["left_arm", "right_arm"])
        self.assertEqual(train.qpos_delta_clip, 5.0)
        self.assertEqual(train.sampling_interval_min_mult, 1.0)
        self.assertEqual(train.sampling_interval_max_mult, 1.0)
        self.assertEqual(config.data.val.qpos_delta_keys, ["left_arm", "right_arm"])

    def test_max_preparation_config_keeps_variable_span_and_unit_clip(self):
        config = build_data_config(Path("/tmp/robotwin-max-test"), 24, "max")
        train = config.data.train
        self.assertEqual(train.qpos_delta_keys, ["left_arm", "right_arm"])
        self.assertEqual(train.qpos_delta_clip, 1.0)
        self.assertEqual(train.sampling_interval_min_mult, 0.5)
        self.assertEqual(train.sampling_interval_max_mult, 2.0)

    def test_per_horizon_rms_config_is_explicit_and_fixed_span(self):
        config = build_data_config(Path("/tmp/robotwin-horizon-test"), 24, "per_horizon_rms")
        train = config.data.train
        self.assertEqual(train.qpos_delta_norm_mode, "per_horizon_rms")
        self.assertEqual(train.qpos_delta_clip, 5.0)
        self.assertEqual(train.sampling_interval_min_mult, 1.0)
        self.assertEqual(train.sampling_interval_max_mult, 1.0)
        self.assertEqual(config.data.val.qpos_delta_norm_mode, "per_horizon_rms")


if __name__ == "__main__":
    unittest.main()
