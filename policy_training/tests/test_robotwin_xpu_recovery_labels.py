from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))

from evaluate_robotwin_xpu_recovery_labels import decode, error_metrics, moving_frames
from audit_robotwin_xpu_native_recovery import clip_statistics
from prepare_robotwin_xpu_recovery_data import partial_progress, prepare


class RecoveryLabelScoringTests(unittest.TestCase):
    @staticmethod
    def tcp(qpos):
        return np.stack((qpos[:, :3], qpos[:, 7:10]), axis=1)

    def test_exact_labels_beat_hold_for_moving_right_and_preserve_static_left(self):
        target = np.zeros((24, 14))
        target[:, 7] = np.arange(24) * 0.01
        reference = np.zeros(14)
        fitted = error_metrics(target, target, reference, self.tcp)
        hold = error_metrics(np.zeros_like(target), target, reference, self.tcp)
        self.assertEqual(fitted["first8_arm_mae_rad_left_right"], [0, 0])
        np.testing.assert_allclose(hold["tcp_error_cm_at_1_4_8"], [[0, 0], [0, 3], [0, 7]])
        self.assertGreater(hold["first8_arm_mae_rad_left_right"][1], 0)

    def test_gripper_error_is_not_included_in_arm_or_tcp_error(self):
        target = np.zeros((24, 14))
        prediction = target.copy()
        prediction[:, [6, 13]] = [0.2, 0.4]
        result = error_metrics(prediction, target, np.zeros(14), self.tcp)
        np.testing.assert_allclose(result["first8_gripper_mae_left_right"], [0.2, 0.4])
        self.assertEqual(result["first8_arm_mae_rad_left_right"], [0, 0])
        np.testing.assert_array_equal(result["tcp_error_cm_at_1_4_8"], np.zeros((3, 2)))

    def test_wrong_horizon_and_nonfinite_predictions_are_rejected(self):
        target = np.zeros((24, 14))
        for prediction in (target[:8], np.full_like(target, np.nan)):
            with self.assertRaises(ValueError):
                error_metrics(prediction, target, np.zeros(14), self.tcp)

    def test_decoding_uses_horizon_scales_and_absolute_grippers(self):
        high = np.repeat(np.arange(1, 25, dtype=np.float32)[:, None], 14, axis=1)
        evaluator = SimpleNamespace(
            norm_low_by_horizon=-high, norm_high_by_horizon=high,
            _qpos_delta_columns=[(0, 6), (7, 6)], qpos_delta_clip=5.0, _action_col_map=None,
        )
        reference = np.full(14, 10.0, dtype=np.float32)
        normalized = np.zeros((24, 22), dtype=np.float32)
        normalized[:, 0] = 0.5
        decoded = decode(evaluator, normalized, reference)
        np.testing.assert_allclose(decoded[:, 0], 10 + np.arange(1, 25) * 0.5)
        np.testing.assert_allclose(decoded[:, [6, 13]], 0)
        np.testing.assert_allclose(decoded[:, 7:13], 10)

    def test_motion_windows_are_separate_for_each_arm_and_stay_inside_recovery(self):
        qpos = np.zeros((60, 14))
        qpos[10:, :6] = 1
        qpos[30:, 7:13] = 2
        qpos[45:] = 100
        left, right = moving_frames(qpos, 40)
        self.assertTrue(left < 10 <= left + 7)
        self.assertTrue(right < 30 <= right + 7 < 40)

    def test_partial_progress_ends_at_last_real_expert_frame(self):
        expert = np.linspace(0, 1, 100)
        stages = np.array(["recovery_start", "recovery"] + ["expert_suffix"] * 24)
        frames = np.r_[[10, 10], np.arange(11, 35)]
        progress = partial_progress(expert, frames, stages, 10)
        np.testing.assert_array_equal(progress, expert[frames])
        self.assertLess(progress[-1], 1)
        for invalid in (np.r_[frames[:-1], frames[-2]], np.r_[[11], frames[1:]], frames + 90):
            with self.assertRaises(ValueError):
                partial_progress(expert, invalid, stages, 10)

    def test_partial_label_audit_counts_all_valid_horizon_clipping(self):
        qpos = np.zeros((26, 14))
        qpos[-1, 0] = 6
        result = clip_statistics(qpos, np.ones((24, 12)), 2)
        self.assertEqual(result["valid_starts"], 2)
        self.assertEqual(result["recovery_starts"], 2)
        self.assertEqual(result["clipped_values"], 1)
        self.assertEqual(result["clipped_starts"], 1)
        self.assertEqual(result["max_normalized_delta"], 6)

    def test_partial_candidates_cannot_be_prepared_as_complete_episodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "summary.json").write_text(json.dumps({"partial_label_audit": "passed"}))
            with self.assertRaisesRegex(ValueError, "require --partial"):
                prepare(root, root, root / "output")


if __name__ == "__main__":
    unittest.main()
