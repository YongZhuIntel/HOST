from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_robotwin_xpu_dual_recovery import expert_speed, probe_native_suffix, retime_path, sampled_speed_ratio


class ExpertSpeedTests(unittest.TestCase):
    def test_scales_expert_displacements_to_24_fps_with_stationary_floor(self):
        expert = np.zeros((40, 14))
        expert[:, 0] = np.arange(40) * 0.02
        expert[:, 7] = np.arange(40) * -0.01
        speed = expert_speed(expert, 20)
        np.testing.assert_allclose(speed[[0, 7]], [0.48, 0.24])
        np.testing.assert_allclose(speed[[1, 13]], [0.03, 0.03])

    def test_short_expert_window_is_rejected(self):
        with self.assertRaises(ValueError):
            expert_speed(np.zeros((2, 14)), 0)

    def test_retiming_slows_over_limit_path_and_accounts_for_tick_rounding(self):
        positions = np.array([[0.0, 0.0], [1.0, 0.5]])
        duration, stretch, frames = retime_path(positions, np.array([0.0, 1.0]), np.array([0.5, 1.0]), 0.004)
        self.assertAlmostEqual(stretch, 2 * 11 * 0.004 * 24)
        self.assertAlmostEqual(duration, stretch)
        self.assertEqual(frames, 51)
        with self.assertRaises(ValueError):
            retime_path(positions, np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.004)

    def test_sampled_speed_follows_interleaved_planner_joint_names(self):
        desired = [f"left{i}" for i in range(6)] + [f"right{i}" for i in range(6)]
        names = [name for pair in zip(desired[:6], desired[6:]) for name in pair]
        qpos = np.zeros((2, 14))
        qpos[1, 0] = 0.01
        qpos[1, 7] = 0.02
        limits = np.ones(12)
        limits[0] = 0.24
        limits[1] = 0.48
        self.assertAlmostEqual(sampled_speed_ratio(qpos, names, desired, limits), 1.0)

    def test_native_suffix_uses_one_sample_per_source_frame_without_marking_success(self):
        class Robot:
            def __init__(self):
                self.q = np.zeros(14)

            def get_left_arm_jointState(self):
                return self.q[:7].tolist()

            def get_right_arm_jointState(self):
                return self.q[7:].tolist()

            get_left_arm_real_jointState = get_left_arm_jointState
            get_right_arm_real_jointState = get_right_arm_jointState

            def set_arm_joints(self, position, velocity, side):
                if side == "left":
                    self.q[:6] = position
                else:
                    self.q[7:13] = position

            def set_gripper(self, value, side, gripper_eps):
                self.q[6 if side == "left" else 13] = value

        class Scene:
            def get_timestep(self):
                return 0.004

            def step(self):
                pass

        class Task:
            robot = Robot()
            scene = Scene()

            def check_success(self):
                return False

        expert = np.zeros((4, 14))
        expert[:, 0] = np.arange(4) * 0.05
        ticks = []
        with patch("evaluate_robotwin_xpu_dual_recovery.contacts", return_value={}):
            result = probe_native_suffix(Task(), expert, 0, 25, {}, set(),
                                         lambda frame, done: ticks.append((frame, done)))
        self.assertEqual([frame for frame, done in ticks if done], [1, 2, 3])
        self.assertEqual(len(ticks), 31)
        self.assertEqual(result["native_source_frames_completed"], 3)
        self.assertFalse(result["suffix_success"])
        self.assertAlmostEqual(result["max_physical_joint_tracking_error_rad"], 0)
        with patch("evaluate_robotwin_xpu_dual_recovery.contacts", return_value={("1", "2"): ("arm", "table")}):
            result = probe_native_suffix(Task(), expert, 0, 25, {}, set(), lambda frame, done: None)
        self.assertEqual(result["unexpected_contact_pairs"], [("arm", "table")])
        self.assertEqual(result["native_source_frames_completed"], 0)


if __name__ == "__main__":
    unittest.main()
