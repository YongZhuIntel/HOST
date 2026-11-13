import inspect
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))

import _ensure_project_src

_ensure_project_src.ensure()

from self_grounded_prediction.datasets.custom.task_video_alignment import (
    advance_demo_frame,
    aligned_keyframes,
    map_window_progress,
    progress_pair_at_frame,
)
from self_grounded_predictor_eval import SelfGroundedPredictorEval


class TrainingWindowTests(unittest.TestCase):
    def evaluator(self):
        evaluator = SelfGroundedPredictorEval.__new__(SelfGroundedPredictorEval)
        evaluator.task_window_mode = "training_dtw"
        evaluator.diffusion_steps = 20
        evaluator.task_window_anchor = 3
        evaluator.frames = 2
        evaluator.action_frames = 24
        evaluator.action_video_freq_ratio = 6
        evaluator.n_per_seg = 5
        evaluator.task_total_frames = 100
        evaluator.task_window_initial_progress = 0.0
        evaluator._estimated_task_progress = None
        evaluator._task_aligned_progress = np.linspace(0, 1, 100)
        evaluator.current_video_indices = None
        evaluator.views = ["view"]
        evaluator.image_target_size = (4, 4)
        evaluator.remove_static_frames = False
        evaluator._viz_futures = []
        evaluator._task_frames = [[Image.fromarray(np.full((4, 4, 3), i, dtype=np.uint8))
                                   for i in range(100)]]
        return evaluator

    def test_legacy_is_default(self):
        self.assertEqual(inspect.signature(SelfGroundedPredictorEval).parameters[
            "task_window_mode"].default, "centered_uniform")

    def test_window_keeps_aligned_keyframes_and_continuous_progress(self):
        evaluator = self.evaluator()
        window = evaluator._get_training_dtw_window(6, (0.2, 0.6))
        self.assertEqual(tuple(window.shape), (3, 21, 4, 4))
        self.assertEqual(evaluator.current_video_indices[12], 20)
        self.assertEqual(evaluator.current_video_indices[16], 59)
        torch.testing.assert_close(evaluator._oracle_progress_override((0.2, 0.6)),
                                   torch.tensor([0.2, 0.6]))

    def test_end_padding_does_not_quantize_labels_to_repeated_frame(self):
        evaluator = self.evaluator()
        evaluator._get_training_dtw_window(6, (1.0, 1.0))
        self.assertEqual(evaluator.current_video_indices[12:], [99] * 9)
        torch.testing.assert_close(evaluator._oracle_progress_override((1.0, 1.0)),
                                   torch.tensor([0.2, 0.6]))

    def test_missing_dtw_and_invalid_progress_raise(self):
        evaluator = self.evaluator()
        for progress in [(0.2,), (0.2, float("nan")), (-1, 1)]:
            with self.assertRaises(ValueError):
                evaluator._get_training_dtw_window(6, progress)
        evaluator._task_aligned_progress = None
        with self.assertRaisesRegex(RuntimeError, "aligned_progress"):
            evaluator._get_training_dtw_window(6, (0.2, 0.6))

    def test_free_running_is_explicitly_gated(self):
        evaluator = self.evaluator()
        with self.assertRaisesRegex(ValueError, "requires oracle_progress"):
            evaluator.infer_real({}, {}, "")

    def test_oracle_window_can_predict_progress_without_oracle_override(self):
        evaluator = self.evaluator()
        evaluator.use_task_video = True
        evaluator.task_video_loaded = True
        evaluator.use_task_description = True
        evaluator.task_max_frames = {1: [6, 6]}
        evaluator.max_action_len = 2
        evaluator._preprocess_image = lambda observations: torch.zeros(1, 3, 4, 4)
        evaluator._normalize_joints = lambda joints: torch.zeros(1, 1)
        evaluator._cached_prompt = "test"
        evaluator._cached_context = (torch.zeros(1, 1, 1), torch.ones(1, 1))
        evaluator.norm_low = np.array([-1.0], dtype=np.float32)
        evaluator.norm_high = np.array([1.0], dtype=np.float32)
        evaluator._qpos_delta_columns = []
        evaluator._action_col_map = None
        evaluator.qpos_delta_clip = 5
        evaluator.use_relative_action = False
        evaluator.use_6d_rotation = False
        calls = []

        def infer_joint(**kwargs):
            calls.append(kwargs)
            return {"action": torch.zeros(2, 1), "progress": torch.tensor([0.3, 0.7])}

        evaluator.model = SimpleNamespace(infer_joint=infer_joint)
        oracle = (0.2, 0.6)
        prediction = evaluator.infer_real(
            {}, {}, "test", oracle_progress=oracle, predict_progress_with_oracle_window=True)
        self.assertIsNone(calls[-1]["progress_override"])
        self.assertAlmostEqual(prediction["predicted_progress"], 0.7, places=6)
        torch.testing.assert_close(evaluator._training_window_progress, torch.tensor([0.2, 0.6]))
        evaluator.infer_real({}, {}, "test", oracle_progress=oracle)
        torch.testing.assert_close(calls[-1]["progress_override"], torch.tensor([0.2, 0.6]))
        with self.assertRaisesRegex(ValueError, "requires training_dtw"):
            evaluator.infer_real({}, {}, "test", predict_progress_with_oracle_window=True)
        evaluator.task_window_mode = "training_dtw_predicted_frames"
        evaluator._task_aligned_progress = np.zeros(100)
        evaluator._estimated_task_frame = 0
        evaluator.task_window_min_advance = 1
        first = evaluator.infer_real({}, {}, "test")
        self.assertIsNone(calls[-1]["progress_override"])
        self.assertEqual(evaluator.current_sampled_indices[3:5], [0, 24])
        self.assertGreater(first["estimated_task_frame"], 0)
        second = evaluator.infer_real({}, {}, "test")
        self.assertEqual(evaluator.current_sampled_indices[3], first["estimated_task_frame"])
        self.assertGreater(second["estimated_task_frame"], first["estimated_task_frame"])
        self.assertEqual(second["estimated_task_progress"], 0.0)
        with self.assertRaisesRegex(ValueError, "does not accept oracle_progress"):
            evaluator.infer_real({}, {}, "test", oracle_progress=oracle)

    def test_frame_advance_handles_plateau_reverse_and_video_end(self):
        indices = [0, 0, 6, 12, 24]
        self.assertEqual(advance_demo_frame(0, indices, [-1, 1], 100), 24)
        self.assertEqual(advance_demo_frame(20, indices, [1, -1], 100), 21)
        self.assertEqual(advance_demo_frame(99, indices, [-1, 1], 100), 99)
        self.assertEqual(advance_demo_frame(20, indices, [1, -1], 100, 0), 20)
        for args in [(0, [0, 2, 1], [0, 1], 100), (0, indices, [float("nan"), 1], 100),
                     (0, indices, [0, 1], 100, -1), (100, indices, [0, 1], 100)]:
            with self.assertRaises(ValueError):
                advance_demo_frame(*args)

    def test_progress_helpers_map_local_predictions_and_advance_in_demo_space(self):
        task = np.linspace(0.0, 1.0, 101) ** 2
        pair = progress_pair_at_frame(task, task[20], 24)
        self.assertEqual(pair, [float(task[20]), float(task[44])])
        mapped = map_window_progress(task, [10, 20, 30, 40, 50], [-1.0, 0.0])
        self.assertEqual(mapped, [float(task[10]), float(task[30])])
        self.assertEqual(map_window_progress(task, [10, 20, 30], [-2.0, 2.0]),
                         [float(task[10]), float(task[30])])

    def test_predicted_progress_selects_next_training_window_without_oracle(self):
        evaluator = self.evaluator()
        evaluator.task_window_mode = "training_dtw_predicted"
        evaluator._estimated_task_progress = 0.2
        self.assertEqual(evaluator._predicted_window_progress(),
                         [float(evaluator._task_aligned_progress[20]),
                          float(evaluator._task_aligned_progress[44])])
        evaluator.current_video_indices = list(range(20, 41))
        evaluator._update_predicted_window_progress([-1.0, 0.6])
        self.assertEqual(evaluator._estimated_task_progress,
                         float(evaluator._task_aligned_progress[36]))
        self.assertEqual(evaluator._predicted_window_progress(),
                         [float(evaluator._task_aligned_progress[36]),
                          float(evaluator._task_aligned_progress[60])])

    def test_free_mode_requires_and_resets_aligned_progress(self):
        evaluator = self.evaluator()
        evaluator.task_window_mode = "training_dtw_predicted"
        frames = [Image.fromarray(np.full((4, 4, 3), i, dtype=np.uint8)) for i in range(100)]
        with self.assertRaisesRegex(ValueError, "require aligned_progress"):
            evaluator.set_task_video_frames({"view": frames})
        evaluator.set_task_video_frames(
            {"view": frames}, aligned_progress=evaluator._task_aligned_progress,
        )
        self.assertEqual(evaluator._estimated_task_progress, 0.0)
        evaluator._get_training_dtw_window(6, evaluator._predicted_window_progress())
        evaluator._update_predicted_window_progress([-1.0, 0.6])
        evaluator.reset()
        self.assertIsNone(evaluator._estimated_task_progress)

    def test_frame_state_initializes_and_resets_when_loading_task_video(self):
        evaluator = self.evaluator()
        evaluator.task_window_mode = "training_dtw_predicted_frames"
        frames = [Image.fromarray(np.full((4, 4, 3), i, dtype=np.uint8)) for i in range(100)]
        progress = np.concatenate([np.zeros(30), np.linspace(0.01, 1, 70)])
        with self.assertRaisesRegex(ValueError, "require aligned_progress"):
            evaluator.set_task_video_frames({"view": frames})
        evaluator.set_task_video_frames({"view": frames}, aligned_progress=progress)
        self.assertEqual(evaluator._estimated_task_frame, 0)
        evaluator._estimated_task_frame = 30
        evaluator.set_task_video_frames({"view": frames}, aligned_progress=progress)
        self.assertEqual(evaluator._estimated_task_frame, 0)
        evaluator.reset()
        self.assertIsNone(evaluator._estimated_task_frame)

    def test_episode_progress_metadata_loader_accepts_dict_and_rejects_bad_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "info_dtw.json"
            path.write_text(json.dumps({"aligned_progress": {"1": 0.0, "0": 0.25}}))
            np.testing.assert_array_equal(
                SelfGroundedPredictorEval._load_episode_aligned_progress(directory, 2),
                [0.25, 0.0],
            )
            path.write_text(json.dumps({"aligned_progress": [0.0, 1.2]}))
            with self.assertRaisesRegex(ValueError, "Invalid aligned_progress"):
                SelfGroundedPredictorEval._load_episode_aligned_progress(directory, 2)

    def test_progress_helpers_reject_invalid_sequences_and_predictions(self):
        for args in [
                ([], 0.1, 24),
                ([float("nan")], 0.1, 24),
                ([0.0, 1.0], -0.1, 24),
                ([0.0, 1.0], 0.1, 0)]:
            with self.assertRaises(ValueError):
                progress_pair_at_frame(*args)
        for args in [
                ([], [0], [0.0, 0.5]),
                ([0.0, 1.0], [-1], [0.0, 0.5]),
                ([0.0, 1.0], [0, 1], [0.0]),
                ([0.0, 1.0], [0, 1], [0.0, float("nan")])]:
            with self.assertRaises(ValueError):
                map_window_progress(*args)

    def test_reset_clears_previous_window_labels(self):
        evaluator = self.evaluator()
        evaluator._get_training_dtw_window(6, (0.2, 0.6))
        evaluator._viz_futures = []
        evaluator.reset()
        with self.assertRaisesRegex(RuntimeError, "Build the training_dtw window"):
            evaluator._oracle_progress_override((0.2, 0.6))

    def test_invalid_mode_and_incompatible_options_raise_before_loading(self):
        for options in [
                {"task_window_mode": "unknown"},
                {"task_window_mode": "training_dtw", "remove_static_frames": True},
                {"task_window_mode": "training_dtw_predicted", "remove_static_frames": True},
                {"task_window_mode": "training_dtw_predicted_frames", "remove_static_frames": True},
                {"task_window_mode": "training_dtw_predicted_frames", "task_window_min_advance": -1},
                {"task_window_mode": "training_dtw", "use_task_video": False}]:
            with self.assertRaises(ValueError):
                SelfGroundedPredictorEval(
                    "/unused", "robotwin_aloha_joint", [], device="cpu", **options)

    def test_alignment_rejects_invalid_inputs(self):
        for args in [
                ([], [0.2], 7, 3, 24, 24),
                ([float("nan")], [0.2], 7, 3, 24, 24),
                ([0, 1], [], 7, 3, 24, 24),
                ([0, 1], [0.2, 0.6], 7, 6, 24, 24),
                ([0, 1], [0.2, 0.6], 7, -1, 24, 24),
                ([0, 1], [0.2, 0.6], 7, 3, 24, 12)]:
            with self.assertRaises(ValueError):
                aligned_keyframes(*args)

    def test_alignment_preserves_training_random_draws_and_boundary_padding(self):
        task = np.linspace(0, 1, 100)
        state = random.getstate()
        try:
            random.seed(42)
            intervals = [random.randint(12, 36) for _ in range(5)]
            expected_random_state = random.getstate()
            current = 20
            backwards = []
            for interval in intervals[:3]:
                current = max(0, current - interval)
                backwards.append(current)
            expected = list(reversed(backwards)) + [20, 59]
            current = 59
            for interval in intervals[3:]:
                current = min(99, current + interval)
                expected.append(current)
            random.seed(42)
            self.assertEqual(aligned_keyframes(task, [0.2, 0.6], 7, 3, 12, 36), expected)
            self.assertEqual(random.getstate(), expected_random_state)
        finally:
            random.setstate(state)


if __name__ == "__main__":
    unittest.main()
