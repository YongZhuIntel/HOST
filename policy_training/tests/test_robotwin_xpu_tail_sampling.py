import sys
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _ensure_project_src

_ensure_project_src.ensure()

from self_grounded_prediction.datasets.custom.mydatasets import CustomDataset
from train_robotwin_xpu_stage1 import balanced_recovery_index, resolve_tail_sampling_policy


class TailSamplingTests(unittest.TestCase):
    def dataset(self, n, enabled, interval=4):
        dataset = CustomDataset.__new__(CustomDataset)
        dataset.fixed_samples = None
        dataset.sample_episode_tail = enabled
        dataset.T = 2
        dataset.action_frames = 4
        dataset.action_video_freq_ratio = 1
        dataset.dataset_fps = {"test": 4}
        dataset.actions = dataset.joints = True
        dataset.cfg = dataset.use_augmentation = dataset.pad_to_model_dims = False
        dataset.use_relative_action = False
        dataset.qpos_delta_keys = ["arm"]
        dataset.task_video_drop_prob = dataset.task_text_drop_prob = 0.0
        dataset.sampling_interval_min_mult = dataset.sampling_interval_max_mult = interval / 4
        dataset.task_max_frames = {1: (2, 2)}
        actions = np.arange(n, dtype=np.float32).reshape(-1, 1)
        paths = [f"/episode/{i}" for i in range(n)]

        def construct(index):
            return {
                "_selected_views": ["view"], "_progress_list": list(np.linspace(0, 1, n)),
                "_task_video_available": True, "context": torch.zeros(1, 1),
                "context_mask": torch.ones(1, dtype=torch.bool), "text": "test",
                "views_images": [paths], "action": actions, "joint_all": actions,
                "dataset": "test", "_ep_raw": {},
            }

        dataset._construct_json_item = construct
        dataset._preselect_task_video_peer = lambda *a, **k: (0, True)
        dataset._get_target_size = lambda name: (2, 2)
        dataset._load_frame = lambda paths, target_size=None: [
            Image.fromarray(np.full((2, 2, 3), int(Path(p).name), dtype=np.uint8)) for p in paths
        ]
        dataset._normalize_qpos_delta_actions = lambda chunk, reference, ep_raw: chunk - reference
        dataset.load_task_video_frames = lambda *a, **k: (
            [[np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(5)]],
            0, "/demo", [0, 1], 0.0, [0.0, 1.0], (2, 2), [0, 1, 2, 3, 4], 0.1, 0.7,
        )
        return dataset

    def sample(self, dataset, start):
        def randint(low, high):
            return start if low == 0 else low

        with patch("random.randint", side_effect=randint):
            return dataset._get_single_item(0)

    def test_tail_holds_last_pose_progress_and_video_without_masking(self):
        sample = self.sample(self.dataset(7, True), 5)
        torch.testing.assert_close(sample["action"][:, 0], torch.tensor([0.0, 1.0, 1.0, 1.0]))
        torch.testing.assert_close(sample["action"][:, -2], torch.tensor([-0.8, 0.4, 0.4, 0.4]))
        self.assertFalse(sample["action_is_pad"].any())
        self.assertTrue((sample["action"][:, -1] == 1).all())
        frames = ((sample["video"][0, :, 0, 0] + 1) * 127.5).round().int().tolist()
        self.assertEqual(frames, [5, 6, 6, 6, 6])

    def test_last_frame_short_episode_and_variable_interval(self):
        last = self.sample(self.dataset(3, True), 2)
        torch.testing.assert_close(last["action"][:, 0], torch.zeros(4))
        torch.testing.assert_close(last["action"][:, -2], torch.full((4,), -0.8))
        short = self.sample(self.dataset(3, True, interval=2), 0)
        torch.testing.assert_close(short["action"][:, 0], torch.tensor([0.0, 1.0, 1.0, 2.0]))

    def test_non_tail_matches_legacy_and_legacy_start_bound(self):
        legacy = self.dataset(12, False)
        new = self.dataset(12, True)
        old_sample = self.sample(legacy, 2)
        new_sample = self.sample(new, 2)
        for key in ("action", "video", "action_is_pad"):
            torch.testing.assert_close(old_sample[key], new_sample[key])
        bounds = []
        with patch("random.randint", side_effect=lambda a, b: bounds.append((a, b)) or a):
            legacy.random_frames_to_tensor(
                [[str(i) for i in range(12)]], 8, action_frames_list=[4, 4], dataset_name="test")
        self.assertEqual(bounds[0], (0, 4))

    def test_partial_segment_never_samples_past_its_last_real_frame(self):
        dataset = self.dataset(7, True)
        construct = dataset._construct_json_item
        dataset._construct_json_item = lambda index: {**construct(index), "_partial_segment": True}
        bounds = []
        with patch("random.randint", side_effect=lambda a, b: bounds.append((a, b)) or b):
            sample = dataset._get_single_item(0)
        self.assertIn((0, 2), bounds)
        torch.testing.assert_close(sample["action"][:, 0], torch.tensor([0.0, 1.0, 3.0, 4.0]))
        self.assertFalse(sample["action_is_pad"].any())
        with self.assertRaises(ValueError):
            dataset.random_frames_to_tensor(
                [[str(i) for i in range(7)]], 8, action_frames_list=[4, 4],
                dataset_name="test", forced_start_idx=3, partial_segment=True)

    def test_resume_inherits_or_explicitly_changes_policy(self):
        config = OmegaConf.create({"data": {"train": {}}})
        old = OmegaConf.create({"data": {"train": {}}})
        self.assertIsNone(resolve_tail_sampling_policy(config, old, None))
        self.assertFalse(config.data.train.sample_episode_tail)
        self.assertEqual(resolve_tail_sampling_policy(config, old, True), {"from": False, "to": True})
        self.assertTrue(config.data.train.sample_episode_tail)
        enabled = OmegaConf.create({"data": {"train": {"sample_episode_tail": True}}})
        self.assertIsNone(resolve_tail_sampling_policy(config, enabled, None))
        self.assertTrue(config.data.train.sample_episode_tail)
        self.assertEqual(resolve_tail_sampling_policy(config, enabled, False), {"from": True, "to": False})

    def test_explicit_recovery_mix_only_replaces_lift_pot_slots(self):
        slots = set(range(45))
        def schedule():
            return [balanced_recovery_index(i % 90, slots, 90, 97, random.Random(i), 0.25)
                    for i in range(10000)]
        selected = schedule()
        self.assertEqual(selected, schedule())
        lift_pot = [selected[i] for i in range(len(selected)) if i % 90 in slots]
        fraction = sum(index >= 90 for index in lift_pot) / len(lift_pot)
        self.assertGreater(fraction, 0.23)
        self.assertLess(fraction, 0.27)
        self.assertTrue(all(selected[i] == i % 90 for i in range(len(selected)) if i % 90 not in slots))
        self.assertTrue(all(index < 97 for index in selected))
        with self.assertRaises(ValueError):
            balanced_recovery_index(0, slots, 90, 97, random.Random(0), float("nan"))


if __name__ == "__main__":
    unittest.main()
