import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_robotwin_xpu_sampling_confirmation import (
    paired_results, run_prediction, score, summarize, target_pair,
)
from diagnose_robotwin_xpu_random_anchor import make_cases


class SamplingConfirmationTests(unittest.TestCase):
    def test_random_anchor_cases_are_reproducible_and_cover_each_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train"
            paths = []
            for task in range(4):
                for episode in range(2):
                    path = train / f"task{task}" / f"episode{episode}"
                    path.mkdir(parents=True)
                    paths.append(str(path))
                    (path / f"{path.name}.json").write_text(json.dumps({"data": [{}] * 40}))
                    (path / "task_paths.json").write_text(json.dumps(
                        {"same": [str(path.parent / f"episode{1 - episode}")]}))
            (train / "robotwin_aloha_joint_video_paths.json").write_text(json.dumps(paths))
            fixed = root / "fixed.json"
            fixed.write_text(json.dumps({"cases": [{"frame": 0}] * 8}))
            cases = make_cases(fixed, root, 42, 2)
            self.assertEqual(cases, make_cases(fixed, root, 42, 2))
            self.assertEqual(len(cases["cases"]), 24)
            random_cases = cases["cases"][8:]
            self.assertEqual(len({(c["task"], c["episode"]) for c in random_cases}), 8)
            self.assertTrue(all(0 <= c["frame"] < 16 for c in random_cases))
            self.assertTrue(all(c["demo_episode"] != c["episode"] for c in random_cases))

    def test_target_pair_preserves_reference_and_end_padding(self):
        qpos = np.full((3, 14), 2.0, dtype=np.float32)
        qpos[1:, :6] = 8.0
        low, high = np.full(14, -1.0), np.ones(14)
        raw, clipped = target_pair(qpos, 0, 4, low, high, [(0, 6), (7, 6)], 5)
        self.assertEqual(raw.shape, (4, 14))
        np.testing.assert_array_equal(raw[:, :6], 8)
        np.testing.assert_array_equal(clipped[:, :6], 7)
        np.testing.assert_array_equal(clipped[:, 7:13], 2)
        np.testing.assert_array_equal(clipped[:, [6, 13]], 1)

    def test_target_pair_rejects_bad_frame_and_norms(self):
        qpos = np.zeros((3, 14))
        with self.assertRaisesRegex(ValueError, "frame"):
            target_pair(qpos, 2, 24, np.zeros(14), np.ones(14), [], 5)
        with self.assertRaisesRegex(ValueError, "bounds"):
            target_pair(qpos, 0, 24, np.ones(14), np.ones(14), [], 5)

    def test_near_static_gate_does_not_relax_lift_pot_zero(self):
        reference = np.zeros(14)
        for hold, error, expected in [(0.008, 0.02, False), (0.04, 0.02, True),
                                      (0, 0.009, True)]:
            target = np.full((24, 14), hold)
            metrics = score(target + error, target, reference)
            self.assertEqual(metrics["relaxed_static_pass"], expected)

    def test_capture_preserves_evaluator_path_and_restores_infer(self):
        called = []

        def infer(**kwargs):
            called.append(kwargs)
            return {"action": torch.full((24, 16), 6.0)}

        model = SimpleNamespace(device="cpu", infer_joint=infer)
        evaluator = SimpleNamespace(model=model, norm_low=np.zeros(14),
                                    _qpos_delta_columns=[(0, 6), (7, 6)], qpos_delta_clip=5)

        def fixed(evaluator, *args):
            evaluator.model.infer_joint(progress_override=torch.tensor([0.1, 0.2]))
            return np.zeros((24, 14))

        case = dict(observed=None, demo=None, instruction="", frame=0)
        with patch("torch.xpu.synchronize"), patch(
                "diagnose_robotwin_xpu_sampling_confirmation.infer_fixed_prediction", fixed):
            prediction, info = run_prediction(evaluator, case, 2, 3.0, 1)
        self.assertEqual(called[0]["sigma_shift"], 3.0)
        self.assertIs(model.infer_joint, infer)
        self.assertEqual(prediction.shape, (24, 14))
        self.assertEqual(info["output_clipped_values"], 24 * 14)
        self.assertEqual(info["output_clipped_arm_values"], 24 * 12)
        self.assertEqual(info["output_clipped_gripper_values"], 24 * 2)

    def test_capture_restores_after_failure(self):
        infer = lambda **kwargs: None
        evaluator = SimpleNamespace(model=SimpleNamespace(device="cpu", infer_joint=infer))
        with patch("torch.xpu.synchronize"), patch(
                "diagnose_robotwin_xpu_sampling_confirmation.infer_fixed_prediction",
                side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                run_prediction(evaluator, dict(observed=None, demo=None, instruction="", frame=0),
                               2, 3.0, 1)
        self.assertIs(evaluator.model.infer_joint, infer)

    def test_summary_and_pairs_keep_seed_matched(self):
        rows = []
        for seed in [0, 1]:
            for setting, error, seconds in [("20step_shift5", 0.05, 2), ("2step_shift3", 0.02, 1)]:
                target = np.full((24, 14), 0.2)
                metrics = score(target + error, target, np.zeros(14))
                rows.append(dict(sample_index=0, seed=seed, setting=setting, motion_class="moving",
                                 raw_qpos=metrics, clip_aware=metrics, model_seconds=seconds,
                                 evaluator_seconds=seconds + 1, output_clipped_values=0))
        summary = summarize(rows)
        result = next(r for r in summary if r["setting"] == "2step_shift3"
                      and r["motion_class"] == "moving")
        self.assertEqual(result["runs"], 2)
        self.assertEqual(result["cases"], 1)
        self.assertEqual(set(result["raw_qpos"]["by_seed"]), {"0", "1"})
        pairs = paired_results(rows)
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(pairs[0]["raw_arm_mae_delta"], -0.03, places=6)
        self.assertEqual(pairs[0]["model_speedup"], 2)


if __name__ == "__main__":
    unittest.main()
