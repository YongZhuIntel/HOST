from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_robotwin_xpu_window_replacement import replaced_inputs, run_variant, summarize


class WindowReplacementTests(unittest.TestCase):
    def setUp(self):
        self.kwargs = {
            "task_video": torch.zeros(3, 21, 4, 4),
            "progress_override": torch.tensor([-1.0, -0.5]),
            "input_image": torch.zeros(1, 3, 4, 4),
            "proprio": torch.zeros(1, 14), "context": torch.zeros(1, 4, 2),
            "context_mask": torch.zeros(1, 4), "seed": 42,
        }
        self.batch = {
            "task_video": [torch.ones(3, 21, 4, 4)],
            "progress_gt": torch.tensor([[0.6, 0.8]]),
            "video": torch.ones(1, 3, 5, 4, 4),
            "proprio": torch.ones(1, 14), "context": torch.ones(1, 4, 2),
            "context_mask": torch.ones(1, 4),
        }

    def test_standard_preserves_all_inputs(self):
        result = replaced_inputs(self.kwargs, self.batch, "standard")
        for key in self.kwargs:
            self.assertIs(result[key], self.kwargs[key])
        self.assertIsNot(result, self.kwargs)

    def test_window_only_keeps_original_progress_and_other_inputs(self):
        result = replaced_inputs(self.kwargs, self.batch, "training_window")
        self.assertIs(result["task_video"], self.batch["task_video"][0])
        for key in self.kwargs.keys() - {"task_video"}:
            self.assertIs(result[key], self.kwargs[key])

    def test_both_changes_exactly_two_inputs(self):
        result = replaced_inputs(self.kwargs, self.batch, "training_window_progress")
        torch.testing.assert_close(result["progress_override"], torch.tensor([0.2, 0.6]))
        for key in self.kwargs.keys() - {"task_video", "progress_override"}:
            self.assertIs(result[key], self.kwargs[key])

    def test_reference_uses_dataset_inputs_but_same_sampler(self):
        result = replaced_inputs(self.kwargs, self.batch, "dataset_reference")
        self.assertTrue(torch.equal(result["input_image"], self.batch["video"][:, :, 0]))
        self.assertIs(result["context"], self.batch["context"])
        self.assertEqual(result["seed"], 42)

    def test_unknown_variant_raises(self):
        with self.assertRaisesRegex(ValueError, "variant"):
            replaced_inputs(self.kwargs, self.batch, "invalid")

    def test_variant_records_progress_received_by_model_and_restores_wrapper(self):
        received = []

        def infer(**kwargs):
            received.append(kwargs)
            return "prediction"

        evaluator = SimpleNamespace(model=SimpleNamespace(infer_joint=infer))

        def predict(*args):
            return evaluator.model.infer_joint(**self.kwargs), {
                "oracle_progress_override": self.kwargs["progress_override"].tolist()}

        with patch("diagnose_robotwin_xpu_window_replacement.run_prediction", predict):
            prediction, info, evidence = run_variant(
                evaluator, {}, self.batch, "training_window_progress", 2, 3, 0)
        self.assertEqual(prediction, "prediction")
        self.assertEqual(info["oracle_progress_override"],
                         received[0]["progress_override"].tolist())
        self.assertEqual(evidence["standard_progress"], [-1.0, -0.5])
        self.assertIs(evaluator.model.infer_joint, infer)

    def test_summary_separates_variants_and_motion(self):
        rows = [dict(setting="2step_shift3", variant=variant, motion_class="moving",
                     raw_qpos={"mae_model": value, "gripper_mae_model": 0.1},
                     clip_aware={"mae_model": value / 2})
                for variant, value in [("standard", 0.2), ("training_window_progress", 0.05)]]
        result = summarize(rows)
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0]["raw_arm_mae_rad"], 0.2)
        self.assertEqual(result[-1]["clip_aware_arm_mae_rad"], 0.025)


if __name__ == "__main__":
    unittest.main()
