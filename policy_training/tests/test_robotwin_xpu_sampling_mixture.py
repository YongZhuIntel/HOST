import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_robotwin_xpu_sampling_mixture as diagnostic
from robotwin_motion_diagnostics import action_diagnostic


def prediction_row(seed, offset, steps=1):
    qpos = np.zeros((60, 14))
    return {
        **action_diagnostic(np.full((24, 14), offset), qpos, 0),
        "split": "val", "episode": "/val/task/episode0", "task": "task",
        "frame": 0, "steps": steps, "seed": seed,
    }


class SamplingMixtureTests(unittest.TestCase):
    def test_seed_modes_are_measured_per_position_not_pooled(self):
        rows = [prediction_row(seed, value) for seed, value in enumerate((0, 0.01, 0.08, 0.09))]
        stats = diagnostic.case_statistics(rows)
        self.assertTrue(stats["stop_move_coexist"])
        self.assertEqual(stats["seeds_stopped_at_0_025"], 2)
        self.assertEqual(stats["seeds_moving_above_0_05"], 2)
        self.assertAlmostEqual(stats["offset_range"], 0.09)
        self.assertAlmostEqual(stats["offset_distribution"]["p50"], 0.045)
        self.assertGreater(stats["pairwise_action_mae"], 0)
        self.assertGreater(stats["arm_std_mean_rad"], 0)

    def test_seed_mean_cancellation_does_not_hide_individual_motion(self):
        rows = [prediction_row(seed, value) for seed, value in enumerate((-0.06, 0.06, -0.06, 0.06))]
        stats = diagnostic.case_statistics(rows)
        self.assertAlmostEqual(stats["seed_mean_action_offset"], 0)
        self.assertAlmostEqual(stats["offset_distribution"]["mean"], 0.06)
        self.assertFalse(stats["stop_move_coexist"])
        self.assertGreater(stats["pairwise_action_mae"], 0.05)

    def test_incomplete_or_duplicate_seed_and_step_sets_fail(self):
        rows = [prediction_row(seed, 0.01) for seed in range(4)]
        for invalid in (rows[:3], [rows[0], rows[0], rows[2], rows[3]]):
            with self.assertRaises(ValueError):
                diagnostic.case_statistics(invalid)
        with self.assertRaisesRegex(ValueError, "all 1/2/5/20"):
            diagnostic.summarize(rows)

    def test_group_distributions_and_paired_step_differences(self):
        rows = [prediction_row(seed, 0.01 if steps == 1 else 0.06, steps)
                for steps in diagnostic.STEPS for seed in diagnostic.SEEDS]
        summary = diagnostic.summarize(rows)
        groups = [x for x in summary["groups"] if x["task"] == "all"]
        static = [x for x in groups if x["motion_group"] == "static"]
        self.assertTrue(static[0]["final_pass"])
        self.assertFalse(static[1]["smoke_pass"])
        self.assertEqual(static[0]["stopped_seed_count_histogram"]["4"], 1)
        self.assertIsNone([x for x in groups if x["motion_group"] == "large"][0]["final_pass"])
        self.assertAlmostEqual(summary["paired_vs_1step"][0]["offset_minus_1step"]["mean"], 0.05)
        # Null rather than a divide-by-zero result for exactly static expert targets.
        self.assertIsNone(static[0]["offset_expert_ratio"])

    def test_case_selection_is_fixed_balanced_and_deduplicates_old_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "actions.jsonl"
            rows = []
            for split, episodes in (("val", 20), ("train", 12)):
                for episode in range(episodes):
                    for frame in range(0, 144, 24):
                        for seed in (0, 1):
                            rows.append({
                                "split": split, "episode": f"/{split}/task/episode{episode}",
                                "demo": f"/{split}/task/demo", "task": "task", "frame": frame,
                                "seed": seed, "mode": "oracle",
                                "motion_group": diagnostic.GROUPS[(frame // 24) % 3],
                                "mae_hold": 0.1,
                            })
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            selected = diagnostic.select_cases(path, 20, 0)
            self.assertEqual(selected, diagnostic.select_cases(path, 20, 0))
            self.assertEqual(sum(row["split"] == "val" for row in selected), 120)
            for group in diagnostic.GROUPS:
                self.assertEqual(sum(row["split"] == "train" and row["motion_group"] == group
                                     for row in selected), 20)
            with path.open("a") as stream:
                stream.write(json.dumps(rows[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                diagnostic.select_cases(path)

    def test_run_case_uses_requested_steps_seeds_and_oracle_progress(self):
        calls = []

        class FakeEvaluator:
            current_video_indices = [0, 4, 8]

            def __init__(self):
                self.model = SimpleNamespace(infer_joint=self.infer_joint)

            def infer_joint(self, **kwargs):
                calls.append((kwargs["num_inference_steps"], kwargs["seed"]))

            def infer_real(self, **kwargs):
                self.model.infer_joint(
                    num_inference_steps=kwargs["num_inference_steps"], seed=kwargs["seed"],
                    progress_override=torch.tensor(kwargs["oracle_progress"]))
                return {"action_raw": np.full((24, 14), kwargs["seed"] * 0.01)}

        qpos = np.zeros((60, 14))
        frames = {view: [np.zeros((2, 2, 3), dtype=np.uint8)] * 60 for view in diagnostic.VIEWS}
        case = {
            "split": "val", "episode": "/val/task/episode0", "demo": "/val/task/episode1",
            "task": "task", "frame": 0, "motion_group": "static", "mae_hold": 0.0,
        }
        stream = io.StringIO()
        rows = diagnostic.run_case(
            FakeEvaluator(), case, (qpos, frames, np.linspace(0, 1, 60)), "instruction", stream)
        self.assertEqual(calls, [(steps, seed) for steps in diagnostic.STEPS for seed in diagnostic.SEEDS])
        self.assertEqual(len(rows), 16)
        self.assertEqual(len(stream.getvalue().splitlines()), 16)
        self.assertEqual(len(diagnostic.summarize(rows)["case_seed_statistics"]), 4)

    def test_changed_oracle_condition_is_rejected(self):
        class FakeEvaluator:
            current_video_indices = [0, 4, 8]

            def __init__(self):
                self.model = SimpleNamespace(infer_joint=lambda **kwargs: None)
                self.count = 0

            def infer_real(self, **kwargs):
                self.count += 1
                self.current_video_indices = [0, 4, 8 + self.count]
                self.model.infer_joint(progress_override=torch.tensor([0.0, 0.1]))
                return {"action_raw": np.zeros((24, 14))}

        qpos = np.zeros((60, 14))
        frames = {view: [np.zeros((2, 2, 3), dtype=np.uint8)] * 60 for view in diagnostic.VIEWS}
        case = {
            "split": "val", "episode": "/val/task/episode0", "demo": "/val/task/episode1",
            "task": "task", "frame": 0, "motion_group": "static", "mae_hold": 0.0,
        }
        with self.assertRaisesRegex(RuntimeError, "Window/progress"):
            diagnostic.run_case(FakeEvaluator(), case, (qpos, frames, np.zeros(60)), "", io.StringIO())


if __name__ == "__main__":
    unittest.main()
