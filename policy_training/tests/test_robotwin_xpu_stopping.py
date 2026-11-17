import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_robotwin_xpu_stopping as diagnostic
from robotwin_motion_diagnostics import action_diagnostic, motion_group, summarize_motion


class StoppingDiagnosticTests(unittest.TestCase):
    def test_motion_boundaries_and_empty_groups(self):
        self.assertEqual([motion_group(x) for x in (0, 0.049, 0.05, 0.199, 0.2)],
                         ["static", "static", "medium", "medium", "large"])
        self.assertIsNone(summarize_motion([])["static"]["final_pass"])
        with self.assertRaises(ValueError):
            motion_group(float("nan"))

    def test_offset_uses_all_actions_not_only_endpoint(self):
        expert = np.zeros((60, 14))
        predicted = np.zeros((24, 14))
        predicted[:12] = 0.1
        row = action_diagnostic(predicted, expert, 0)
        self.assertAlmostEqual(row["predicted_offset"], 0.05)
        self.assertFalse(summarize_motion([row])["static"]["smoke_pass"])

    def test_anticipatory_prediction_matches_next_24_frames(self):
        expert = np.zeros((60, 14))
        expert[25:49] = 0.2
        prediction = expert[25:49].copy()
        row = action_diagnostic(prediction, expert, 0)
        self.assertEqual(row["motion_group"], "static")
        self.assertAlmostEqual(row["next_mae"], 0)
        self.assertTrue(row["closer_to_next"])
        self.assertAlmostEqual(row["next_direction_cosine"], 1)
        self.assertEqual(row["current_expert"], expert[1:25].tolist())
        self.assertEqual(row["next_expert"], expert[25:49].tolist())

    def test_opposite_direction_is_not_anticipation(self):
        expert = np.zeros((60, 14))
        expert[25:] = 0.2
        row = action_diagnostic(np.full((24, 14), -0.2), expert, 0)
        self.assertFalse(row["closer_to_next"])
        self.assertAlmostEqual(row["next_direction_cosine"], -1)
        self.assertGreater(row["next_mae"], row["mae_model"])

    def test_terminal_padding_excluded_from_next_comparison(self):
        expert = np.zeros((48, 14))
        row = action_diagnostic(np.zeros((24, 14)), expert, 0)
        self.assertIsNone(row["next_mae"])
        self.assertEqual(summarize_motion([row])["static"]["next_comparable_count"], 0)
        expert = np.zeros((49, 14))
        self.assertIsNotNone(action_diagnostic(expert[:24], expert, 0)["next_mae"])
        end = action_diagnostic(expert[:24], expert, 47)
        self.assertTrue(end["current_target_padded"])
        self.assertIsNone(end["next_expert"])

    def test_confirmed_group_thresholds(self):
        expert = np.zeros((60, 14))
        static = action_diagnostic(np.full((24, 14), 0.025), expert, 0)
        self.assertTrue(summarize_motion([static])["static"]["final_pass"])
        expert[1:] = 0.3
        large = action_diagnostic(np.full((24, 14), 0.2), expert, 0)
        self.assertTrue(summarize_motion([large])["large"]["final_pass"])
        large = action_diagnostic(np.zeros((24, 14)), expert, 0)
        self.assertFalse(summarize_motion([large])["large"]["final_pass"])

    def test_raw_progress_group_slope_and_degenerate_labels(self):
        rows = [{"expected": [x, x], "predicted": [0.9 * x + 0.1, x]}
                for x in (-0.8, 0, 0.8)]
        result = diagnostic.progress_summary(rows)
        self.assertAlmostEqual(result["start_slope"], 0.9)
        self.assertAlmostEqual(result["start_intercept"], 0.1)
        self.assertIsNone(diagnostic.progress_summary(rows[:1])["start_slope"])
        self.assertEqual(diagnostic.progress_summary([]), {"count": 0})

    def test_action_rollout_pairs_tensor_zero_with_oracle_and_preserves_predictions(self):
        expert = np.zeros((60, 14))
        frames = {view: [np.zeros((2, 2, 3), dtype=np.uint8)] * 60 for view in diagnostic.VIEWS}
        episode_data = (expert, frames, np.linspace(0, 1, 60))
        calls = []

        class FakeEvaluator:
            current_video_indices = [0, 1, 2]
            task_window_mode = None
            _estimated_task_progress = 0.0

            def __init__(self):
                self.model = SimpleNamespace(infer_joint=self.infer_joint)

            def set_task_video_frames(self, *args, **kwargs):
                self._estimated_task_progress = 0.0

            def infer_joint(self, **kwargs):
                calls.append((kwargs["task_video"].clone(), kwargs["progress_override"]))
                return {"action": np.zeros((24, 14))}

            def infer_real(self, **kwargs):
                oracle = kwargs.get("oracle_progress")
                pair = torch.tensor(oracle) if oracle is not None else None
                self.model.infer_joint(task_video=torch.ones(3, 5, 2, 2), progress_override=pair)
                return {"action_raw": np.zeros((24, 14)),
                        "predicted_start_progress": -0.2, "predicted_progress": 0.1,
                        "estimated_task_progress": 0.2}

        stream = io.StringIO()
        with patch.object(diagnostic, "load_prepared_episode", return_value=episode_data), (
            patch.object(diagnostic, "_episode_demo", return_value=Path("/val/task/episode1"))
        ), patch.object(Path, "read_text", return_value="instruction"):
            rows = diagnostic.run_actions(FakeEvaluator(), [Path("/val/task/episode0")],
                                          "val", [0, 1], stream)
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(stream.getvalue().splitlines()), 18)
        self.assertEqual(rows[0]["prediction"], np.zeros((24, 14)).tolist())
        self.assertTrue(all(torch.count_nonzero(calls[i][0]) == 0 for i in (6, 7, 8, 15, 16, 17)))
        self.assertTrue(all(torch.equal(calls[i][1], calls[i + 3][1]) for i in (3, 4, 5, 12, 13, 14)))
        summaries = diagnostic.summarize_rows(rows, [])
        self.assertTrue(summaries["paired_controls"])

    def test_progress_sampling_retains_old_mapping_and_uses_selected_split(self):
        cfg = OmegaConf.create({
            "data": {"train": {"data_path": "/old/train/data.json", "context_len": 512,
                               "joint_action_mapping_dir": "/old/mappings",
                               "cam_mapping_dir": "/old/mappings"}},
        })
        evaluator = SimpleNamespace(config=cfg)
        class Dataset(list):
            _cam_mapping_cache = {diagnostic.DATASET: {"/old/val/task": ["camera"]}}
            _joint_action_mapping_cache = {diagnostic.DATASET: {"/old": {"norm": [1, 2]}}}
        dataset = Dataset()
        with patch.object(diagnostic, "instantiate", return_value=dataset) as create:
            rows = diagnostic.run_progress(evaluator, [], "val", Path("/new"), 2, 0, io.StringIO())
        self.assertEqual(rows, [])
        actual = create.call_args.args[0]
        self.assertEqual(actual.joint_action_mapping_dir, "/old/mappings")
        self.assertEqual(actual.data_path, f"/new/val/{diagnostic.DATASET}_video_paths.json")
        self.assertTrue(actual.random_frame_sampling)
        self.assertTrue(actual.task_video_random_offset)
        self.assertEqual(evaluator.config.data.train.data_path, "/old/train/data.json")
        self.assertEqual(dataset._cam_mapping_cache[diagnostic.DATASET]["/new/val/task"], ["camera"])
        self.assertIs(dataset._joint_action_mapping_cache[diagnostic.DATASET]["/new"],
                      dataset._joint_action_mapping_cache[diagnostic.DATASET]["/old"])

    def test_raw_progress_end_to_end_cpu_and_split_group_summaries(self):
        episode = Path("/new/train/task/episode0")
        cfg = OmegaConf.create({"data": {"train": {
            "data_path": f"/new/train/{diagnostic.DATASET}_video_paths.json", "context_len": 512}}})
        batch = {
            "agent_episode_dir": [str(episode / diagnostic.VIEWS[0])],
            "video": torch.zeros(1, 3, 5, 2, 2), "proprio": torch.zeros(1, 1, 20),
            "context": torch.zeros(1, 2, 4), "context_mask": torch.ones(1, 2),
            "task_video": torch.ones(1, 3, 5, 2, 2), "progress_gt": torch.tensor([[0.25, 0.75]]),
            "task_video_dropped": [False],
        }
        inputs = []
        def infer(**kwargs):
            inputs.append(kwargs)
            return {"progress": torch.tensor([-0.5, 0.5])}
        evaluator = SimpleNamespace(
            config=cfg, max_action_len=24,
            model=SimpleNamespace(device=torch.device("cpu"), torch_dtype=torch.float32, infer_joint=infer))
        data = {"data": [{key: [0] * width if width > 1 else 0
                          for key, width in zip(diagnostic.KEYS, (6, 1, 6, 1))}
                         for _ in range(60)]}
        stream = io.StringIO()
        with patch.object(diagnostic, "instantiate", return_value=[None]), (
            patch.object(diagnostic, "_capture_training_sample",
                         return_value=({}, {"agent_frame_indices": [0, 24], "anchor": 2}))
        ), patch.object(diagnostic, "CustomCollator", return_value=lambda samples: batch), (
            patch.object(Path, "read_text", return_value=json.dumps(data))
        ):
            rows = diagnostic.run_progress(evaluator, [episode], "train", Path("/new"), 1, 0, stream)
        self.assertEqual(inputs[0]["input_image"].shape, (1, 3, 2, 2))
        self.assertIsNone(inputs[0]["progress_override"])
        self.assertEqual(rows[0]["expected"], [-0.5, 0.5])
        self.assertEqual(rows[0]["motion_group"], "static")
        summary = diagnostic.summarize_rows([], rows)["raw_progress"]
        self.assertEqual(summary[0]["groups"]["static"]["start_mae"], 0)
        self.assertEqual(json.loads(stream.getvalue())["split"], "train")


if __name__ == "__main__":
    unittest.main()
