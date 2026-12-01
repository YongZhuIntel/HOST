"""Audit expert-rate suffix probes and prepare only structurally verified candidates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from evaluate_robotwin_xpu_dual_recovery import sampled_speed_ratio
from prepare_robotwin_xpu_data import DATASET, write_json
from prepare_robotwin_xpu_recovery_data import partial_progress


def read_json(path):
    return json.loads(path.read_text())


def action_array(path):
    rows = read_json(path / f"{path.name}.json")["data"]
    return np.asarray([
        row["left_arm"] + [row["left_gripper"]] + row["right_arm"] + [row["right_gripper"]]
        for row in rows
    ])


def clip_statistics(qpos, scales, boundary):
    cols = np.r_[0:6, 7:13]
    clipped = total = clipped_starts = 0
    maximum = 0.0
    for start in range(len(qpos) - 24):
        indices = np.rint(np.linspace(start, start + 24, 24)).astype(int)
        normalized = np.abs((qpos[indices][:, cols] - qpos[start, cols]) / scales)
        clipped += int(np.count_nonzero(normalized > 5))
        total += normalized.size
        clipped_starts += int(np.any(normalized > 5))
        maximum = max(maximum, float(normalized.max()))
    return {
        "valid_starts": len(qpos) - 24, "recovery_starts": min(boundary, len(qpos) - 24),
        "clipped_values": clipped, "total_values": total, "clipped_starts": clipped_starts,
        "max_normalized_delta": maximum,
    }


def audit(run, base, output):
    source = read_json(run / "candidates/summary.json")
    rows = [r for r in source["cases"] if r["passed"]]
    if not rows:
        raise ValueError("No accepted correction paths to audit")
    mapping = read_json(base / "mappings" / f"{DATASET}_joint_action_mapping.json")[str(base)]
    rms = mapping["qpos_delta_horizon_rms"]
    scales = np.concatenate((rms["left_arm"], rms["right_arm"]), axis=1)
    if scales.shape != (24, 12) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid 24-step per-joint normalization scales")
    desired = [f"{side}_joint{i}" for side in ("fl", "fr") for i in range(1, 7)]
    checked = []
    for original in rows:
        episode, step, frame = original["episode"], original["step"], original["target_frame"]
        directory = run / f"native_suffix_pilot_{episode}_{step}_v2"
        summary = read_json(directory / "summary.json")
        if summary["source_run"] != source["source_run"] or len(summary["cases"]) != 1:
            raise ValueError(f"Unexpected probe source or case count: {directory}")
        row = summary["cases"][0]
        if (row["episode"], row["step"], row["target_frame"]) != (episode, step, frame):
            raise ValueError(f"Probe case does not match original: {directory}")
        if (row["status"] != "native_suffix_probe" or row["passed"] or not row["suffix_success"]
                or row["unexpected_contact_pairs"] or not 10 <= row["frames"] <= 30
                or row["max_sampled_speed_ratio"] > 1.01 or row["max_sampled_physical_speed_ratio"] > 1.01):
            raise ValueError(f"Failed simulation gates: {directory}")
        probe = directory / f"probe_episode{episode}_step{step}.npz"
        source_episode = base / "train/lift_pot" / f"episode{episode}"
        expert = action_array(source_episode)
        source_progress = read_json(source_episode / "info_dtw.json")["aligned_progress"]
        progress = np.asarray([source_progress[str(i)] for i in range(len(expert))])
        with np.load(probe, allow_pickle=False) as arrays:
            qpos, stages = arrays["qpos"], arrays["stage"]
            n = len(qpos)
            suffix = np.flatnonzero(stages == "expert_suffix")
            if (qpos.shape != (n, 14) or not np.isfinite(qpos).all() or stages.shape != (n,)
                    or not len(suffix) or stages[0] != "recovery_start"
                    or suffix[0] != row["frames"] + 1
                    or not np.all(stages[1:suffix[0]] == "recovery")
                    or not np.all(stages[suffix[0]:] == "expert_suffix")):
                raise ValueError(f"Invalid stages or qpos: {probe}")
            frames = arrays["expert_frame"]
            partial_progress(progress, frames, stages, frame)
            if row["suffix_frames"] != len(suffix):
                raise ValueError(f"Incorrect suffix frame count: {probe}")
            np.testing.assert_allclose(qpos[suffix], expert[frames[suffix]], atol=1e-6, rtol=0)
            ticks, dt = arrays["physics_step"], float(arrays["physics_dt"])
            if (ticks.shape != (n,) or not 0 < dt < 1 / 24
                    or not np.array_equal(np.floor(ticks * dt * 24 + 1e-8), np.arange(n))):
                raise ValueError(f"Non-consecutive capture timing: {probe}")
            physical = arrays["physical_qpos"]
            if physical.shape != (n, 14) or not np.isfinite(physical).all():
                raise ValueError(f"Invalid physical qpos: {probe}")
            limits = np.asarray(row["expert_speed_limits_rad_s"])
            names = row["names"]
            if set(names) != set(desired) or len(names) != len(desired):
                raise ValueError(f"Invalid planner joint ordering: {probe}")
            for value in (qpos, physical):
                if sampled_speed_ratio(value[:suffix[0]], names, desired, limits) > 1.01:
                    raise ValueError(f"Correction exceeds velocity limits: {probe}")
            head, left, right = (arrays[f"{camera}_camera"] for camera in ("head", "left", "right"))
            if left.shape != right.shape or any(
                image.ndim != 4 or image.shape[0] != n or image.shape[-1] != 3 or image.dtype != np.uint8
                for image in (head, left, right)
            ):
                raise ValueError(f"Invalid captured images: {probe}")
            clipping = clip_statistics(qpos, scales, int(suffix[0]))
            arms = np.r_[0:6, 7:13]
            tracking = np.abs(physical[suffix][:, arms] - expert[frames[suffix]][:, arms])
            row["saved_suffix_tracking_max_rad"] = float(tracking.max())
            row["saved_suffix_tracking_p90_rad"] = float(np.percentile(tracking, 90))
            row["clip_statistics"] = clipping
            row["last_source_frame"] = int(frames[-1])
        checked.append((row, probe))
    output.mkdir()
    result = []
    for row, probe in checked:
        target = output / f"episode{row['episode']}_step{row['step']}.npz"
        os.link(probe, target)
        result.append({**row, "passed": True, "status": "audited_partial",
                       "candidate": str(target), "probe": str(probe)})
    write_json(output / "summary.json", {
        "source_run": source["source_run"], "cases": result, "passed": len(result),
        "partial_label_audit": "passed",
        "audit_scope": "source-frame/timing, correction velocity, simulation contacts, tracking and clipping",
        "model_label_fit": "not_evaluated", "action_clip": 5.0,
    })
    print(f"Audited {len(result)} partial episodes: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "base", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run_dir.resolve(strict=True), args.base.resolve(strict=True), args.output_dir.resolve())


if __name__ == "__main__":
    main()
