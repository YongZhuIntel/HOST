"""Verify and summarize seeded paired RoboTwin closed-loop rollouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from evaluate_robotwin_xpu_execution import policy_inference_seed


def summarize(root, checkpoints, episodes, repeats, trained_episodes):
    pairs = []
    for episode in episodes:
        for repeat in repeats:
            results = {}
            for branch in ("control", "recovery"):
                directory = root / branch / f"repeat{repeat}" / f"episode{episode}"
                summary = json.loads((directory / "summary.json").read_text())
                rows = summary["episodes"]
                metadata = summary["server_metadata"]
                if (len(rows) != 1 or rows[0]["episode"] != episode
                        or rows[0]["policy_repeat_seed"] != repeat
                        or summary.get("policy_repeat_seed") != repeat
                        or summary.get("policy_seed_scheme") != "sha256 robotwin-policy-v1 repeat:episode:chunk"
                        or summary["mode"] != "model"
                        or metadata["deterministic"] is not True
                        or metadata["checkpoint_dir"] != str(checkpoints[branch])
                        or metadata["execute_steps"] != 8 or metadata["diffusion_steps"] != 1
                        or rows[0]["step_limit"] != 400
                        or type(rows[0]["success"]) is not bool
                        or not 1 <= rows[0]["actions_executed"] <= 400
                        or (not rows[0]["success"] and rows[0]["actions_executed"] != 400)):
                    raise ValueError(f"Incorrect rollout metadata: {directory}")
                detail = json.loads((directory / f"episode{episode}.json").read_text())
                if (detail["episode"] != episode or detail["seed"] != rows[0]["seed"]
                        or detail["policy_repeat_seed"] != repeat or detail["success"] != rows[0]["success"]
                        or detail["actions_executed"] != rows[0]["actions_executed"]):
                    raise ValueError(f"Rollout detail differs from summary: {directory}")
                for chunk, record in enumerate(detail["chunks"]):
                    if record.get("policy_seed") != policy_inference_seed(repeat, episode, chunk):
                        raise ValueError(f"Incorrect seeded inference request: {directory}, chunk {chunk}")
                if not detail["chunks"]:
                    raise ValueError(f"Rollout has no policy requests: {directory}")
                results[branch] = rows[0]
            a, b = results["control"], results["recovery"]
            if any(a[k] != b[k] for k in ("seed", "instruction", "model_id", "source_indices")):
                raise ValueError(f"Unpaired environment: episode={episode} repeat={repeat}")
            for key in ("qpos", "physical_arm_qpos", "pot_pose"):
                if len(a["initial"][key]) != len(b["initial"][key]) or any(
                    abs(x - y) > 1e-4 for x, y in zip(a["initial"][key], b["initial"][key])
                ):
                    raise ValueError(f"Unpaired initial {key}: episode={episode} repeat={repeat}")
            pairs.append({
                "episode": episode, "scene_seed": a["seed"], "policy_repeat_seed": repeat,
                "recovery_training_episode": episode in trained_episodes,
                "control_success": a["success"], "recovery_success": b["success"],
                "control_actions": a["actions_executed"], "recovery_actions": b["actions_executed"],
                "control_approach": a["approach_metrics"], "recovery_approach": b["approach_metrics"],
                "control_topp_events": a["topp_events"], "recovery_topp_events": b["topp_events"],
            })

    def group(rows):
        successes = {branch: sum(row[f"{branch}_success"] for row in rows)
                     for branch in ("control", "recovery")}
        discordant = {
            "recovery_only": sum(row["recovery_success"] and not row["control_success"] for row in rows),
            "control_only": sum(row["control_success"] and not row["recovery_success"] for row in rows),
        }
        metrics = {}
        for step in ("32", "40", "48", "56", "64"):
            matched = [row for row in rows if all(step in row[f"{b}_approach"]
                                                    for b in ("control", "recovery"))]
            if not matched:
                continue
            metrics[step] = {"paired_count": len(matched)}
            for metric in ("path_error_cm", "grasp_distance_cm"):
                metrics[step][metric] = {
                    branch: [statistics.mean(row[f"{branch}_approach"][step][metric][side]
                                             for row in matched) for side in range(2)]
                    for branch in ("control", "recovery")
                }
        return {"pairs": len(rows), "successes": successes, "discordant": discordant,
                "paired_approach_means": metrics}

    groups = {"all": group(pairs)}
    for trained in (True, False):
        rows = [row for row in pairs if row["recovery_training_episode"] == trained]
        if rows:
            groups["recovery_train" if trained else "other_train"] = group(rows)
    return {
        "episodes": episodes, "policy_repeat_seeds": repeats, "groups": groups,
        "per_episode": {str(e): group([row for row in pairs if row["episode"] == e]) for e in episodes},
        "pairs": pairs,
        "note": ("Policy seeds are paired by repeat/episode/chunk; repeats are not independent scenes. "
                 "Path error is nearest geometric distance to the expert approach path, not phase-aligned. "
                 "Approach means exclude pairs where either rollout has already ended."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if (min(args.episodes + args.repeats) < 0 or len(set(args.episodes)) != len(args.episodes)
            or len(set(args.repeats)) != len(args.repeats)):
        parser.error("Episodes and repeats must be distinct nonnegative integers")
    root = args.root.resolve(strict=True)
    checkpoints = {name: getattr(args, name).resolve(strict=True) for name in ("control", "recovery")}
    candidates = json.loads(args.candidates.read_text())
    trained = {row["episode"] for row in candidates["cases"] if row["passed"]}
    result = summarize(root, checkpoints, args.episodes, args.repeats, trained)
    with (root / "comparison.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["groups"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
