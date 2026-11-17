"""Physical-unit action diagnostics shared by periodic and follow-up evaluations."""
import statistics

import numpy as np

from evaluate_robotwin_xpu_openloop import ARM_COLUMNS, GRIPPER_COLUMNS, chunk_metrics


def motion_group(hold: float) -> str:
    if not np.isfinite(hold) or hold < 0:
        raise ValueError("hold MAE must be finite and nonnegative")
    return "static" if hold < 0.05 else "large" if hold >= 0.2 else "medium"


def action_diagnostic(prediction: np.ndarray, qpos: np.ndarray, frame: int) -> dict:
    prediction = np.asarray(prediction, dtype=float)
    if (prediction.ndim != 2 or prediction.shape[1] != 14 or not len(prediction)
            or qpos.ndim != 2 or qpos.shape[1] != 14
            or not np.isfinite(prediction).all() or not np.isfinite(qpos).all()
            or frame < 0 or frame + 1 >= len(qpos)):
        raise ValueError("Expected finite [K,14] actions and valid [T,14] expert qpos")
    horizon = len(prediction)
    indices = np.minimum(np.arange(frame + 1, frame + 1 + horizon), len(qpos) - 1)
    target = qpos[indices]
    reference = qpos[frame]
    metrics = chunk_metrics(prediction, qpos, frame)
    displacement = prediction[:, ARM_COLUMNS] - reference[ARM_COLUMNS]
    row = {
        "motion_group": motion_group(metrics["mae_hold"]),
        "mae_model": metrics["mae_model"],
        "mae_hold": metrics["mae_hold"],
        "predicted_offset": float(np.abs(displacement).mean()),
        "gripper_mae": float(np.abs(prediction[:, GRIPPER_COLUMNS] - target[:, GRIPPER_COLUMNS]).mean()),
        "prediction": prediction.tolist(),
        "reference_qpos": reference.tolist(),
        "current_expert": target.tolist(),
        "current_target_padded": frame + horizon >= len(qpos),
        "next_expert": None,
        "next_mae": None,
        "next_current_expert_mae": None,
        "closer_to_next": None,
        "next_direction_cosine": None,
    }
    # Do not let end padding masquerade as evidence of anticipating the next chunk.
    if frame + 2 * horizon < len(qpos):
        next_target = qpos[frame + horizon + 1:frame + 2 * horizon + 1]
        next_delta = next_target[:, ARM_COLUMNS] - reference[ARM_COLUMNS]
        norm = float(np.linalg.norm(displacement) * np.linalg.norm(next_delta))
        next_error = float(np.abs(prediction[:, ARM_COLUMNS] - next_target[:, ARM_COLUMNS]).mean())
        row.update(
            next_expert=next_target.tolist(),
            next_mae=next_error,
            next_current_expert_mae=float(np.abs(
                next_target[:, ARM_COLUMNS] - target[:, ARM_COLUMNS]).mean()),
            closer_to_next=next_error < metrics["mae_model"],
            next_direction_cosine=float(np.sum(displacement * next_delta) / norm) if norm > 0 else None,
        )
    return row


def summarize_motion(rows: list[dict]) -> dict:
    result = {}
    for group in ("static", "medium", "large"):
        subset = [row for row in rows if row["motion_group"] == group]
        if not subset:
            result[group] = {"count": 0, "final_pass": None, "smoke_pass": None}
            continue
        mean = lambda key: statistics.mean(row[key] for row in subset)
        ratio = mean("mae_model") / mean("mae_hold") if mean("mae_hold") > 0 else None
        ratios = [row["mae_model"] / row["mae_hold"] for row in subset if row["mae_hold"] > 0]
        offset = mean("predicted_offset")
        next_rows = [row for row in subset if row["next_mae"] is not None]
        informative = [row for row in next_rows if row["next_current_expert_mae"] > 1e-8]
        summary = {
            "count": len(subset), "mae_model": mean("mae_model"), "mae_hold": mean("mae_hold"),
            "predicted_offset": offset, "gripper_mae": mean("gripper_mae"),
            "model_hold_ratio": ratio,
            "ratio_median": statistics.median(ratios) if ratios else None,
            "worse_than_hold_fraction": statistics.mean(row["mae_model"] > row["mae_hold"] for row in subset),
            "offset_within_hold_plus_0_02_fraction": statistics.mean(
                row["predicted_offset"] <= row["mae_hold"] + 0.02 for row in subset),
            "next_comparable_count": len(next_rows),
            "next_distinct_expert_count": len(informative),
            "closer_to_next_distinct_expert_fraction": statistics.mean(
                row["closer_to_next"] for row in informative) if informative else None,
            "closer_to_next_fraction": statistics.mean(row["closer_to_next"] for row in next_rows) if next_rows else None,
            "next_mae": statistics.mean(row["next_mae"] for row in next_rows) if next_rows else None,
            "paired_current_mae": statistics.mean(row["mae_model"] for row in next_rows) if next_rows else None,
            "next_direction_cosine": statistics.mean(
                row["next_direction_cosine"] for row in next_rows if row["next_direction_cosine"] is not None
            ) if any(row["next_direction_cosine"] is not None for row in next_rows) else None,
        }
        # Primary thresholds explicitly confirmed for this diagnostic. Other draft
        # criteria remain reported metrics, rather than silently becoming hard gates.
        summary["final_pass"] = offset <= 0.025 if group == "static" else (
            ratio <= 0.5 if group == "large" else None)
        summary["smoke_pass"] = offset <= 0.04 if group == "static" else None
        if group == "large":
            summary["draft_checks"] = {
                "smoke": {
                    "group_ratio_at_most_0_7": ratio <= 0.7,
                    "median_ratio_at_most_0_7": summary["ratio_median"] <= 0.7,
                    "worse_than_hold_fraction_at_most_0_25": summary["worse_than_hold_fraction"] <= 0.25,
                },
                "final": {
                    "median_ratio_at_most_0_5": summary["ratio_median"] <= 0.5,
                    "worse_than_hold_fraction_at_most_0_1": summary["worse_than_hold_fraction"] <= 0.1,
                },
            }
        elif group == "medium":
            summary["draft_checks"] = {
                "smoke": {"group_ratio_at_most_1": ratio <= 1},
                "final": {"group_ratio_at_most_0_7": ratio <= 0.7},
            }
        else:
            summary["draft_checks"] = {
                "smoke": {
                    "offset_allowance_fraction_at_least_0_75": summary["offset_within_hold_plus_0_02_fraction"] >= 0.75,
                    "mae_at_most_0_03": mean("mae_model") <= 0.03,
                },
                "final": {
                    "offset_allowance_fraction_at_least_0_9": summary["offset_within_hold_plus_0_02_fraction"] >= 0.9,
                    "mae_at_most_0_02": mean("mae_model") <= 0.02,
                },
            }
        result[group] = summary
    return result
