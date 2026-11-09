#!/usr/bin/env bash
# Paired quality check: step_204 vs step_404, identical samples/seeds and masked feedback.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536
if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

BEFORE=/llm/models/HOST/validation/rms_feedback_short_resume_20261106/resume/step_204
AFTER="${AFTER:-/llm/models/HOST/robotwin_feedback_long_20261106_143530/train/step_404}"
OUTPUT="${OUTPUT:-/llm/models/HOST/validation/feedback_quality_$(date +%Y%m%d_%H%M%S)}"
DATA=/llm/datasets/HOST/robotwin_overfit4_rms
HELDOUT=/llm/zhuyong/RoboTwin/data/click_bell/aloha-agilex_clean
if [[ -e "$OUTPUT" ]]; then
    echo "Use a new OUTPUT directory: ${OUTPUT}" >&2
    exit 1
fi
for checkpoint in "$BEFORE" "$AFTER"; do
    if [[ ! -f "${checkpoint}/complete.json" ]]; then
        echo "Incomplete checkpoint: ${checkpoint}" >&2
        exit 1
    fi
done
mkdir -p "$OUTPUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export XFORMERS_DISABLED=1

run() {
    local name="$1"; shift
    echo "==== $(date '+%F %T') ${name}" | tee -a "${OUTPUT}/run.log"
    "$@" 2>&1 | tee "${OUTPUT}/${name}.log"
}

for label in after before; do
    checkpoint="$AFTER"
    if [[ "$label" == before ]]; then checkpoint="$BEFORE"; fi
    run "${label}_openloop" python policy_training/scripts/evaluate_robotwin_xpu_openloop.py \
        --checkpoint-dir "$checkpoint" --data-dir "$DATA" --split train \
        --heldout-dir "$HELDOUT" --max-chunks 6 --seed 0 \
        --output-dir "${OUTPUT}/${label}_openloop"
    run "${label}_video" python policy_training/scripts/evaluate_robotwin_xpu_video.py \
        --checkpoint-dir "$checkpoint" --data-dir "$DATA" --split train \
        --heldout-dir "$HELDOUT" --max-chunks 6 --seed 0 --strips-per-episode 2 \
        --output-dir "${OUTPUT}/${label}_video"
done

python - "$OUTPUT" <<'PY'
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
def load(name, file="summary.json"):
    return json.loads((root / name / file).read_text())

def check_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            check_finite(item)
    elif isinstance(value, list):
        for item in value:
            check_finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite evaluation result: {value}")

for kind in ("openloop", "video"):
    before = load(f"before_{kind}", "cases.json")
    after = load(f"after_{kind}", "cases.json")
    signature = lambda rows: [(row["group"], row["case"], row["t"]) for row in rows]
    if not before or signature(before) != signature(after):
        raise ValueError(f"Unpaired {kind} evaluation samples")
    check_finite(before)
    check_finite(after)

actions = {label: load(f"{label}_openloop") for label in ("before", "after")}
videos = {label: load(f"{label}_video") for label in ("before", "after")}
comparison = {"scope": "paired_openloop_quality_not_closed_loop", "seed": 0, "max_chunks": 6,
              "actions": actions, "videos": videos, "action_change": {}, "video_change": {}}
for group in ("seen", "heldout", "wrong_demo"):
    old, new = actions["before"][group], actions["after"][group]
    comparison["action_change"][group] = {
        "chunks": new["chunks"],
        "path_mae_before": old["path_mae_model"], "path_mae_after": new["path_mae_model"],
        "path_mae_hold": new["path_mae_hold"],
        "improvement_percent": 100 * (old["path_mae_model"] - new["path_mae_model"]) / old["path_mae_model"],
        "beats_hold": new["path_mae_model"] < new["path_mae_hold"],
        "chunks_worse_than_hold": new["path_chunks_worse_than_hold"],
    }
for group in ("seen", "heldout"):
    old, new = videos["before"][group], videos["after"][group]
    comparison["video_change"][group] = {
        view: {"psnr_before": old["pred_span24"][view], "psnr_after": new["pred_span24"][view],
               "psnr_copy": new["copy_span24"][view],
               "beats_copy": new["pred_span24"][view] > new["copy_span24"][view]}
        for view in new["pred_span24"]
    }
check_finite(comparison)
(root / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
print(json.dumps({key: comparison[key] for key in ("action_change", "video_change")}, indent=2))
print(f"Results: {root / 'comparison.json'}")
PY
