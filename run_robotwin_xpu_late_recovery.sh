#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

stage="${1:-all}"
if [[ $# -gt 1 || ! "$stage" =~ ^(all|prepare|collect)$ ]]; then
    echo "Usage: bash $0 [all|prepare|collect]" >&2
    exit 2
fi

source_root="${LATE_ROLLOUT_ROOT:-/llm/models/HOST/robotwin_dual_recovery_round1/paired_repeats/recovery}"
run="${LATE_RUN_DIR:-/llm/models/HOST/robotwin_late_gripper_recovery_20261201/batch}"
episodes="${LATE_EPISODES:-0 1 2 3 4 5 6 7 8 9}"
repeats="${LATE_REPEATS:-0 1 2}"
steps="${LATE_STEPS:-64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80}"
max_goals="${LATE_MAX_GOALS:-0}"
case_timeout="${LATE_CASE_TIMEOUT_SECONDS:-900}"
robotwin=/llm/zhuyong/RoboTwin
source /root/miniforge3/etc/profile.d/conda.sh
conda activate robotwin_test
export PYTHONPATH="$robotwin"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MESA_VK_DEVICE_SELECT=8086:e210 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VK_ADD_LAYER_PATH="$robotwin/vk_layer_no_device_clock" VK_INSTANCE_LAYERS=VK_LAYER_robotwin_no_device_clock
export ROBOTWIN_CAMERA_SHADER=default ROBOTWIN_CAMERA_NEAR=0.02 ROBOTWIN_LIFT_POT_MODEL_ID=0 ROBOTWIN_EXPERT_CHECK=0

if [[ ! "$max_goals" =~ ^(0|[1-9][0-9]*)$ || ! "$case_timeout" =~ ^[1-9][0-9]*$ ]]; then
    echo "LATE_MAX_GOALS must be nonnegative and LATE_CASE_TIMEOUT_SECONDS must be positive." >&2
    exit 2
fi
mkdir -p "$run/cases"
run="$(realpath -e "$run")"
source_root="$(realpath -e "$source_root")"
python - "$source_root" "$run" "$episodes" "$repeats" "$steps" "$max_goals" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, run = map(Path, sys.argv[1:3])
def numbers(text, lower, upper):
    values = [int(value) for value in text.split()]
    if not values or len(set(values)) != len(values) or any(not lower <= value <= upper for value in values):
        raise ValueError(f"Invalid selection: {text}")
    return sorted(values)

episodes = numbers(sys.argv[3], 0, 9)
repeats = numbers(sys.argv[4], 0, 2)
steps = numbers(sys.argv[5], 64, 80)
max_goals = int(sys.argv[6])
data = Path("/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117")
archive = Path("/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip")
inputs = {archive.resolve(strict=True)}
inputs.update(Path(path).resolve(strict=True) for path in [
    "run_robotwin_xpu_late_recovery.sh", "policy_training/scripts/evaluate_robotwin_xpu_late_recovery.py",
    "policy_training/scripts/evaluate_robotwin_xpu_dual_recovery.py",
    "policy_training/scripts/evaluate_robotwin_xpu_mplib_recovery.py",
    "policy_training/scripts/evaluate_robotwin_xpu_execution.py",
    "policy_training/scripts/evaluate_robotwin_xpu_expert_tcp.py",
    "policy_training/scripts/evaluate_robotwin_xpu_recovery.py",
    "/llm/zhuyong/RoboTwin/envs/lift_pot.py", "/llm/zhuyong/RoboTwin/envs/_base_task.py",
    "/llm/zhuyong/RoboTwin/envs/robot/robot.py",
])
cases, skipped = [], {"not_reached": 0, "gripper_not_open": 0, "not_far": 0, "pot_moved": 0}
for repeat in repeats:
    for episode in episodes:
        path = (source / f"repeat{repeat}" / f"episode{episode}" / f"episode{episode}.json").resolve(strict=True)
        inputs.add(path)
        inputs.add((data / "train/lift_pot" / f"episode{episode}" / "source.json").resolve(strict=True))
        log = json.loads(path.read_text())
        if log["episode"] != episode or log["policy_repeat_seed"] != repeat or log["mode"] != "model":
            raise ValueError(f"Unexpected rollout metadata: {path}")
        for step in steps:
            if len(log["steps"]) < step:
                skipped["not_reached"] += 1
                continue
            state = log["steps"][step - 1]["after"]
            if min(state["qpos"][6], state["qpos"][13]) <= 0.45:
                skipped["gripper_not_open"] += 1
                continue
            if max(state["left_tcp_to_grasp"], state["right_tcp_to_grasp"]) < 0.06:
                skipped["not_far"] += 1
                continue
            if sum((a - b) ** 2 for a, b in zip(state["pot_pose"][:3], log["initial"]["pot_pose"][:3])) ** 0.5 > 0.005:
                skipped["pot_moved"] += 1
                continue
            cases.append({"id": f"repeat{repeat}_episode{episode}_step{step}",
                          "rollout": str(path), "episode": episode, "repeat": repeat, "step": step})
if not cases:
    raise ValueError(f"No eligible rollout states; skipped: {skipped}")
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {"source_root": str(source), "episodes": episodes, "repeats": repeats, "steps": steps,
            "max_goals": max_goals, "cases": cases, "skipped": skipped,
            "input_sha256": {str(path): sha(path) for path in sorted(inputs)}}
path = run / "manifest.json"
if path.exists():
    if json.loads(path.read_text()) != manifest:
        raise ValueError("Selection or inputs changed since preparation")
else:
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
print(f"Eligible cases: {len(cases)}; skipped: {skipped}")
PY

if [[ "$stage" == prepare ]]; then exit 0; fi
render_bus="$(vulkaninfo 2>/dev/null | awk '$1 == "pciBus" {print $3}')"
if [[ "$render_bus" != 204 ]]; then
    echo "Expected Vulkan renderer on 0000:cc:00.0 (bus 204), got: ${render_bus:-none}" >&2
    exit 1
fi
mapfile -t case_rows < <(python - "$run/manifest.json" <<'PY'
import json, sys
for case in json.load(open(sys.argv[1]))["cases"]:
    print(case["id"], case["rollout"], case["step"], sep="\t")
PY
)
for row in "${case_rows[@]}"; do
    IFS=$'\t' read -r name rollout step <<< "$row"
    output="$run/cases/$name"
    if [[ -f "$output/summary.json" ]]; then
        echo "Already completed: $name"
        continue
    fi
    if [[ -e "$output" || -e "$output.log" ]]; then
        echo "Incomplete output for $name; inspect $output and $output.log before retrying." >&2
        exit 1
    fi
    extra=()
    if (( max_goals > 0 )); then extra=(--max-goals "$max_goals"); fi
    echo "=== $name ==="
    timeout "$case_timeout" python -u policy_training/scripts/evaluate_robotwin_xpu_late_recovery.py \
        --rollout "$rollout" --step "$step" --output-dir "$output" "${extra[@]}" > "$output.log" 2>&1 || {
            status=$?
            echo "Case $name failed or timed out (exit $status); inspect $output.log." >&2
            exit "$status"
        }
done

python - "$run" <<'PY'
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
manifest = json.loads((run / "manifest.json").read_text())
for name, expected in manifest["input_sha256"].items():
    h = hashlib.sha256()
    with Path(name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Input changed during collection: {name}")
results = []
for case in manifest["cases"]:
    directory = run / "cases" / case["id"]
    row = json.loads((directory / "summary.json").read_text())
    if (row["rollout"] != case["rollout"] or row["episode"] != case["episode"]
            or row["step"] != case["step"]):
        raise ValueError(f"Case metadata mismatch: {directory}")
    if row["passed"]:
        if (row["status"] != "accepted" or row["frames"] > 30 or not row["suffix_success"]
                or not 24 <= row["suffix_frames"] <= 48 or max(row["final_distances_m"]) >= 0.01
                or min(row["minimum_physical_gripper"]) <= 0.45 or not (directory / "candidate.npz").is_file()):
            raise ValueError(f"Accepted case failed summary checks: {directory}")
    results.append({"case": case, **row})
summary = {"cases": results, "passed": sum(row["passed"] for row in results),
           "statuses": dict(Counter(row["status"] for row in results)),
           "note": "Accepted candidates are not a merged or training-ready dataset."}
path = run / "summary.json"
if path.exists():
    if json.loads(path.read_text()) != summary:
        raise ValueError("Existing batch summary differs")
else:
    with path.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
print(f"Completed {len(results)} cases; accepted {summary['passed']}: {path}")
PY
