#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

source_run="${SOURCE_RUN_DIR:-/llm/models/HOST/robotwin_dagger_round1_retry_20261124_1014}"
run="${DUAL_RUN_DIR:-/llm/models/HOST/robotwin_dual_recovery_round1}"
robotwin=/llm/zhuyong/RoboTwin
source /root/miniforge3/etc/profile.d/conda.sh
conda activate robotwin_test
export PYTHONPATH="$robotwin"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MESA_VK_DEVICE_SELECT=8086:e210 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VK_ADD_LAYER_PATH="$robotwin/vk_layer_no_device_clock" VK_INSTANCE_LAYERS=VK_LAYER_robotwin_no_device_clock
export ROBOTWIN_CAMERA_SHADER=default ROBOTWIN_CAMERA_NEAR=0.02 ROBOTWIN_LIFT_POT_MODEL_ID=0 ROBOTWIN_EXPERT_CHECK=0

if [[ ${1:-} != collect || $# != 1 ]]; then
    echo "Usage: bash $0 collect" >&2
    exit 2
fi
render_bus="$(vulkaninfo 2>/dev/null | awk '$1 == "pciBus" {print $3}')"
if [[ "$render_bus" != 204 ]]; then
    echo "Expected Vulkan renderer on 0000:cc:00.0 (bus 204), got: ${render_bus:-none}" >&2
    exit 1
fi
mkdir -p "$run/cases"
python - "$source_run" "$run" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, run = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
inputs = [source / "candidates/summary.json", source / "prefix/summary.json",
          Path("policy_training/scripts/evaluate_robotwin_xpu_dual_recovery.py").resolve(),
          Path("policy_training/scripts/evaluate_robotwin_xpu_mplib_recovery.py").resolve()]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
rows = json.loads(inputs[0].read_text())["cases"]
cases = [f"{r['episode']}:{r['step']}" for r in rows if r.get("suffix_success")]
if not cases or len(set(cases)) != len(cases):
    raise ValueError("No unique accepted source cases")
manifest = {"source_run": str(source), "inputs_sha256": hashes, "cases": cases}
path = run / "manifest.json"
if path.exists():
    if json.loads(path.read_text()) != manifest:
        raise ValueError("Inputs or case list changed since this run was started")
else:
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
print(f"Processing {len(cases)} previously accepted states, one simulator process per case")
PY

mapfile -t cases < <(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["cases"],sep="\n")' "$run/manifest.json")
for case_id in "${cases[@]}"; do
    if [[ ! "$case_id" =~ ^[0-9]+:(40|48)$ ]]; then
        echo "Unexpected case ID: $case_id" >&2; exit 1
    fi
    name="${case_id/:/_}"
    output="$run/cases/$name"
    if [[ -d "$output" && -f "$output/summary.json" ]]; then
        echo "Already completed: $case_id"
        continue
    fi
    if [[ -e "$output" || -e "$output.log" ]]; then
        echo "Incomplete output for $case_id: $output. Inspect it before manually removing this case and its log." >&2
        exit 1
    fi
    echo "=== $case_id ==="
    python -u policy_training/scripts/evaluate_robotwin_xpu_dual_recovery.py \
        --run-dir "$source_run" --output-dir "$output" --cases "$case_id" \
        > "$output.log" 2>&1 || {
            echo "Case $case_id failed; inspect $output.log. Nothing was merged." >&2
            exit 1
        }
done

python - "$source_run" "$run" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

source, run = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
manifest = json.loads((run / "manifest.json").read_text())
if str(source) != manifest["source_run"] or any(
    hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
    for path, digest in manifest["inputs_sha256"].items()
):
    raise ValueError("Inputs changed during collection")
final, pending = run / "candidates", run / "candidates.pending"
if final.exists() or pending.exists():
    raise FileExistsError("Merged output already exists or an earlier merge is incomplete")
rows = []
for case in manifest["cases"]:
    episode, step = map(int, case.split(":"))
    directory = run / "cases" / case.replace(":", "_")
    summary = json.loads((directory / "summary.json").read_text())
    if summary["source_run"] != str(source) or len(summary["cases"]) != 1:
        raise ValueError(f"Invalid source or case count: {directory}")
    row = summary["cases"][0]
    if (row["episode"], row["step"]) != (episode, step):
        raise ValueError(f"Incorrect case: {directory}")
    if row["passed"] and (row["status"] != "accepted" or not row["suffix_success"]
                          or not (directory / f"episode{episode}_step{step}.npz").is_file()):
        raise ValueError(f"Incomplete accepted case: {directory}")
    rows.append(row)
pending.mkdir()
for row in rows:
    if row["passed"]:
        name = f"episode{row['episode']}_step{row['step']}.npz"
        os.link(run / "cases" / f"{row['episode']}_{row['step']}" / name, pending / name)
        row["candidate"] = str(final / name)
with (pending / "summary.json").open("x") as stream:
    json.dump({"source_run": str(source), "cases": rows, "passed": sum(r["passed"] for r in rows),
               "expert_frame_policy": "last completed expert target; constant during each transition"},
              stream, indent=2, allow_nan=False)
    stream.write("\n")
pending.rename(final)
print(f"Merged {len(rows)} cases; {sum(r['passed'] for r in rows)} passed: {final}")
PY
