#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ab="${AB_DIR:-/llm/models/HOST/robotwin_dual_recovery_round1/ab_retry_20261125_nofilefix}"
out="${ROLLOUT_DIR:-/llm/models/HOST/robotwin_dual_recovery_round1/paired_repeats}"
data=/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117
archive=/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip
candidates=/llm/models/HOST/robotwin_dual_recovery_round1/native_candidates/summary.json
robotwin=/llm/zhuyong/RoboTwin
port="${HOST_ROBOTWIN_PORT:-18084}"
episodes=(0 1 2 3 4 5 6 7 8 9)
repeats=(0 1 2)

if [[ $# != 0 ]]; then
    echo "Usage: bash $0" >&2
    exit 2
fi
source /root/miniforge3/etc/profile.d/conda.sh
ulimit -Sn 65536
ab="$(realpath -e "$ab")"
export LINGBOT_VLA_ROOT=/llm/zhuyong/vla/lingbot-vla
export XFORMERS_DISABLED=1 DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1
export DIFFSYNTH_MODEL_BASE_PATH=/llm/models/HOST/diffsynth
export HF_HOME=/llm/models/HOST/.cache/huggingface TORCH_HOME=/llm/models/HOST/.cache/torch
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MESA_VK_DEVICE_SELECT=8086:e210 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
export VK_ADD_LAYER_PATH="$robotwin/vk_layer_no_device_clock" VK_INSTANCE_LAYERS=VK_LAYER_robotwin_no_device_clock
export ROBOTWIN_CAMERA_SHADER=default ROBOTWIN_CAMERA_NEAR=0.02 ROBOTWIN_LIFT_POT_MODEL_ID=0 ROBOTWIN_EXPERT_CHECK=0

stop_server() {
    if [[ -n ${server:-} ]]; then
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
render_bus="$(vulkaninfo 2>/dev/null | awk '$1 == "pciBus" {print $3}')"
if [[ "$render_bus" != 204 ]]; then
    echo "Expected Vulkan renderer on 0000:cc:00.0 (bus 204), got: ${render_bus:-none}" >&2
    exit 1
fi
for branch in control recovery; do
    [[ -f "$ab/$branch/step_8154/complete.json" ]] || {
        echo "Missing completed $branch checkpoint" >&2; exit 1;
    }
done
if [[ -e "$out/comparison.json" ]]; then
    echo "Comparison already exists: $out/comparison.json" >&2
    exit 1
fi
if [[ -e "$out" && ! -f "$out/manifest.json" ]]; then
    echo "Output exists without a manifest: $out. Choose a new ROLLOUT_DIR." >&2
    exit 1
fi
mkdir -p "$out"
conda activate HOST_Policy
python - "$out" "$ab" "$data" "$candidates" "$archive" "$robotwin" "${episodes[*]}" "${repeats[*]}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

out, ab, data, candidates, archive, robotwin = (Path(arg).resolve(strict=True) for arg in sys.argv[1:7])
episodes, repeats = ([int(x) for x in arg.split()] for arg in sys.argv[7:9])
files = [
    Path("run_robotwin_xpu_paired_repeats.sh").resolve(),
    Path("policy_training/scripts/evaluate_robotwin_xpu_execution.py").resolve(),
    Path("policy_training/scripts/evaluate_robotwin_xpu_recovery.py").resolve(),
    Path("policy_training/scripts/summarize_robotwin_xpu_paired_rollouts.py").resolve(),
    Path("deploy/host_robotwin_policy.py").resolve(), candidates,
    data / "train/robotwin_aloha_joint_video_paths.json",
    robotwin / "policy/host_wrapper.py", robotwin / "envs/lift_pot.py",
    robotwin / "task_config/demo_clean.yml",
]
for episode in episodes:
    directory = data / "train/lift_pot" / f"episode{episode}"
    files += [directory / "source.json", directory / "instruction.txt"]
for branch in ("control", "recovery"):
    checkpoint = ab / branch / "step_8154"
    files += [checkpoint / "complete.json", checkpoint / "config.yaml",
              checkpoint / "checkpoints/weights/step_008154.pt"]
members = ["aloha-agilex_clean_50/seed.txt"]
for episode in set(episodes + [3]):
   members += [f"aloha-agilex_clean_50/data/episode{episode}.hdf5",
               f"aloha-agilex_clean_50/instructions/episode{episode}.json"]
with ZipFile(archive) as source:
   entries = {name: [source.getinfo(name).CRC, source.getinfo(name).file_size]
              for name in sorted(members)}
manifest = {
   "ab": str(ab), "data": str(data), "archive": str(archive), "archive_entries_crc_size": entries,
   "episodes": episodes, "policy_repeat_seeds": repeats,
    "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
}
path = out / "manifest.json"
if path.exists():
    if json.loads(path.read_text()) != manifest:
        raise ValueError("Inputs or planned cases differ from the existing manifest")
else:
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
print(f"Plan: {len(episodes)} scenes x {len(repeats)} seeds x 2 branches = {len(episodes)*len(repeats)*2} rollouts")
PY

mkdir -p "$out/logs"
for branch in control recovery; do
    weights="$ab/$branch/step_8154"
    for repeat in "${repeats[@]}"; do
        for ((batch=0; batch<${#episodes[@]}; batch+=5)); do
            batch_episodes=("${episodes[@]:batch:5}")
            pending=()
            for episode in "${batch_episodes[@]}"; do
                directory="$out/$branch/repeat$repeat/episode$episode"
                if [[ -f "$directory/summary.json" && -f "$directory/episode$episode.json" ]]; then
                    echo "Already completed: $branch repeat=$repeat episode=$episode"
                elif [[ -e "$directory" || -e "$directory.log" || -L "$directory" || -L "$directory.log" ]]; then
                    echo "Incomplete output: $directory. Inspect its directory and log before resuming." >&2
                    exit 1
                else
                    pending+=("$episode")
                fi
            done
            if [[ ${#pending[@]} == 0 ]]; then continue; fi
            if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
                echo "Port $port is already in use; set HOST_ROBOTWIN_PORT to a free port." >&2
                exit 1
            fi
            conda activate HOST_Policy
            server_log="$(mktemp "$out/logs/server_${branch}_${repeat}_${batch}_XXXXXX.log")"
            PYTHONPATH="$PWD/policy_training:$LINGBOT_VLA_ROOT" \
                python -u deploy/host_robotwin_policy.py --checkpoint-dir "$weights" \
                --dataset-name robotwin_aloha_joint --views head_camera,wrist_camera \
                --device xpu:0 --text-device cpu --execute-steps 8 --diffusion-steps 1 \
                --deterministic --host 127.0.0.1 --port "$port" > "$server_log" 2>&1 &
            server=$!
            for ((attempt=0; attempt<150; attempt++)); do
                if ! kill -0 "$server" 2>/dev/null; then tail -n 30 "$server_log"; exit 1; fi
                if ss -H -ltnp "sport = :$port" | grep -Fq "pid=$server,"; then break; fi
                sleep 2
            done
            if ! ss -H -ltnp "sport = :$port" | grep -Fq "pid=$server,"; then
                echo "Policy server did not become ready; inspect $server_log" >&2; exit 1
            fi
            conda activate robotwin_test
            for episode in "${pending[@]}"; do
                directory="$out/$branch/repeat$repeat/episode$episode"
                mkdir -p "$out/$branch/repeat$repeat"
                echo "=== $branch repeat=$repeat episode=$episode ==="
                PYTHONPATH="$robotwin:$LINGBOT_VLA_ROOT" \
                    python -u policy_training/scripts/evaluate_robotwin_xpu_execution.py --mode model \
                    --archive "$archive" --prepared-dir "$data" --output-dir "$directory" \
                    --port "$port" --expected-checkpoint "$weights" --policy-seed "$repeat" \
                    --episodes "$episode" --approach-metrics > "$directory.log" 2>&1 || {
                        echo "Rollout failed; inspect $directory.log and $server_log" >&2; exit 1;
                    }
            done
            stop_server
        done
    done
done
conda activate robotwin_test
python -u policy_training/scripts/summarize_robotwin_xpu_paired_rollouts.py \
    --root "$out" --control "$ab/control/step_8154" --recovery "$ab/recovery/step_8154" \
    --candidates "$candidates" --episodes "${episodes[@]}" --repeats "${repeats[@]}"
echo "Comparison: $out/comparison.json"
