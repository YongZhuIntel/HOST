#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
run="${RUN_DIR:-/llm/models/HOST/robotwin_dagger_round1}"
if [[ ${1:-} == all ]]; then
    if [[ $# != 1 ]]; then
        echo "Usage: bash $0 all" >&2
        exit 2
    fi
    if [[ -e "$run" || -L "$run" ]]; then
        echo "Output already exists: $run. Set RUN_DIR to a new path or run the remaining stages individually." >&2
        exit 1
    fi
    export RUN_DIR="$run"
    for stage in collect prepare train evaluate; do
        printf '\n=== DAgger: %s (%s) ===\n' "$stage" "$RUN_DIR"
        bash "${BASH_SOURCE[0]##*/}" "$stage" || {
            status=$?
            echo "DAgger stage '$stage' failed (exit $status). Outputs retained in $RUN_DIR." >&2
            exit "$status"
        }
    done
    printf '\nDAgger comparison: %s/ab/comparison.json\n' "$RUN_DIR"
    exit 0
fi

source /root/miniforge3/etc/profile.d/conda.sh
ulimit -Sn 65536

base=/llm/models/HOST/robotwin_tail_sampling_20261120_manual
checkpoint="$base/train/step_7154"
data=/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117
archive=/llm/datasets/HOST/robotwin_raw/dataset/lift_pot/aloha-agilex_clean_50.zip
port="${HOST_ROBOTWIN_PORT:-18084}"
scripts=policy_training/scripts
robotwin=/llm/zhuyong/RoboTwin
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

# Long single-process rollouts hard-hung the host (BMC CATERR) twice. Keep the SAPIEN renderer
# alone on the second B60 (Mesa picks the last 8086:e210 match), the policy on xpu:0 (36:00.0) and
# the cached-per-instruction text encoder on the CPU, and restart the simulator every few episodes.
render_bus="$(vulkaninfo 2>/dev/null | awk '$1 == "pciBus" {print $3}')"
if [[ ${1:-} =~ ^(collect|evaluate)$ && "$render_bus" != 204 ]]; then
    echo "Expected Vulkan to render only on 0000:cc:00.0 (bus 204), got: ${render_bus:-none}" >&2
    exit 1
fi
episodes_per_process="${DAGGER_EPISODES_PER_PROCESS:-5}"

rollout() {
    local weights="$1" output="$2" episodes=($3) chunks=() i; shift 3
    [[ -f "$weights/complete.json" && ! -e "$output" && ! -e "$output.chunks" && ! -e "$output.server.log" ]]
    [[ -z $(ss -H -ltn "sport = :$port") ]]
    conda activate HOST_Policy
    PYTHONPATH="$PWD/policy_training:$LINGBOT_VLA_ROOT" \
        python -u deploy/host_robotwin_policy.py --checkpoint-dir "$weights" \
        --dataset-name robotwin_aloha_joint --views head_camera,wrist_camera \
        --device xpu:0 --text-device cpu --execute-steps 8 --diffusion-steps 1 \
        --host 127.0.0.1 --port "$port" > "$output.server.log" 2>&1 &
    server=$!
    for ((i=0; i<150; i++)); do
        if ! kill -0 "$server" 2>/dev/null; then tail -n 30 "$output.server.log"; return 1; fi
        if ss -H -ltnp "sport = :$port" | grep -Fq "pid=$server,"; then break; fi
        sleep 2
    done
    ss -H -ltnp "sport = :$port" | grep -Fq "pid=$server,"
    conda activate robotwin_test
    mkdir "$output.chunks"
    for ((i=0; i<${#episodes[@]}; i+=episodes_per_process)); do
        chunks+=("$output.chunks/$i")
        PYTHONPATH="$robotwin:$LINGBOT_VLA_ROOT" \
            python -u "$scripts/evaluate_robotwin_xpu_execution.py" --mode model \
            --archive "$archive" --prepared-dir "$data" --output-dir "$output.chunks/$i" \
            --port "$port" --expected-checkpoint "$weights" \
            --episodes "${episodes[@]:i:episodes_per_process}" "$@"
    done
    stop_server
    python - "$output" "${chunks[@]}" <<'PY'
import json
import sys
from pathlib import Path

output, *chunks = map(Path, sys.argv[1:])
summaries = [json.loads((chunk / "summary.json").read_text()) for chunk in chunks]
merged = {key: value for key, value in summaries[0].items() if key != "episodes"}
if any({key: value for key, value in s.items() if key != "episodes"} != merged for s in summaries):
    raise ValueError("Rollout chunks disagree on run metadata")
merged["episodes"] = [row for s in summaries for row in s["episodes"]]
output.mkdir()
for chunk, summary in zip(chunks, summaries, strict=True):
    for row in summary["episodes"]:
        (chunk / f"episode{row['episode']}.json").rename(output / f"episode{row['episode']}.json")
    (chunk / "summary.json").unlink()
    chunk.rmdir()
chunks[0].parent.rmdir()
(output / "summary.json").write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n")
PY
}

case "${1:-}" in
    collect)
        shift
        mkdir "$run"
        if [[ $# == 0 ]]; then set -- $(seq 0 44); fi
        rollout "$checkpoint" "$run/prefix" "$*" --max-actions 48
        conda activate robotwin_test
        PYTHONPATH="$robotwin" \
            python -u "$scripts/evaluate_robotwin_xpu_mplib_recovery.py" \
            --run-dir "$base" --prefix-dir "$run/prefix" --output-dir "$run/candidates" \
            2>&1 | tee "$run/candidates.log"
        ;;
    prepare)
        conda activate HOST_Policy
        python -u "$scripts/prepare_robotwin_xpu_recovery_data.py" \
            --base "$data" --candidates "$run/candidates" --output "$run/augmented"
        ;;
    train)
        augmented="$run/augmented"
        [[ "$augmented" != "$data" && -f "$augmented/data_validation_report.json" ]]
        mkdir "$run/ab"
        conda activate HOST_Policy
        for branch in control recovery; do
            branch_data="$data"; extra=()
            if [[ "$branch" == recovery ]]; then branch_data="$augmented"; extra+=(--allow-data-change); fi
            python -u "$scripts/train_robotwin_xpu_stage1.py" \
                --resume "$checkpoint" --data-dir "$branch_data" --output-dir "$run/ab/$branch" \
                --max-steps 8154 --save-every-updates 250 --gradient-accumulation-steps 4 \
                --learning-rate 0.0001 --action-mode qpos_delta --qpos-delta-clip 5.0 \
                --qpos-encoder-init random --proprio-lr-scale 1.0 --max-action-loss 10000 \
                --max-skipped-microbatches 8 --action-noise-sampling-shift 5.0 \
                --video-progress-keys mask --fixed-chunk-span --trainable-checkpoint \
                --activation-offload --device xpu:0 --sample-episode-tail --reset-data-sampler \
                --balance-recovery-tasks \
                "${extra[@]}" 2>&1 | tee "$run/ab/$branch.log"
        done
        ;;
    evaluate)
        ab="${AB_DIR:-$run/ab}"
        for branch in control recovery; do
            rollout "$ab/$branch/step_8154" "$ab/eval_$branch" "0 1 2" --approach-metrics
        done
        python - "$ab" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
control, recovery = (
    json.loads((root / f"eval_{branch}" / "summary.json").read_text())["episodes"]
    for branch in ("control", "recovery")
)
pairs = []
for a, b in zip(control, recovery, strict=True):
    keys = ("episode", "seed", "instruction", "model_id")
    if any(a[key] != b[key] for key in keys):
        raise ValueError("Mismatched rollout pair")
    x, y = a["approach_metrics"], b["approach_metrics"]
    pairs.append({
        "episode": a["episode"], "seed": a["seed"],
        "control_success": a["success"], "recovery_success": b["success"],
        "control": x, "recovery": y,
        "delta_cm_recovery_minus_control": {
            step: {
                metric: [right - left for left, right in zip(x[step][metric], y[step][metric], strict=True)]
                for metric in x[step]
            } for step in sorted(x.keys() & y.keys(), key=int)
        },
    })
with (root / "comparison.json").open("x") as f:
    json.dump(pairs, f, indent=2, allow_nan=False)
    f.write("\n")
PY
        ;;
    *)
        echo "Usage: bash $0 all | collect [episode ...] | prepare | train | evaluate" >&2
        exit 2
        ;;
esac
