#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
run="${DUAL_RUN_DIR:-/llm/models/HOST/robotwin_dual_recovery_round1}"
ab="${AB_DIR:-$run/ab}"
data=/llm/datasets/HOST/robotwin_prepared_per_horizon_rms_20261117
checkpoint=/llm/models/HOST/robotwin_tail_sampling_20261120_manual/train/step_7154

case "${1:-all}" in
    all)
        if [[ $# -gt 1 ]]; then echo "Usage: bash $0 [all]" >&2; exit 2; fi
        if [[ -e "$ab" || -L "$ab" ]]; then
            echo "Output already exists: $ab. Set AB_DIR to a new path or inspect and run remaining stages individually." >&2
            exit 1
        fi
        export AB_DIR="$ab"
        script="$PWD/$(basename "${BASH_SOURCE[0]}")"
        for stage in check train evaluate; do
            printf '\n=== Dual recovery A/B: %s ===\n' "$stage"
            bash "$script" "$stage" || {
                status=$?
                echo "Stage '$stage' failed (exit $status); outputs retained in $ab." >&2
                exit "$status"
            }
        done
        printf '\nComparison: %s/comparison.json\n' "$ab"
        ;;
    train|check)
        if [[ (${1} == check && $# != 1) || $# -gt 2 || (${2:-all} != all && ${2:-all} != control && ${2:-all} != recovery) ]]; then
            echo "Usage: bash $0 check | train [all|control|recovery]" >&2; exit 2
        fi
        if ! ulimit -Sn 65536; then
            echo "Cannot set the open-file soft limit to 65536; check the hard limit with ulimit -Hn." >&2
            exit 1
        fi
        source /root/miniforge3/etc/profile.d/conda.sh
        conda activate HOST_Policy
        python - "$run" "$checkpoint" <<'PY'
import hashlib
import json
import resource
import sys
from pathlib import Path

run, checkpoint = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 65536:
    raise ValueError("Open-file soft limit must be at least 65536")
def load(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

data = run / "native_augmented"
audit = run / "label_audit_pretrain"
candidate = load(run / "native_candidates/summary.json")
validation = load(data / "data_validation_report.json")
cases = load(audit / "cases.json")
complete = load(audit / "complete_baseline.json")
score = load(audit / "summary.json")
ids = [case["id"] for case in cases["cases"]]
expected = {(case, mode, seed) for case in ids for mode in ("teacher", "predicted") for seed in (0, 1)}
actual = [(row["case"], row["mode"], row["seed"]) for row in score["rows"] if row["label"] == "baseline"]
if (candidate.get("partial_label_audit") != "passed" or candidate["passed"] != 7
        or validation.get("status") != "passed" or validation.get("recovery_episodes") != 7
        or validation["data_config_sha256"] != sha(data / "data_config.yaml")
        or cases["training_config_sha256"] != sha(checkpoint / "config.yaml")
        or cases["augmented_data_config_sha256"] != sha(data / "data_config.yaml")
        or score["cases_manifest_sha256"] != sha(audit / "cases.json")
        or complete["predictions_sha256"] != sha(audit / "predictions_baseline.jsonl")
        or Path(complete["checkpoint"]).resolve() != checkpoint
        or len(ids) != 21 or len(set(ids)) != 21
        or len(actual) != len(expected) or set(actual) != expected):
    raise ValueError("Training requires matching validated partial data and complete paired step_7154 audit")
print("Validated 7 partial episodes and 84 pretraining predictions.")
print("Warning: correction labels are slow; see documentation section 9.27.49.")
PY
        if [[ $1 == check ]]; then exit 0; fi
        export LINGBOT_VLA_ROOT=/llm/zhuyong/vla/lingbot-vla
        export XFORMERS_DISABLED=1 DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1
        export DIFFSYNTH_MODEL_BASE_PATH=/llm/models/HOST/diffsynth
        export HF_HOME=/llm/models/HOST/.cache/huggingface TORCH_HOME=/llm/models/HOST/.cache/torch
        mkdir -p "$ab"
        branches=("${2:-all}")
        if [[ ${branches[0]} == all ]]; then branches=(control recovery); fi
        for branch in "${branches[@]}"; do
            if [[ -e "$ab/$branch" || -L "$ab/$branch" || -e "$ab/$branch.log" || -L "$ab/$branch.log" ]]; then
                echo "Output already exists for $branch. Inspect it before using a new run directory." >&2; exit 1
            fi
            branch_data="$data"; extra=()
            if [[ $branch == recovery ]]; then
                branch_data="$run/native_augmented"
                extra+=(--allow-data-change --recovery-mix-probability 0.25)
            fi
            echo "=== Training $branch from step_7154 ==="
            python -u policy_training/scripts/train_robotwin_xpu_stage1.py \
                --resume "$checkpoint" --data-dir "$branch_data" --output-dir "$ab/$branch" \
                --max-steps 8154 --save-every-updates 250 --gradient-accumulation-steps 4 \
                --learning-rate 0.0001 --action-mode qpos_delta --qpos-delta-clip 5.0 \
                --qpos-encoder-init random --proprio-lr-scale 1.0 --max-action-loss 10000 \
                --max-skipped-microbatches 8 --action-noise-sampling-shift 5.0 \
                --video-progress-keys mask --fixed-chunk-span --trainable-checkpoint \
                --activation-offload --device xpu:0 --sample-episode-tail --reset-data-sampler \
                --balance-recovery-tasks "${extra[@]}" 2>&1 | tee "$ab/$branch.log"
        done
        ;;
    evaluate)
        if [[ $# != 1 ]]; then echo "Usage: bash $0 evaluate" >&2; exit 2; fi
        for branch in control recovery; do
            [[ -f "$ab/$branch/step_8154/complete.json" ]] || {
                echo "Missing completed $branch step_8154 checkpoint" >&2; exit 1;
            }
        done
        RUN_DIR="$run" AB_DIR="$ab" bash run_robotwin_xpu_dagger.sh evaluate
        ;;
    *)
        echo "Usage: bash $0 [all] | check | train [all|control|recovery] | evaluate" >&2
        exit 2
        ;;
esac
