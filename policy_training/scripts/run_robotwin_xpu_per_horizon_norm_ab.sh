#!/usr/bin/env bash
# Prepare/validate the per-horizon dataset if needed, then run paired control vs
# per-horizon RMS training from the same step_4154 checkpoint.
# Run in test-image_zy_b8.1_conda / HOST_Policy.
#
#   RESUME_FROM=/llm/models/HOST/robotwin_scheme_b_20261113_v2/train_step_4154/step_4154 \
#   PER_HORIZON_DATA_DIR=/llm/datasets/HOST/robotwin_prepared_per_horizon_rms \
#   RUN_DIR=/llm/models/HOST/robotwin_per_horizon_rms_ab \
#   bash policy_training/scripts/run_robotwin_xpu_per_horizon_norm_ab.sh
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ulimit -n 65536

if [[ "${CONDA_DEFAULT_ENV:-}" != "HOST_Policy" ]]; then
    echo "Run inside test-image_zy_b8.1_conda with: conda activate HOST_Policy" >&2
    exit 1
fi

RESUME_FROM="${RESUME_FROM:-/llm/models/HOST/robotwin_scheme_b_20261113_v2/train_step_4154/step_4154}"
CONTROL_DATA_DIR="${CONTROL_DATA_DIR:-/llm/datasets/HOST/robotwin_prepared_rms_20261113_v2}"
PER_HORIZON_DATA_DIR="${PER_HORIZON_DATA_DIR:?Set PER_HORIZON_DATA_DIR to the validated per_horizon_rms dataset}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to a new output directory under /llm/models/HOST}"
RAW_DIR="${RAW_DIR:-/llm/datasets/HOST/robotwin_raw}"
TOTAL_STEPS="${TOTAL_STEPS:-2000}"
EVAL_EVERY="${EVAL_EVERY:-250}"
MAX_SKIPPED="${MAX_SKIPPED:-8}"
DEVICE="${DEVICE:-xpu:0}"
TEXT_DEVICE="${TEXT_DEVICE:-xpu:1}"
MODEL_ROOT="${MODEL_ROOT:-/llm/models/HOST}"

if [[ ! -f "${RESUME_FROM}/complete.json" || ! -f "${RESUME_FROM}/training_state.pt" ]]; then
    echo "Not a complete resumable checkpoint: ${RESUME_FROM}" >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Output already exists: ${RUN_DIR}. Choose a new RUN_DIR." >&2
    exit 1
fi
if ! [[ "$TOTAL_STEPS" =~ ^[1-9][0-9]*$ && "$EVAL_EVERY" =~ ^[1-9][0-9]*$ ]] \
        || (( TOTAL_STEPS % EVAL_EVERY != 0 )); then
    echo "TOTAL_STEPS and EVAL_EVERY must be positive, with TOTAL_STEPS divisible by EVAL_EVERY." >&2
    exit 1
fi

if [[ ! -d "$CONTROL_DATA_DIR" ]]; then
    echo "Missing shared-RMS control dataset: ${CONTROL_DATA_DIR}" >&2
    exit 1
fi

if [[ ! -e "$PER_HORIZON_DATA_DIR" ]]; then
    echo "==== prepare per_horizon_rms dataset ===="
    python policy_training/scripts/prepare_robotwin_xpu_data.py \
        --raw-dir "$RAW_DIR" \
        --output-dir "$PER_HORIZON_DATA_DIR" \
        --delta-norm per_horizon_rms
elif [[ ! -d "$PER_HORIZON_DATA_DIR" ]]; then
    echo "Per-horizon dataset path exists but is not a directory: ${PER_HORIZON_DATA_DIR}" >&2
    exit 1
fi

if [[ ! -f "$PER_HORIZON_DATA_DIR/preparation_manifest.json" \
        || ! -f "$PER_HORIZON_DATA_DIR/data_config.yaml" ]]; then
    echo "Per-horizon dataset directory is incomplete; it will not be overwritten: ${PER_HORIZON_DATA_DIR}" >&2
    exit 1
fi

PREPARATION_SCALE="$(python - "$PER_HORIZON_DATA_DIR/preparation_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
print(manifest.get("qpos_delta_norm", {}).get("scale", ""))
PY
)"
if [[ "$PREPARATION_SCALE" != "per_horizon_rms" ]]; then
    echo "Expected per_horizon_rms data, got ${PREPARATION_SCALE:-unknown}: ${PER_HORIZON_DATA_DIR}" >&2
    exit 1
fi

NEEDS_ENCODING="$(python - "$PER_HORIZON_DATA_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "preparation_manifest.json").read_text())
episodes = [
    Path(path)
    for split in ("train", "val")
    for path in json.loads((root / split / "robotwin_aloha_joint_video_paths.json").read_text())
]
embeddings_recorded = isinstance(manifest.get("text_embeddings"), dict)
embeddings_present = all((episode / "instruction.pt").is_file() for episode in episodes)
print("no" if embeddings_recorded and embeddings_present else "yes")
PY
)"
VALIDATION_CURRENT="$(python - "$PER_HORIZON_DATA_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
report_path = root / "data_validation_report.json"
config_path = root / "data_config.yaml"
if not report_path.is_file():
    print("no")
else:
    report = json.loads(report_path.read_text())
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    print("yes" if report.get("status") == "passed"
          and report.get("data_config_sha256") == digest else "no")
PY
)"
if [[ "$NEEDS_ENCODING" == "yes" || "$VALIDATION_CURRENT" != "yes" ]]; then
    echo "==== encode instructions and validate all per-horizon samples ===="
    VALIDATION_ARGS=(
        --data-dir "$PER_HORIZON_DATA_DIR"
        --model-root "$MODEL_ROOT"
        --text-device "$TEXT_DEVICE"
        --all-samples
    )
    if [[ "$NEEDS_ENCODING" == "yes" ]]; then
        VALIDATION_ARGS+=(--encode-text)
    fi
    python policy_training/scripts/validate_robotwin_xpu_data.py "${VALIDATION_ARGS[@]}"
else
    echo "Reusing existing per-horizon embeddings and validation report."
fi

START_STEP="$(python - "$RESUME_FROM" "$CONTROL_DATA_DIR" "$PER_HORIZON_DATA_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from omegaconf import OmegaConf

checkpoint, control_dir, horizon_dir = map(Path, sys.argv[1:])
complete = json.loads((checkpoint / "complete.json").read_text())
config = OmegaConf.load(checkpoint / "config.yaml")
if complete["step"] != 4154:
    raise SystemExit(f"Expected step_4154 checkpoint, got step_{complete['step']}")
if config.get("action_mode") != "qpos_delta":
    raise SystemExit("Paired normalization comparison requires a qpos_delta checkpoint")
if float(config.data.train.qpos_delta_clip) != 5.0:
    raise SystemExit("Expected qpos_delta_clip 5.0 at the common checkpoint")
if float(config.model.action_scheduler.sampling_shift) != 5.0:
    raise SystemExit("Expected action sampling shift 5.0 at the common checkpoint")

for dataset, expected_scale, expected_mode in (
    (control_dir, "rms", "shared"),
    (horizon_dir, "per_horizon_rms", "per_horizon_rms"),
):
    report_path = dataset / "data_validation_report.json"
    config_path = dataset / "data_config.yaml"
    manifest_path = dataset / "preparation_manifest.json"
    if not report_path.is_file() or not config_path.is_file() or not manifest_path.is_file():
        raise SystemExit(f"Dataset is incomplete or unvalidated: {dataset}")
    report = json.loads(report_path.read_text())
    if report.get("status") != "passed":
        raise SystemExit(f"Dataset validation did not pass: {dataset}")
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if report.get("data_config_sha256") != digest:
        raise SystemExit(f"Validation report does not match data_config.yaml: {dataset}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("qpos_delta_norm", {}).get("scale") != expected_scale:
        raise SystemExit(
            f"{dataset} has qpos_delta_norm scale "
            f"{manifest.get('qpos_delta_norm', {}).get('scale')!r}, expected {expected_scale!r}"
        )
    data_config = OmegaConf.load(config_path)
    mode = data_config.data.train.get("qpos_delta_norm_mode", "shared")
    if mode != expected_mode:
        raise SystemExit(
            f"{dataset} has qpos_delta_norm_mode {mode!r}, expected {expected_mode!r}"
        )
control_manifest = json.loads((control_dir / "preparation_manifest.json").read_text())
horizon_manifest = json.loads((horizon_dir / "preparation_manifest.json").read_text())
for key in ("revision", "train_tasks", "held_out_tasks", "episodes", "train_episodes",
            "val_episodes", "source_fps", "target_fps"):
    if control_manifest.get(key) != horizon_manifest.get(key):
        raise SystemExit(f"Control and per-horizon datasets differ in preparation field {key}")
for split in ("train", "val"):
    list_name = "robotwin_aloha_joint_video_paths.json"
    control_paths = json.loads((control_dir / split / list_name).read_text())
    horizon_paths = json.loads((horizon_dir / split / list_name).read_text())
    control_episodes = [Path(path).resolve().relative_to(control_dir.resolve()) for path in control_paths]
    horizon_episodes = [Path(path).resolve().relative_to(horizon_dir.resolve()) for path in horizon_paths]
    if control_episodes != horizon_episodes:
        raise SystemExit(f"Control and per-horizon {split} episode lists differ")
    for relative in control_episodes:
        control_episode = control_dir / relative
        horizon_episode = horizon_dir / relative
        for name in (f"{relative.name}.json", "source.json", "instruction.txt"):
            if (control_episode / name).read_bytes() != (horizon_episode / name).read_bytes():
                raise SystemExit(f"Control and per-horizon episode data differ: {relative / name}")
print(complete["step"])
PY
)"

mkdir -p "$RUN_DIR"
export XFORMERS_DISABLED=1

run_branch() {
    local branch="$1"
    local data_dir="$2"
    local branch_dir="$RUN_DIR/$branch"
    local log_dir="$branch_dir/logs"
    local current_resume="$RESUME_FROM"
    local current_step="$START_STEP"
    mkdir -p "$log_dir"

    step() {
        local name="$1"; shift
        echo "==== $(date '+%F %T') ${branch}/${name}" | tee -a "$log_dir/run.log"
        "$@" 2>&1 | tee -a "$log_dir/run.log"
    }

    while (( current_step < START_STEP + TOTAL_STEPS )); do
        local next_step=$((current_step + EVAL_EVERY))
        local train_dir="$branch_dir/train_step_${next_step}"
        local eval_dir="$branch_dir/eval_step_${next_step}"
        step "train_${next_step}" python policy_training/scripts/train_robotwin_xpu_stage1.py \
            --resume "$current_resume" \
            --data-dir "$data_dir" \
            --output-dir "$train_dir" \
            --max-steps "$next_step" \
            --save-every-updates "$EVAL_EVERY" \
            --gradient-accumulation-steps 4 \
            --learning-rate 0.0001 \
            --action-mode qpos_delta \
            --qpos-delta-clip 5.0 \
            --qpos-encoder-init random \
            --proprio-lr-scale 1.0 \
            --max-action-loss 10000 \
            --action-noise-sampling-shift 5.0 \
            --video-progress-keys mask \
            --fixed-chunk-span \
            --trainable-checkpoint \
            --max-skipped-microbatches "$MAX_SKIPPED" \
            --activation-offload \
            --device "$DEVICE" \
            --allow-data-change \
            --reset-data-sampler

        step "evaluate_${next_step}" python policy_training/scripts/evaluate_robotwin_xpu_scheme_b.py \
            --checkpoint-dir "$train_dir/step_${next_step}" \
            --data-dir "$data_dir" \
            --output-dir "$eval_dir" \
            --model-root "$MODEL_ROOT" \
            --device "$DEVICE" \
            --text-device "$TEXT_DEVICE"
        python -c 'import json,sys; s=json.load(open(sys.argv[1])); print("gates:", json.dumps(s["gates"], sort_keys=True))' \
            "$eval_dir/summary.json" | tee -a "$log_dir/run.log"

        current_resume="$train_dir/step_${next_step}"
        current_step="$next_step"
    done
}

run_branch control "$CONTROL_DATA_DIR"
run_branch per_horizon_rms "$PER_HORIZON_DATA_DIR"
echo "Paired comparison finished at step $((START_STEP + TOTAL_STEPS)); results are under $RUN_DIR"
