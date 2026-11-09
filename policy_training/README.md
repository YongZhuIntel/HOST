# Self-Grounded Prediction (policy_training/)

This module implements **self-grounded prediction**, the mechanism behind **HOST (Human-to-robot
One-shot Skill Transfer)** that resolves execution from a coupled visual demonstration: it
localizes the robot's current progress within a visual demonstration, predicts the robot's own
future observations conditioned on that localized segment, and derives motor commands from the
predicted future. This is implemented as a single autoregressive diffusion model with dual
video/action experts (a Mixture-of-Transformers architecture) built on top of the
[Fast-WAM](https://arxiv.org/abs/2603.16666) codebase — see [Acknowledgements](#acknowledgements).

[![English](https://img.shields.io/badge/README-English-111111.svg)](./README.md)
[![中文](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-d14836.svg)](./README_zh.md)

## Index

- [File Structure](#file-structure)
- [Environment Setup](#environment-setup)
- [Model Preparation](#model-preparation)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Acknowledgements](#acknowledgements)
- [BibTeX](#bibtex)

## File Structure

```text
policy_training/
├── environment.yml           # Complete HOST_Policy Conda environment
├── pyproject.toml            # Editable Python package metadata
├── configs/
│   ├── data/                 # Dataset configs (data_path, cam_mapping_dir, joint_action_mapping_dir, ...)
│   ├── model/                # Model architecture configs (self_grounded_predictor_joint*.yaml)
│   └── task/                 # Task-level configs (composes a data + model config, sets training hparams)
├── scripts/
│   ├── train.py
│   ├── run_train.sh                              # DeepSpeed ZeRO-1 training entrypoint
│   ├── eval_openloop.sh                          # Real-robot open-loop evaluation entrypoint
│   ├── preprocess_action_dit_backbone.py         # Preprocess ActionDiT backbone before training
│   └── precompute_text_embeds.py                 # Precompute T5 text embedding cache before training
├── eval/real_openloop/       # Real-robot open-loop evaluation harness
├── src/self_grounded_prediction/   # Core code (package name; see Environment Setup)
│   ├── models/wan22/         # SelfGroundedPredictor(Joint), video/action DiT, MoT, VAE, text encoder
│   ├── datasets/custom/      # CustomDataset loader — see Data Preparation
│   └── runtime.py            # Hydra factory (create_self_grounded_predictor)
├── runs/                     # Training outputs (ckpt, logs)
├── checkpoints/              # Pretrained or external checkpoints
└── data/                     # Data directory
```

## Environment Setup

```bash
conda env create -f environment.yml
conda activate HOST_Policy
pip install -e . --no-deps
```

`environment.yml` is exported from the verified local `lingbot` environment and renamed
`HOST_Policy` for this repository. The Python package remains importable as
`self_grounded_prediction`; the environment name and package name are intentionally different.
The training/evaluation scripts also place `src/` on `sys.path` directly through
`scripts/_ensure_project_src.py`.

Training and text-embedding precomputation default to `device=auto`, selecting XPU, CUDA, then
CPU; Hydra overrides such as `device=xpu:0` and `device=xpu:1` are also supported. The checked-in
`environment.yml` includes CUDA/NVIDIA-specific dependencies and should not be used directly for
XPU; use the Intel XPU PyTorch environment in the deployment container.

## Model Preparation

This step is required before both training and inference.

For RoboTwin XPU deployment, download the released checkpoint and Wan/vision-encoder caches
from the new environment (the script downloads assets only; it does not convert the HOST
checkpoint):

```bash
conda activate HOST_Policy
bash scripts/download_robotwin_xpu_models.sh /llm/models/HOST
```

The released `model.pt` still needs to be arranged into the checkpoint layout expected by the
evaluator. The deployment config's internal DINOv2/SigLIP paths must also be cleared or replaced
with local paths; the script prints the relevant environment and config notes when it finishes.
The converted DiffSynth T5/VAE weights are downloaded from ModelScope to avoid the 401 returned by
the Hugging Face mirror for that repository.

### RoboTwin closed-loop WebSocket

Run the server in the `test-image_zy_b8.1_conda` container. It requires a RoboTwin joint-space
fine-tuned checkpoint containing `config.yaml` and `checkpoints/weights/step_*.pt`; the released
raw `model.pt` is not directly compatible with this evaluator:

```bash
cd /llm/zhuyong/vla/HOST
export HOST_CHECKPOINT_DIR=/llm/models/HOST/robotwin
export HOST_DATASET_NAME=robotwin_aloha_joint  # replace with the dataset id in your checkpoint
export HOST_ROBOTWIN_VIEWS=head_camera,wrist_camera
bash host_robotwin_server.sh
```

In another terminal, run the simulator client from RoboTwin (default demo: click_bell episode 3):

```bash
cd /llm/zhuyong/RoboTwin
bash host_vla_eval.sh test_num 1 demo_task click_bell demo_episode 3
```

The server uses the `HOST_Policy` conda environment and the simulator uses `robotwin_test`.
`HOST_DATASET_NAME` and `HOST_ROBOTWIN_VIEWS` must match the fine-tuned dataset configuration.
Set `HOST_ROBOTWIN_PORT` and `HOST_SERVER_HOST` to change the port and client destination.
The client decodes head/left/right RGB frames from the expert HDF5 and sends them via msgpack.
The server uses the same layout for demos and online observations: head view plus a horizontal
left/right wrist pair. No decord decoder is loaded in the XPU process. Override the demo file
with `demo_hdf5 /absolute/path/episode3.hdf5`.
Both observations and actions use 14-dimensional absolute qpos; no CUDA/cuRobo end-effector
planner is used. The checkpoint must use joint/action keys
`["left_arm", "left_gripper", "right_arm", "right_gripper"]` with dimensions `[6,1,6,1]`,
and disable `use_6d_rotation` and `use_relative_action`. End-effector checkpoints are rejected,
even when their denormalized output also has 14 dimensions.

The policy and the UMT5 text encoder do not fit on one 24 GB B60 together. Set
`HOST_TEXT_DEVICE=xpu:1` to load the text encoder on the second card (policy about 18.5 GB on
`xpu:0`, text encoder about 11.5 GB on `xpu:1`). `bash host_click_bell_server.sh` sets this and
defaults to the Stage 1 step-500 checkpoint. Demo frames are resampled with the same
`resample_indices(n, 30, 24)` used to prepare the training data (override with
`demo_source_fps` / `demo_target_fps`).

### RoboTwin open-loop check (run before closed-loop evaluation)

`evaluate_robotwin_xpu_openloop.py` scores a checkpoint against expert qpos without the
simulator. It walks each episode in time order, predicting one action chunk every
`max_action_len` frames without resetting the evaluator, so the demonstration window advances
as in closed loop. Every chunk is compared with the expert's next frames and with a "hold the
current qpos" baseline. It covers one validation episode per training task (`seen`), held-out
click_bell episodes (`heldout`), and click_bell paired with an unrelated task's demonstration
(`wrong_demo`):

```bash
cd /llm/zhuyong/vla/HOST
conda activate HOST_Policy
python policy_training/scripts/evaluate_robotwin_xpu_openloop.py \
  --checkpoint-dir /llm/models/HOST/robotwin_stage1_fixed_20261030_153945/step_500 \
  --output-dir /llm/models/HOST/validation/openloop_step500
```

It takes about 6 minutes (28 chunks) and uses `xpu:0` for the policy and `xpu:1` for the text
encoder. `summary.json` reports per-group arm-joint MAE in radians (`mae_model` vs `mae_hold`),
predicted vs expert motion, gripper error, and `wrong_demo_vs_correct`: the same observations
scored with the correct and an unrelated demonstration. Treat `beats_hold_on_seen_tasks: false`
as "the checkpoint has not learned usable actions". If the correct and wrong demos give about
the same error, the policy is ignoring the demonstration video. For Stage 1 step 500 the result
is seen 0.497 vs hold 0.130, all 28 chunks worse than hold, and correct vs wrong demo
0.319 vs 0.320.

### Released checkpoint XPU validation (no robot actions)

Run inside `test-image_zy_b8.1_conda`; this script uses downloaded assets only and does not
modify the released checkpoint:

```bash
cd /llm/zhuyong/vla/HOST
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/validate_robotwin_xpu.py \
  --model-root /llm/models/HOST \
  --device xpu:0 --text-device xpu:1 \
  --steps 20 --progress-steps 10 --task-video-frames 21 \
  --output-dir /llm/models/HOST/validation/xpu_full
```

The script merges the official training task's headwise gate overrides, strictly loads all
checkpoint keys, and skips redundant DiT/backbone initialization weights. A separate ActionDiT
backbone conversion is not needed for this validation because the released checkpoint contains
both experts. T5 runs on the second card and is released before HOST inference on the first card.
The official `XFORMERS_DISABLED=1` switch makes DINOv2 use PyTorch SDPA instead of CUDA xFormers.

Verified on 2026-10-30 with Torch 2.10.0+xpu and two B60 cards: synthetic images and 20-dimensional
state, real T5 text, 20 action/video steps + 10 progress steps, and 21 demo frames. Outputs:
actions `[24,22]`, progress `[2]`, and five 224x448 RGB frames. Inference took 13.54 seconds;
peak allocated memory was 18.26 GiB (reserved: 18.89 GiB). The output directory contains
`report.json`, `outputs.pt`, and `predicted_*.png`. This validates P0 model execution, not
RoboTwin closed-loop success; released end-effector outputs must not be executed as joint actions.

### RoboTwin training-data download (manual execution)

The starter split uses `adjust_bottle`, `lift_pot`, `press_stapler`, and `stack_blocks_two`,
with 50 aloha-agilex clean episodes each (200 episodes, approximately 1.30 GiB compressed).
`click_bell` stays held out.

Run inside **`test-image_zy_b8.1_conda`, using the `HOST_Policy` conda environment**:

```bash
cd /llm/zhuyong/vla/HOST
# Plan only; no downloads or filesystem writes:
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/download_robotwin_xpu_data.py --dry-run

# Actual download; run this manually:
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/download_robotwin_xpu_data.py \
  --output-dir /llm/datasets/HOST/robotwin_raw
```

The script defaults to `hf-mirror.com` (`HF_ENDPOINT` may override it), pins the upstream
revision, resumes interrupted downloads when re-run, and verifies sizes and SHA-256 checksums
before writing `download_manifest.json`. Use `--force-download` to replace damaged downloads.
Only the four archives are downloaded; extraction, HOST conversion, DTW labeling and training
are separate steps. Download time depends on network speed and may exceed 30 minutes;
the assistant has not started the downloads.

### RoboTwin conversion, DTW and text caches

Run inside **the same Docker container's `HOST_Policy` environment**, not the host or `robotwin_test`:

```bash
cd /llm/zhuyong/vla/HOST
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/prepare_robotwin_xpu_data.py \
  --output-dir /llm/datasets/HOST/robotwin_prepared
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/validate_robotwin_xpu_data.py \
  --data-dir /llm/datasets/HOST/robotwin_prepared --encode-text --all-samples
```

Conversion verifies archive sizes/SHA-256 and reads only HDF5/JSON members, never pickle.
It refuses existing output directories; use a new directory and `--limit-episodes 4` for a smoke run.
Each task uses the first 45 episodes for training and last 5 for validation. Normalization uses
training data only; task-video peers stay within the same task and split. Exact DTW on normalized
qpos aligns every episode to a training reference nearest the task's median training length.
`click_bell` is excluded throughout.

Frames are explicitly resampled from 30 to 24 FPS (`--source-fps` overrides the source rate),
with indices recorded in `source.json`; `dataset_fps` alone does not resample files.
The two 224x224 views are head RGB and horizontally concatenated wrists, matching online input.
The first `seen` instruction is encoded verbatim using real T5 into each episode's `instruction.pt`;
no dummy context is accepted. Omit `--encode-text` to validate existing caches without re-encoding.

The generated `data_config.yaml` enables `pad_to_model_dims`: absolute qpos is padded from 14 to
20, followed by progress/valid channels, producing `[24,22]` actions and `[1,20]` proprio.
`action_dim_mask` excludes only the six padded channels from the loss. Evaluator proprio padding
uses the same opt-in flag. `min_episode_seconds: 0.5` preserves short episodes; existing configs
retain no padding and the four-second threshold by default.

Verified on 2026-10-30: all 200 episodes converted in approximately 79 seconds, with a 180/20 split,
177 unique real T5 prompts, and all 200 samples loaded directly and collated without retries.
See `data_validation_report.json` in the output directory. This is data validation, not a
validated qpos policy or a successful closed loop.

### RoboTwin Stage 1 transfer (experimental; manual long runs)

`scripts/train_robotwin_xpu_stage1.py` reuses the trainer's existing Stage 1 freeze policy:
31,889,432 trainable action I/O, time/text embedding and proprio/progress parameters; transformer
blocks and the visual encoder stay frozen. It uses single-XPU bf16 AdamW at `1e-5`, clipping at
1.0, gradient checkpointing and CPU activation offload, without CUDA/DeepSpeed.

**An initial-loss trigger has been isolated:** padded qpos uses different input semantics from
the released end-effector-pose proprio encoder. Traces show amplified video dynamic cross-attention
feeding the action branch. The same failing input remains abnormal without autocast, in eval mode
and with math SDPA. Zero-initializing only the proprio encoder's weights, preserving its bias and
all real inputs, reduces four fixed sample losses from approximately
`2.81 / 5.27e7 / 1.33 / 3.52e5` to `2.14 / 7.18 / 1.15 / 4.06`.
This isolates an input-semantics transfer trigger, not a guarantee of long-run convergence.

The user-approved `--qpos-encoder-init neutral` applies once to a new run, never on resume.
The Python entry point defaults to `released` for compatibility; the RoboTwin shell launcher
explicitly selects `neutral`. Start again from released weights rather than resuming an old
unstable checkpoint. Real qpos remains an input and the encoder must receive gradients and update.
The default `--max-action-loss 10000` aborts before an optimizer update if any microbatch's
weighted action loss exceeds that limit or is non-finite. It is an accident guard, not a convergence
threshold; do not raise it just to bypass an instability.

Reproduction commands, inside **`test-image_zy_b8.1_conda` / `HOST_Policy`**, not on the host:

```bash
source /root/miniforge3/etc/profile.d/conda.sh
conda activate HOST_Policy
cd /llm/zhuyong/vla/HOST
ulimit -n 65536
python policy_training/scripts/train_robotwin_xpu_stage1.py \
  --probe --max-steps 2 --gradient-accumulation-steps 4 \
  --qpos-encoder-init neutral \
  --output-dir /llm/models/HOST/validation/my_stage1_probe

# Experimental long-run entry point; manual execution only:
bash policy_training/scripts/run_robotwin_xpu_stage1.sh
```

The wrapper sets the file-descriptor limit (the container's 1024 default is insufficient).
It defaults to 500 optimizer steps with four-way accumulation, saving every 100 steps under
`/llm/models/HOST/robotwin_stage1`. Measured steps take approximately 21 seconds: roughly three
hours total, with around 80–90 GB for five full checkpoints and sufficient host RAM for offload.
Append CLI arguments to override output directory, total steps or save interval. Existing output
directories are never overwritten.

Each `step_N/` contains `config.yaml`, `checkpoints/weights/step_NNNNNN.pt`, optimizer/RNG/sampler
state in `training_state.pt`, and a final `complete.json` marker. Resume trusted local state with
`--resume /path/to/step_N --output-dir /new/path --max-steps M`; keep data, model, learning rate,
offload, accumulation, initialization and safety-limit settings unchanged. `M` is the overall target step.

Verified after neutral initialization: 10 consecutive updates with four-way accumulation
(40 microbatches), step losses `3.63–7.12`, maximum weighted microbatch action loss `9.26`,
peak allocated 18.62 GiB / reserved 19.01 GiB. All 57344 weights in the 14 effective qpos input
columns become nonzero, while the six padded columns remain zero. A strict reload resumes step 11
with loss `3.42`; 23 regression tests pass. Reports live under
`/llm/models/HOST/validation/stage1_neutral_10steps/` and `stage1_neutral_resume/`.
`passed` covers execution and short-run loss safety only, not convergence or policy quality.

**Joint-delta actions and qpos-encoder fix (opt-in).** The 500-step run (lr 1e-5) and an
8-episode overfit test (lr 1e-4, `run_robotwin_xpu_overfit.sh`) both stayed worse than holding
the current qpos in the open-loop check, even on trained episodes. The model followed large
motions but kept a ~0.2 rad error when the expert was static. After 200 steps the zero-initialized
qpos encoder columns had grown to std ~0.004, against ~0.12 in the released encoder, so the policy
barely saw its own state. Two options address this:

- `--action-mode qpos_delta` trains `left_arm` / `right_arm` actions as offsets from the qpos at
  the observation frame, so predicting 0 holds the current pose. Grippers stay absolute.
  Offsets are normalized with symmetric `<key>_delta` ranges, which `prepare_robotwin_xpu_data.py`
  now writes from training episodes for offsets up to `action_frames * sampling_interval_max_mult`
  (48 frames). Datasets prepared earlier lack these entries, so prepare a new directory. The
  evaluator reads `qpos_delta_keys` from the checkpoint config and adds the current qpos back,
  so the server still returns absolute qpos.
- `--qpos-encoder-init random` draws the 14 qpos columns at the released per-column scale with
  random directions; padded columns stay zero and the bias is kept. `--proprio-lr-scale` sets a
  separate learning-rate multiplier for the encoder (default 1).

`run_robotwin_xpu_overfit.sh` now defaults to `qpos_delta` + `random` on
`/llm/datasets/HOST/robotwin_overfit4_delta`. A probe (2 updates x 4 microbatches, lr 1e-4) showed
no loss spike (max microbatch action loss 4.9) and qpos-encoder gradients of 0.03–0.06, up from
~0.016 with neutral initialization.

**Action-expert LoRA (opt-in).** With `qpos_delta` + `random`, 200 more steps on the same 8
episodes only moved arm MAE from 0.200 to 0.183 and the action loss plateaued near 0.21, with a
~0.14 rad error even on static segments. `--lora-rank R` (alpha via `--lora-alpha`, default `2R`)
adds low-rank adapters to every action-expert block linear (self, text-cross and task-video-cross
attention q/k/v/o, both FFN layers) while the blocks stay frozen. Adapters run as forward hooks
and are never merged into the bf16 weights, where small updates would round away. They are saved
as `step_N/action_lora.pt` next to the unchanged weight file and recorded as `action_lora` in
`config.yaml`; the evaluator (and so the server) attaches them and rejects a missing or mismatched
file. Rank 32 adds 61M parameters over 420 layers (93M trainable in total), peak allocated
19.5 GiB / reserved 20.0 GiB, ~27 s per 4-microbatch step. `run_robotwin_xpu_overfit.sh`
defaults to `LORA_RANK=32`; the resume script reads the LoRA settings from the checkpoint.

**Rare action-loss spikes.** The first rank-32 overfit run trained normally (loss ~1) until one
microbatch at step 41 reached an action loss of 1.6e7. Rerunning with the same seed matched the
first 40 steps to about three decimals yet never spiked in 60 steps (max 4.9). This only shows
that run-to-run numerical differences affect reproduction; it does not rule out amplification
in the model or weight-state problems. See the fixed-state diagnosis below. Three safeguards follow:

- `--max-skipped-microbatches N` (default 0 keeps the old abort) drops up to N microbatches
  over `--max-action-loss` without a backward pass and aborts on the next one. Skips are listed
  in `training_report.json` and per step in `metrics.jsonl`. The overfit and resume scripts
  default to `MAX_SKIPPED=8`.
- Each of the first three spikes is saved as `spike_case_step<N>_<k>.pt` (~340 MB: sample, RNG,
  trainable tensors and LoRA). `scripts/replay_robotwin_xpu_spike.py --case ... --output-dir ...`
  rebuilds that state and replays the sample as trained, with LoRA off, and with each LoRA group
  off, recording per-layer action-expert magnitudes in `replay.json`. A replay of a saved case
  reproduced its action loss (4.903 vs 4.900).
- The evaluator clamps normalized action outputs to [-1, 1], the training-target range, and
  warns when an output exceeds 1.5.

**RMS-resume amplification diagnosis (2026-11-06).** The resumed checkpoint from
`robotwin_overfit_20261106_094251` has neither action nor video LoRA; new shell defaults do
not enable adapters when resuming that checkpoint. Replaying saved weights, samples and
Torch CPU/XPU RNG from steps 341 and 343 gives these action losses:

| Ablation | Step 341 | Step 343 |
|---|---:|---:|
| As trained | 1.872e8 | 1.131e7 |
| Mask video layer 0 dynamic cross-attention's progress key only | 1.020 | 2.206 |
| Mask video layer 7's progress key only | 6.141e7 | 2.637e7 |
| Non-affine LayerNorm on each video dynamic K/V context | 1.059 | 2.570 |

The trigger is video layer 0 progress self-feedback: in a CPU FP32 replay, head 15
(zero-based) of the progress query assigns about 99.6% attention to its own key.
Subsequent unnormalized `[progress|task_video]` V/O projections and residual feedback
amplify demonstration tokens too, which then feed the action expert's dynamic context.
Layer 7 is a marked amplification point; K first exceeding 1000 in layer 11/12 is a
consequence, not the origin. CPU FP32 peak outputs at layers 0/7/10 differ from XPU bf16
by less than 2% on identical inputs and weights: this path is not solely an XPU kernel
error. The full FP32 model has not been tested. Zeroing/replacing proprio, disabling
autocast or using math SDPA did not eliminate spikes.

These are **diagnostic ablations**; demonstrations and the action
progress path are retained. They do not establish policy quality or training stability.
A fix needs explicit configuration, training/inference consistency, gradient checks,
short training and resume validation, not higher loss thresholds or skip budgets.
Current skips do not replenish effective microbatches and retain the original accumulation
divisor; normal maximum-loss metrics exclude skipped spikes and are not stability evidence.
Container reports: `/llm/models/HOST/validation/rms_feedback_layers_{341,343}/`.
The replay script saves complete traces and CPU FP32 layer comparisons when no video LoRA
is present. Reproduce inside **Docker `test-image_zy_b8.1_conda`, conda `HOST_Policy`**
(about two minutes; output directory must not exist):

```bash
cd /llm/zhuyong/vla/HOST
ulimit -n 65536
OMP_NUM_THREADS=4 /root/miniforge3/envs/HOST_Policy/bin/python \
  policy_training/scripts/replay_robotwin_xpu_spike.py \
  --case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step341_0.pt \
  --diagnose-amplification \
  --output-dir /llm/models/HOST/validation/rms_feedback_manual_341
```

**Opt-in progress K/V feedback handling.** The selected fix is
`--video-progress-keys mask`: exclude the progress key from each video's
`prepend_cross_attn` block, retaining progress queries, demonstration keys, the action
progress key and isolated progress denoising. The shared MoT post-block path covers
training, gradient-checkpoint recomputation and inference. No parameters or weight-format
changes are introduced.

- New runs default to `legacy`; checkpoints without the field also retain legacy behavior.
- The policy is saved as `config.model.video_progress_keys` and inherited by evaluator/server.
- Resume inherits the saved policy unless explicitly overridden; transitions emit a warning
  and are recorded as `feedback_policy_transition`. All other resume settings still must
  match; qpos weights, optimizer, sampler and RNG are not reset.
- Overfit/resume shells accept `VIDEO_PROGRESS_KEYS=mask`; defaults remain unchanged.
  Validation uses zero skipped microbatches rather than masking failures with skips.

The bounded validation script runs production forward/backward on specified spike cases,
three resumed optimizer updates, checkpoint save/reload and one more update without a
policy override, then evaluator strict loading and a two-step diffusion inference smoke test.
It does not evaluate success rate or long-run stability. Allow roughly 5–10 minutes and
35 GB for two new checkpoints; the output directory must not exist. Run inside
**Docker `test-image_zy_b8.1_conda`, conda `HOST_Policy`**:

```bash
cd /llm/zhuyong/vla/HOST
ulimit -n 65536
OMP_NUM_THREADS=4 /root/miniforge3/envs/HOST_Policy/bin/python \
  policy_training/scripts/validate_robotwin_xpu_feedback.py \
  --resume /llm/models/HOST/robotwin_overfit_20261106_094251/train/step_200 \
  --spike-case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step341_0.pt \
  --spike-case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step343_1.pt \
  --output-dir /llm/models/HOST/validation/rms_feedback_manual_short_resume
```

Outputs include phase logs, `train/step_203/`, `resume/step_204/`,
`inference_report.json` and final `validation_report.json`. Source checkpoints and failed
resume outputs are untouched.

Verified on 2026-11-06: spike cases 341/343 have action losses `0.950/2.421` with all
trainable gradients finite. Steps 201–203 (12 microbatches) have maximum action loss
`5.633` and total loss `1.608–2.754`; auto-inherited resume step 204 (4 microbatches)
has maximum action loss `1.693`, total loss `1.469`. No microbatches were skipped;
action head and qpos encoder update, with peak allocated `18.621 GiB`.
All 26 optimizer-state counters are preserved and incremented once; sampler cursor
advances to 8. Evaluator strict loading and real inference produce finite `[24,22]`
actions and finite progress. All 60 video cross-attention calls mask the progress key,
while all 60 action calls retain it. Container report:
`/llm/models/HOST/validation/rms_feedback_short_resume_20261106/validation_report.json`.
Its `resume/step_204/` is the new resumable checkpoint. No long training was started.

**Monitored long validation (manual launch).** `run_robotwin_xpu_feedback_long.sh`
defaults to resuming that step_204 through step_404 (200 updates), retaining lr=1e-4,
four-way accumulation, RMS/clip=5, fixed spans and no LoRA. Video progress keys are
masked and no microbatches may be skipped. Checkpoints are saved every 50 steps and
at the final step; allow about 1.2–1.7 hours and 85 GB for new checkpoints.
This remains an eight-episode overfit stability check, not full-data training or
success-rate validation. Run inside Docker `test-image_zy_b8.1_conda`, conda `HOST_Policy`:

```bash
cd /llm/zhuyong/vla/HOST
RUN_DIR=/llm/models/HOST/robotwin_feedback_long_$(date +%Y%m%d_%H%M%S) \
  bash policy_training/scripts/run_robotwin_xpu_feedback_long.sh
```

Overrides: `RESUME_FROM`, `MAX_STEPS` (overall target), `SAVE_EVERY`, `RUN_DIR`.
Other checkpoint settings must match the script; `random` initialization does not
reset resumed weights. Failures abort: investigate before resuming from the last
checkpoint with `complete.json`. Logs are written to `<RUN_DIR>/train.log`.

The 2026-11-06 run `robotwin_feedback_long_20261106_143530` completed steps 205–404:
200 updates / 800 microbatches in about 70 minutes, no skips, maximum action loss `20.433`.
Mean total loss decreased from `2.154` in the first 50 steps to `1.389` in the last 50.
Checkpoints 250/300/350/400/404 have completion markers and retain masked video progress
keys. This demonstrates numerical execution for this run, not policy quality.

**Paired quality evaluation.** `run_robotwin_xpu_feedback_eval.sh` compares step_204
and step_404 using seed=0 and up to six time-ordered chunks per episode for both
open-loop actions and future video. Both inherit masked feedback, avoiding a policy
configuration confound. Evaluations cover trained tasks, held-out click_bell and
wrong-demonstration action controls. Compare fixed-span-24 path MAE against holding
qpos and `pred_span24` PSNR against copying the current frame; best-span scores are
not the fixed-span acceptance metric. Outputs include `comparison.json`, per-evaluation
`summary.json` / `cases.json` and image strips. The script checks paired samples and
finite metrics. This is not a closed-loop success-rate test. Reproduce in the same
Docker/conda environment (about 20–30 minutes; output directory must not exist):

```bash
cd /llm/zhuyong/vla/HOST
OUTPUT=/llm/models/HOST/validation/feedback_quality_$(date +%Y%m%d_%H%M%S) \
  bash policy_training/scripts/run_robotwin_xpu_feedback_eval.sh
```

Paired report: container
`/llm/models/HOST/validation/feedback_quality_20261106_2351/comparison.json`.
From step_204 to step_404, trained-task path MAE across 19 chunks improves
`0.14044 -> 0.10587 rad` (24.6%; holding qpos: `0.10691`), but 16/19 chunks still
lose to holding. Only lift_pot beats holding when averaged per task.
Held-out click_bell improves `0.28039 -> 0.21330 rad` (23.9%) across six chunks,
but loses to holding (`0.07449`) on all six. Trained-task gripper MAE worsens
`0.13192 -> 0.13990`.
Trained-task head/wrist fixed-span video PSNR barely changes
`16.36/16.05 -> 16.44/16.17 dB`, below copying (`19.24/22.24 dB`).
Correct/wrong demonstration action MAE on the paired held-out episode is
`0.11561/0.12064 rad`, insufficient evidence of appropriate demonstration use.
Numerical execution passes; policy quality and closed-loop success do not.
Keep step_404 as a stable baseline. Next investigate trainable capacity with controlled
action/video LoRA comparisons and short validation on the same data, feedback policy
and seeds. Frozen-video capacity as a bottleneck remains a hypothesis, not a causal
conclusion from these scores or grounds for immediately scaling training.

**Diagnostics and video-expert LoRA.** Rank-32 action LoRA moved overfit path MAE only from
0.163 to 0.155 (hold 0.041). Two diagnostics point at the frozen video expert:

- `evaluate_robotwin_xpu_openloop.py --oracle-progress` feeds DTW ground-truth progress (seen
  group only). Action error barely changed (0.155 -> 0.149), even where predicted progress was
  stuck at the task start, so actions ignore progress and the demonstration.
- `evaluate_robotwin_xpu_video.py` scores the 5 predicted future frames per chunk against the
  expert's frames (PSNR per view) and against copying the current frame, and saves comparison
  strips. VAE reconstruction is 43-47 dB, but predictions (16 dB) lost to copying (19-22 dB) in
  16/19 head and 18/19 wrist chunks: the frames look realistic but show the wrong dynamics (for
  example motion while the expert is still), and actions follow them.

`--video-lora-rank R` (`--video-lora-alpha`, default `2R`) adds the same adapters to the frozen
video-expert blocks, saved as `step_N/video_lora.pt` with a `video_lora` config entry; the
evaluator, server, resume and spike replay handle both experts (`LORA_EXPERTS` in
`models/wan22/lora.py`). Action rank 32 + video rank 16: 145M trainable parameters, peak
allocated 20.3 GiB / reserved 20.85 GiB, ~30 s per step. `run_robotwin_xpu_overfit.sh` defaults
to `VIDEO_LORA_RANK=16` and now also runs the video check (step 5).

**Fixed chunk span (`--fixed-chunk-span`).** With both LoRAs the training losses roughly halved
(action ~0.10, video ~0.21), yet predicted frames got worse (14.7/15.3 dB) and path MAE only
reached 0.142. Training draws each chunk span uniformly from `action_frames * [0.5, 2.0]`
(12-48 frames); the span is only visible through the demonstration window, which the policy
ignores, so the same observation maps to chunks up to 4x longer or shorter. The flag sets
`sampling_interval_{min,max}_mult` to 1.0 so every chunk covers exactly 24 frames; the open-loop
path metric reads the span range from the checkpoint and then compares 24-frame chunks only.
`run_robotwin_xpu_overfit.sh` defaults to `FIXED_SPAN=1`, and the resume script carries the
setting over. Reference without LoRA at 200 steps (random spans): path MAE 0.163, predicted
frames 16.3/16.4 dB vs copying 19.2/22.2 dB.

**RMS-scaled qpos offsets (`--delta-norm rms`, `--qpos-delta-clip`).** Running inference on the
exact training tensors (`scripts/compare_robotwin_xpu_train_infer.py`) matched the evaluator's
inputs bit for bit, yet still lost to holding the pose. A noise-level grid
(`scripts/diagnose_robotwin_xpu_noise_levels.py`, one forward per forced action/video sigma)
showed that ground-truth future frames do not help, and that even at action sigma 0.1 the
one-step error (0.090 rad) exceeded hold (0.083). With max-scaled norms (+-2.6 rad) typical
offsets normalise to ~0.05 against unit diffusion noise, so the training signal is drowned
almost everywhere (training sigma has median ~0.83 with shift 5). `prepare_robotwin_xpu_data.py
--delta-norm rms` (now the default) scales each arm joint by its RMS offset over 1-24 frames,
giving unit-scale targets (RMS 1.05, |x| mean 0.50, 0.7% clipped at +-5 on the 8-episode set).
Train with `--qpos-delta-clip 5` (and `--fixed-chunk-span`, which the 24-frame statistics
assume); the clip is stored as `qpos_delta_clip` and the evaluator clamps offsets to it.
Action losses are not comparable across normalisations; compare open-loop errors in radians.

`scripts/diagnose_robotwin_xpu_actions.py` records fixed samples/RNG and per-layer values.
Use `--neutral-qpos-encoder` for neutral-encoder ablation or `--replay /path/to/case_1.pt`
for precision/backend/input ablations; always supply a fresh `--output-dir`.

Step 1: set the Wan model directory first (optional, default `./checkpoints`):

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

Step 2: pre-generate the ActionDiT backbone (interpolated from Wan2.2 DiT):

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/self_grounded_predictor_joint_cross_attn_ve.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

## Data Preparation

`policy_training/` and `alignment/` consume the same on-disk data convention — see
[`data_preprocessing/README.md`](../data_preprocessing/README.md) at the repo root for the full,
single-source-of-truth schema (video-paths list, episode directory layout, camera mapping,
joint/action normalization). The shipped configs (`configs/data/custom*.yaml`) point at this
team's internal cluster paths — replace `data_path` / `cam_mapping_dir` /
`joint_action_mapping_dir` with your own data in that format.

`policy_training/` specifically **requires** the action/joint trajectory (`episode_001.json`) and
text instruction (`instruction.txt`/`instruction.pt`) fields described there — see
[§2.6 of `data_preprocessing/README.md`](../data_preprocessing/README.md#26-per-module-differences)
for the exact per-module requirements. Also set, per dataset id in `configs/data/custom_cross_all.yaml`:
`dataset_fps` (minimum-length filtering and action-frame sampling) and `dataset_image_size`
(`[width, height]`). If your dataset has a different action dimensionality than the shipped
example, update `processor.action_output_dim` / `processor.proprio_output_dim` and the
corresponding `action_dim` in your model config to match.

## Training

### 1) Precompute T5 embedding cache before training

```bash
python scripts/precompute_text_embeds.py task=real_joint_2cam_224_1e-4_pac_headwise_ncp_ve
# multi-GPU:
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=real_joint_2cam_224_1e-4_pac_headwise_ncp_ve
```

### 2) Training

When running a new task for the first time, set `pretrained_norm_stats` in the corresponding
`configs/data/*.yaml` to `null`. After one training run, a `dataset_stats.json` file is generated
in the run directory (`runs/{task_name}/{run_id}/dataset_stats.json`); point `pretrained_norm_stats`
at that file for subsequent runs.

```bash
bash scripts/run_train.sh
```

This is the verified production entrypoint — it composes
`configs/task/real_joint_2cam_224_1e-4_pac_headwise_ncp_ve.yaml`, which selects the
`self_grounded_predictor_joint_cross_attn_ve` model config and the `custom_cross_all` data config.
Override any Hydra field on the command line, e.g. `batch_size=4`.

## Evaluation

`eval/real_openloop/` runs the trained model open-loop against your own episode data (the same
format as [Data Preparation](#data-preparation)), predicting an action chunk from the current
observation and comparing it against ground truth — this is **not** a live-robot control loop, it
replays a recorded dataset:

```bash
bash scripts/eval_openloop.sh
```

Checkpoint and dataset-stats paths are set inside the script; the visual encoder
(`configs/model/*.yaml`'s `visual_encoder.backbone_local_repo`/`backbone_weights_path`/
`siglip_local_weights_path`) currently defaults to internal weight paths with an automatic
fallback to public downloads (`facebookresearch/dinov2` via `torch.hub`, TIMM for SigLIP) when
those fields are unset. Set these fields to paths available on your system, or unset them to use
the public-model fallbacks.

## Acknowledgements

This module's codebase is built on top of
[Fast-WAM: Do World Action Models Need Test-time Future Imagination?](https://arxiv.org/abs/2603.16666)
(Yuan et al.). We thank the Fast-WAM authors for releasing their codebase.

## BibTeX

If you find our work helpful, please consider citing:

```bibtex
@article{chen2026host,
  title   = {Robots acquire manipulation skills in seconds from a single human video},
  author  = {Chen, Guangyan and Wang, Meiling and Cui, Te and Zhou, Zichen and others},
  year    = {2026}
}
```
