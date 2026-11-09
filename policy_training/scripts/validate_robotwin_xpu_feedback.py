"""Bounded feedback-fix validation: spike gradients, three updates, resume, inference.

Run inside test-image_zy_b8.1_conda with HOST_Policy. Uses trusted local checkpoints;
creates new outputs only and never updates the source checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import _ensure_project_src

_ensure_project_src.ensure()

from omegaconf import OmegaConf

from prepare_robotwin_xpu_data import write_json


def training_command(checkpoint: Path, output: Path, target: int, *, enable_mask: bool) -> list[str]:
    config = OmegaConf.load(checkpoint / "config.yaml")
    scripts = Path(__file__).resolve().parent
    command = [
        sys.executable, str(scripts / "train_robotwin_xpu_stage1.py"),
        "--resume", str(checkpoint), "--output-dir", str(output), "--max-steps", str(target),
        "--save-every", str(target), "--data-dir", str(Path(config.data.train.data_path).parent.parent),
        "--learning-rate", str(config.learning_rate),
        "--gradient-accumulation-steps", str(config.gradient_accumulation_steps),
        "--qpos-encoder-init", config.qpos_encoder_init,
        "--action-mode", config.get("action_mode", "absolute"),
        "--qpos-delta-clip", str(config.data.train.get("qpos_delta_clip", 1.0)),
        "--proprio-lr-scale", str(config.get("proprio_lr_scale", 1.0)),
        "--max-action-loss", str(config.max_action_loss), "--max-skipped-microbatches", "0",
        "--seed", str(config.seed), "--device", str(config.device),
        "--activation-offload" if config.activation_offload else "--no-activation-offload",
    ]
    for name, prefix in (("action_lora", "lora"), ("video_lora", "video-lora")):
        lora = config.get(name) or {}
        command += [f"--{prefix}-rank", str(lora.get("rank", 0)),
                    f"--{prefix}-alpha", str(lora.get("alpha", 0.0))]
    if config.data.train.sampling_interval_min_mult == config.data.train.sampling_interval_max_mult == 1.0:
        command.append("--fixed-chunk-span")
    if enable_mask:
        command += ["--video-progress-keys", "mask"]
    return command


def inference_smoke(checkpoint: Path, output: Path) -> None:
    import torch
    from hydra.utils import instantiate
    from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

    root = Path("/llm/models/HOST")
    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(root / "diffsynth"), DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1", HF_HOME=str(root / ".cache/huggingface"),
        TORCH_HOME=str(root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval
    from prepare_robotwin_xpu_data import DATASET, VIEWS

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(checkpoint), dataset_name=DATASET, views=VIEWS,
        device="xpu:0", text_device="xpu:1", diffusion_steps=2,
    )
    model = evaluator.model
    if model.mot.video_progress_keys != "mask":
        raise RuntimeError("Evaluator did not inherit masked feedback policy")
    batch = CustomCollator(512)([instantiate(evaluator.config.data.train)._get_single_item(0)])
    calls = {"video": 0, "action": 0}

    def check_mask(expert):
        def hook(_module, _inputs, kwargs):
            first_key = kwargs["ctx_mask"][..., 0]
            if expert == "video" and first_key.any():
                raise RuntimeError("Inference video progress key was not masked")
            if expert == "action" and not first_key.any():
                raise RuntimeError("Inference action progress key was unexpectedly masked")
            calls[expert] += 1
        return hook

    handles = [
        block.task_video_cross_attn.register_forward_pre_hook(check_mask(name), with_kwargs=True)
        for name, expert in (("video", model.video_expert), ("action", model.action_expert))
        for block in expert.blocks if block.task_video_cross_attn is not None
    ]
    try:
        result = model.infer_joint(
            prompt=None, input_image=batch["video"][:, :, 0].to(model.device), num_video_frames=5,
            action_horizon=evaluator.max_action_len, context=batch["context"].to(model.device),
            context_mask=batch["context_mask"].to(model.device), proprio=batch["proprio"].reshape(1, -1),
            task_video=batch["task_video"][0], num_inference_steps=2, seed=42,
            test_action_with_infer_action=False, task_video_dropped=False,
        )
    finally:
        for handle in handles:
            handle.remove()
    expected = (1, evaluator.max_action_len, evaluator.action_dim)
    action = result["action"]
    # infer_joint returns unbatched CPU actions.
    if tuple(action.shape) != expected[1:] or not torch.isfinite(action).all():
        raise RuntimeError(f"Invalid inference action shape/values: {tuple(action.shape)}")
    if not torch.isfinite(result["progress"]).all() or not all(calls.values()):
        raise RuntimeError("Invalid progress or unexercised inference feedback path")
    write_json(output, {
        "status": "passed", "video_progress_keys": model.mot.video_progress_keys,
        "action_shape": list(action.shape), "all_outputs_finite": True, "attention_calls": calls,
        "diffusion_steps": 2, "policy_quality": "not_evaluated",
    })


def finish_validation(output: Path, replays: list[dict], resumed: Path) -> None:
    import torch

    train = json.loads((output / "train/training_report.json").read_text())
    resume = json.loads((output / "resume/training_report.json").read_text())
    for report in (train, resume):
        if report["status"] != "passed" or report["skipped_microbatches"] or report["video_progress_keys"] != "mask":
            raise RuntimeError("Feedback training/resume validation failed")
    if resume["feedback_policy_transition"] is not None:
        raise RuntimeError("Resume did not automatically inherit the saved feedback policy")
    if train["steps"] != 3 or resume["steps"] != 1:
        raise RuntimeError("Expected exactly three short updates and one resumed update")
    before = torch.load(output / "train" / f"step_{train['last_step']['step']}" / "training_state.pt",
                        map_location="cpu", weights_only=False)
    after = torch.load(resumed / "training_state.pt", map_location="cpu", weights_only=False)
    if after["step"] != before["step"] + 1:
        raise RuntimeError("Incorrect restored training step")
    old_optimizer, new_optimizer = before["optimizer"], after["optimizer"]
    if old_optimizer["param_groups"] != new_optimizer["param_groups"]:
        raise RuntimeError("Optimizer parameter groups changed during resume")
    if old_optimizer["state"].keys() != new_optimizer["state"].keys():
        raise RuntimeError("Optimizer state entries changed during resume")
    for key, values in old_optimizer["state"].items():
        if not torch.equal(new_optimizer["state"][key]["step"], values["step"] + 1):
            raise RuntimeError(f"Optimizer counter was not preserved/incremented: {key}")
    config = OmegaConf.load(resumed / "config.yaml")
    expected_cursor = (
        (before["sampler"]["cursor"] + config.gradient_accumulation_steps - 1)
        % len(before["sampler"]["order"])
    ) + 1
    if after["sampler"]["cursor"] != expected_cursor:
        raise RuntimeError("Restored sampler cursor did not advance by the effective microbatch count")
    state_check = {
        "status": "passed", "optimizer_state_entries": len(old_optimizer["state"]),
        "optimizer_counters_incremented_once": True,
        "sampler_cursor": after["sampler"]["cursor"], "expected_sampler_cursor": expected_cursor,
    }
    inference = json.loads((output / "inference_report.json").read_text())
    if inference["status"] != "passed":
        raise RuntimeError("Feedback inference validation failed")
    write_json(output / "validation_report.json", {
        "status": "passed", "scope": "feedback_short_train_resume_inference", "spikes": replays,
        "train": train, "resume": resume, "inference": inference,
        "resume_state_check": state_check,
        "checkpoint": str(resumed), "long_run_stability": "not_evaluated",
    })
    print(f"Validation passed: {output / 'validation_report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--spike-case", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()
    if args.inference_only:
        inference_smoke(args.resume, args.output_dir / "inference_report.json")
        return
    completion = json.loads((args.resume / "complete.json").read_text())
    if not (args.resume / "training_state.pt").is_file():
        raise ValueError("A complete resumable checkpoint is required")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent

    def run(name, command):
        print(f"==== {name}: {' '.join(command)}", flush=True)
        with (args.output_dir / f"{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    replays = []
    for index, case in enumerate(args.spike_case):
        output = args.output_dir / f"spike_{index}"
        run(f"spike_{index}", [
            sys.executable, str(scripts / "replay_robotwin_xpu_spike.py"),
            "--case", str(case), "--output-dir", str(output),
            "--video-progress-keys", "mask", "--check-gradients",
        ])
        replays.append(json.loads((output / "replay.json").read_text()))
    step = int(completion["step"]) + 3
    run("short_train", training_command(args.resume, args.output_dir / "train", step, enable_mask=True))
    checkpoint = args.output_dir / "train" / f"step_{step}"
    run("resume", training_command(checkpoint, args.output_dir / "resume", step + 1, enable_mask=False))
    resumed = args.output_dir / "resume" / f"step_{step + 1}"
    run("inference", [
        sys.executable, str(Path(__file__).resolve()), "--resume", str(resumed),
        "--output-dir", str(args.output_dir), "--inference-only",
    ])
    finish_validation(args.output_dir, replays, resumed)


if __name__ == "__main__":
    main()
