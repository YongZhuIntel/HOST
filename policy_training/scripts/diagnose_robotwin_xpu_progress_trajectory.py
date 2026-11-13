"""Compare progress denoising trajectories with matched-noise training targets."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import _ensure_project_src

_ensure_project_src.ensure()

import torch

logger = logging.getLogger(__name__)
PROGRESS_STEPS = (1, 2, 3, 5, 10)


def matched_noisy_progress(scheduler, target: torch.Tensor, noise: torch.Tensor,
                           timestep: torch.Tensor) -> torch.Tensor:
    if target.shape != noise.shape:
        raise ValueError(f"Target/noise shapes differ: {target.shape} vs {noise.shape}")
    if target.ndim != 2 or target.shape[1] != 2:
        raise ValueError(f"Expected progress tensors shaped [B, 2], got {target.shape}")
    if timestep.ndim != 1 or timestep.shape[0] != target.shape[0]:
        raise ValueError(f"Expected one timestep per sample, got {timestep.shape}")
    return scheduler.add_noise(target, noise, timestep)


def progress_errors(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[1] != 2:
        raise ValueError(f"Expected matching progress tensors shaped [B, 2], got "
                         f"{prediction.shape} and {target.shape}")
    prediction = prediction.detach().float()
    target = target.detach().float()
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Progress predictions and targets must be finite")
    errors = (prediction - target).abs().mean(dim=0).cpu().tolist()
    return {
        "local_start_abs_error": float(errors[0]),
        "local_end_abs_error": float(errors[1]),
        "local_mean_abs_error": float(statistics.mean(errors)),
    }


def summarize_rows(rows: list[dict]) -> dict:
    finals = [row for row in rows if row["source"] == "final"]
    trajectories = [row for row in rows if row["source"] == "trajectory"
                    and row["progress_steps"] == 10]
    matched = [row for row in rows if row["source"] == "matched_sigma"]
    conditions = [row for row in rows if row["source"] == "condition"]
    final_samples = {
        steps: {row["sample_index"] for row in finals if row["progress_steps"] == steps}
        for steps in PROGRESS_STEPS
    }
    populated_final_samples = [samples for samples in final_samples.values() if samples]
    if any(not samples for samples in final_samples.values()):
        raise ValueError("Missing final results for at least one progress step count")
    if populated_final_samples and any(
        samples != populated_final_samples[0] for samples in populated_final_samples[1:]
    ):
        raise ValueError("Step-count results do not contain the same paired samples")
    by_steps = []
    for steps in PROGRESS_STEPS:
        group = [row for row in finals if row["progress_steps"] == steps]
        if group:
            by_steps.append({
                "progress_steps": steps,
                "samples": len(group),
                "local_start_mae": statistics.mean(
                    row["local_start_abs_error"] for row in group
                ),
                "local_end_mae": statistics.mean(
                    row["local_end_abs_error"] for row in group
                ),
                "local_mean_mae": statistics.mean(
                    row["local_mean_abs_error"] for row in group
                ),
            })
    by_iteration = []
    for step in range(1, 11):
        rollout = [row for row in trajectories if row["step"] == step]
        references = [row for row in matched if row["step"] == step]
        if not rollout or not references:
            continue
        rollout_by_sample = {row["sample_index"]: row for row in rollout}
        references_by_sample = {row["sample_index"]: row for row in references}
        if rollout_by_sample.keys() != references_by_sample.keys():
            raise ValueError(f"Rollout/reference sample mismatch at iteration {step}")
        by_iteration.append({
            "step": step,
            "sigma": statistics.mean(row["sigma"] for row in rollout),
            "rollout_local_mae": statistics.mean(
                row["local_mean_abs_error"] for row in rollout
            ),
            "rollout_vs_matched_input_mae": statistics.mean(
                row["latent_gap_mean_abs"] for row in references
            ),
            "teacher_inference_condition_local_mae": statistics.mean(
                row["teacher_inference_condition_local_mean_abs_error"]
                for row in references
            ),
            "teacher_training_condition_local_mae": statistics.mean(
                row["teacher_training_condition_local_mean_abs_error"]
                for row in references
            ),
            "teacher_inference_minus_rollout_local_mae": statistics.mean(
                references_by_sample[index][
                    "teacher_inference_condition_local_mean_abs_error"
                ] - rollout_by_sample[index]["local_mean_abs_error"]
                for index in rollout_by_sample
            ),
            "teacher_training_minus_rollout_local_mae": statistics.mean(
                references_by_sample[index][
                    "teacher_training_condition_local_mean_abs_error"
                ] - rollout_by_sample[index]["local_mean_abs_error"]
                for index in rollout_by_sample
            ),
        })
    return {
        "sample_count": len({row["sample_index"] for row in finals}),
        "step_count_results": by_steps,
        "ten_step_iteration_results": by_iteration,
        "training_vs_inference_condition": {
            "samples": len(conditions),
            "first_frame_token_mean_abs": statistics.mean(
                row["first_frame_token_mean_abs"] for row in conditions
            ) if conditions else None,
            "first_frame_t_mod_mean_abs": statistics.mean(
                row["first_frame_t_mod_mean_abs"] for row in conditions
            ) if conditions else None,
            "training_video_sigma_mean": statistics.mean(
                row["training_video_sigma"] for row in conditions
            ) if conditions else None,
        },
    }


@torch.no_grad()
def _build_conditions(model, batch: dict, training_condition_seed: int) -> dict:
    inputs = model.build_inputs(batch)
    if inputs["task_video_latents"] is None:
        raise ValueError("Training sample has no task-video conditioning latents")
    if inputs["first_frame_latents"] is None:
        raise ValueError("Training sample has no first-frame latent")
    if inputs["progress_gt"] is None:
        raise ValueError("Training sample has no progress label")
    if inputs["input_latents"].shape[0] != 1:
        raise ValueError("Progress trajectory diagnostic requires batch size one")

    context = inputs["context"]
    context_mask = inputs["context_mask"]
    latent_dtype = inputs["input_latents"].dtype
    timestep_zero = torch.zeros((1,), device=model.device, dtype=latent_dtype)
    task_video_pre = model.video_expert.pre_dit(
        x=inputs["task_video_latents"],
        timestep=timestep_zero,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=True,
    )
    ff_infer_pre = model.video_expert.pre_dit(
        x=inputs["first_frame_latents"],
        timestep=timestep_zero,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
    )

    torch.manual_seed(training_condition_seed)
    if model.device.type == "xpu":
        torch.xpu.manual_seed_all(training_condition_seed)
    video_noise = torch.randn_like(inputs["input_latents"])
    timestep_video = model.train_video_scheduler.sample_training_t(
        batch_size=1, device=model.device, dtype=latent_dtype,
    )
    noisy_video = model.train_video_scheduler.add_noise(
        inputs["input_latents"], video_noise, timestep_video,
    )
    noisy_video[:, :, 0:1] = inputs["first_frame_latents"]
    video_pre_train = model.video_expert.pre_dit(
        x=noisy_video,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=inputs["action"],
        fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
    )

    return {
        "inputs": inputs,
        "task_video_pre": task_video_pre,
        "ff_infer_pre": ff_infer_pre,
        "video_pre_train": video_pre_train,
        "f_agent_meta": int(video_pre_train["meta"]["grid_size"][0]),
        "f_task_meta": int(task_video_pre["meta"]["grid_size"][0]),
        "video_tokens_per_frame": int(ff_infer_pre["meta"]["tokens_per_frame"]),
        "training_video_sigma": float(
            timestep_video[0].float().item()
            / model.train_video_scheduler.num_train_timesteps
        ),
    }


@torch.no_grad()
def _predict_progress_x0(model, latent: torch.Tensor, timestep: torch.Tensor,
                         task_video_pre: dict, video_pre: dict, f_agent_meta: int,
                         f_task_meta: int, video_tokens_per_frame: int) -> torch.Tensor:
    tokens, freqs, t_mod, context_mask = model._build_noisy_group(
        latents_noisy_progress=latent,
        timestep_progress=timestep,
        task_video_pre=task_video_pre,
        video_pre=video_pre,
        video_tokens_per_frame=video_tokens_per_frame,
        f_task_meta=f_task_meta,
        f_agent_meta=f_agent_meta,
    )
    attention_mask = torch.ones(
        (tokens.shape[1], tokens.shape[1]), dtype=torch.bool, device=model.device,
    )
    output = model.mot.forward_single_expert(
        expert_name="video",
        tokens=tokens,
        freqs=freqs,
        t_mod=t_mod,
        context_payload={"context": task_video_pre["context"], "mask": context_mask},
        attention_mask=attention_mask,
    )
    return model.progress_decoder(output[:, 0, :])


def trace_progress_sampling(model, conditions: dict, steps: int, seed: int) -> list[dict]:
    trace = []
    scheduler = model.infer_progress_scheduler
    original_step = scheduler.step

    def capture_step(model_output, delta, sample, **kwargs):
        timestep = kwargs.get("timestep")
        if timestep is None:
            raise RuntimeError("Progress scheduler did not receive the current timestep")
        point = {
            "step": len(trace) + 1,
            "timestep": timestep.detach().clone(),
            "sigma": float(
                timestep[0].float().item() / scheduler.num_train_timesteps
            ),
            "latent_before": sample.detach().float().cpu().tolist(),
            "prediction": model_output.detach().float().cpu().tolist(),
        }
        updated = original_step(model_output, delta, sample, **kwargs)
        point["latent_after"] = updated.detach().float().cpu().tolist()
        point["latent_before_tensor"] = sample.detach().clone()
        point["prediction_tensor"] = model_output.detach().clone()
        trace.append(point)
        return updated

    with patch.object(scheduler, "step", capture_step), torch.no_grad():
        result = model._infer_progress_stage1(
            task_video_pre=conditions["task_video_pre"],
            ff_infer_pre=conditions["ff_infer_pre"],
            context=conditions["inputs"]["context"],
            context_mask=conditions["inputs"]["context_mask"],
            num_inference_steps=steps,
            f_agent_meta=conditions["f_agent_meta"],
            seed=seed,
        )
    if len(trace) != steps:
        raise RuntimeError(f"Expected {steps} progress predictions, captured {len(trace)}")
    if not torch.equal(result, trace[-1]["prediction_tensor"]):
        raise RuntimeError("Last sample-prediction step did not return the captured x0")
    return trace


def _run_sample(model, batch: dict, sample_index: int, sample_metadata: dict,
                sample_seed: int, inference_seed: int) -> list[dict]:
    conditions = _build_conditions(model, batch, sample_seed + 100_000)
    inputs = conditions["inputs"]
    target = inputs["progress_gt"] * 2.0 - 1.0
    rows = []
    traces = {}
    for steps in PROGRESS_STEPS:
        trace = trace_progress_sampling(model, conditions, steps, inference_seed)
        traces[steps] = trace
        final_error = progress_errors(trace[-1]["prediction_tensor"], target)
        rows.append({
            **sample_metadata,
            "source": "final",
            "sample_index": sample_index,
            "progress_steps": steps,
            "inference_seed": inference_seed,
            "expected_local_progress": target[0].float().cpu().tolist(),
            "predicted_local_progress": trace[-1]["prediction"],
            **final_error,
        })

    ten_step_trace = traces[10]
    initial_noise = ten_step_trace[0]["latent_before_tensor"]
    if abs(ten_step_trace[0]["sigma"] - 1.0) > 1e-6:
        raise RuntimeError("The first progress inference sigma must be 1.0")
    training_video_pre = conditions["video_pre_train"]
    inference_ff_pre = conditions["ff_infer_pre"]
    tpf = conditions["video_tokens_per_frame"]
    train_ff_tokens = training_video_pre["tokens"][:, :tpf]
    infer_ff_tokens = inference_ff_pre["tokens"]
    train_ff_t_mod = training_video_pre["t_mod"][:, :tpf]
    infer_ff_t_mod = inference_ff_pre["t_mod"]
    condition_row = {
        **sample_metadata,
        "source": "condition",
        "sample_index": sample_index,
        "training_video_sigma": conditions["training_video_sigma"],
        "first_frame_token_mean_abs": float(
            (train_ff_tokens.float() - infer_ff_tokens.float()).abs().mean().item()
        ),
        "first_frame_t_mod_mean_abs": float(
            (train_ff_t_mod.float() - infer_ff_t_mod.float()).abs().mean().item()
        ),
    }
    rows.append(condition_row)

    for trace in ten_step_trace:
        timestep = trace["timestep"].to(device=model.device)
        true_noised = matched_noisy_progress(
            model.train_progress_scheduler, target, initial_noise, timestep,
        )
        teacher_inference = _predict_progress_x0(
            model, true_noised, timestep, conditions["task_video_pre"],
            inference_ff_pre, conditions["f_agent_meta"], conditions["f_task_meta"], tpf,
        )
        teacher_training = _predict_progress_x0(
            model, true_noised, timestep, conditions["task_video_pre"],
            training_video_pre, conditions["f_agent_meta"], conditions["f_task_meta"], tpf,
        )
        rollout_latent = trace["latent_before_tensor"]
        rows.append({
            **sample_metadata,
            "source": "trajectory",
            "sample_index": sample_index,
            "progress_steps": 10,
            "step": trace["step"],
            "sigma": trace["sigma"],
            "rollout_latent": trace["latent_before"],
            "rollout_prediction": trace["prediction"],
            "expected_local_progress": target[0].float().cpu().tolist(),
            **progress_errors(trace["prediction_tensor"], target),
        })
        latent_gap = (rollout_latent.float() - true_noised.float()).abs()
        rows.append({
            **sample_metadata,
            "source": "matched_sigma",
            "sample_index": sample_index,
            "progress_steps": 10,
            "step": trace["step"],
            "sigma": trace["sigma"],
            "rollout_latent": trace["latent_before"],
            "true_noised_latent": true_noised.detach().float().cpu().tolist(),
            "latent_gap_mean_abs": float(latent_gap.mean().item()),
            "latent_gap_max_abs": float(latent_gap.max().item()),
            "teacher_inference_condition_prediction": (
                teacher_inference.detach().float().cpu().tolist()
            ),
            "teacher_training_condition_prediction": (
                teacher_training.detach().float().cpu().tolist()
            ),
            "expected_local_progress": target[0].float().cpu().tolist(),
            "teacher_inference_condition_local_mean_abs_error": progress_errors(
                teacher_inference, target,
            )["local_mean_abs_error"],
            "teacher_training_condition_local_mean_abs_error": progress_errors(
                teacher_training, target,
            )["local_mean_abs_error"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(
        "/llm/datasets/HOST/robotwin_overfit4_rms"
    ))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--text-device", default="xpu:1")
    parser.add_argument("--episode-indices", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--samples-per-episode", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inference-seed", type=int, default=0)
    args = parser.parse_args()
    if args.device != "xpu:0" or args.text_device != "xpu:1":
        parser.error("This diagnostic reserves xpu:0 for inference and xpu:1 for text encoding")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.samples_per_episode < 1 or args.seed < 0 or args.inference_seed < 0:
        parser.error("Sample count must be positive and seeds nonnegative")
    if (not args.episode_indices or len(set(args.episode_indices)) != len(args.episode_indices)
            or any(index < 0 or index >= 8 for index in args.episode_indices)):
        parser.error("--episode-indices must contain unique indices in [0, 8)")
    from hydra.utils import instantiate

    from diagnose_robotwin_xpu_progress_special import _capture_training_sample
    from prepare_robotwin_xpu_data import DATASET, VIEWS, write_json
    from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator

    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(args.model_root / "diffsynth"),
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1",
        HF_HOME=str(args.model_root / ".cache/huggingface"),
        TORCH_HOME=str(args.model_root / ".cache/torch"), XFORMERS_DISABLED="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval/real_openloop"))
    from self_grounded_predictor_eval import SelfGroundedPredictorEval

    evaluator = SelfGroundedPredictorEval(
        checkpoint_dir=str(args.checkpoint_dir), dataset_name=DATASET, views=VIEWS,
        device=args.device, text_device=args.text_device,
    )
    model = evaluator.model
    if model.progress_prediction_type != "sample" or not model.use_noisy_progress_group:
        raise ValueError("Requires sample progress prediction and the noisy progress group")
    if model.infer_progress_scheduler.shift != model.train_progress_scheduler.shift:
        raise ValueError("Training and inference progress scheduler shifts must match")
    model.eval()
    dataset = instantiate(evaluator.config.data.train)
    if len(dataset) != 8:
        raise ValueError(f"Expected eight checkpoint training episodes, got {len(dataset)}")
    if Path(evaluator.config.data.train.data_path).resolve() != (
        args.data_dir / "train" / f"{DATASET}_video_paths.json"
    ).resolve():
        raise ValueError("The selected data directory does not match the checkpoint config")
    collator = CustomCollator(context_len=int(evaluator.config.data.train.context_len))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    sample_index = 0
    with (args.output_dir / "rows.jsonl").open("x") as stream:
        for episode_index in args.episode_indices:
            for repetition in range(args.samples_per_episode):
                sample_seed = args.seed + sample_index
                sample, captured = _capture_training_sample(
                    dataset, episode_index, sample_seed,
                )
                batch = collator([sample])
                if batch is None:
                    raise RuntimeError(f"Training sample {sample_index} was filtered")
                if any(batch["task_video_dropped"]) or not batch["context_mask"].any():
                    raise RuntimeError("Training sample dropped required progress conditioning")
                metadata = {
                    "episode_index": episode_index,
                    "task_episode": captured["task_episode"],
                    "agent_start_idx": captured["agent_start_idx"],
                    "agent_frame_indices": captured["agent_frame_indices"],
                    "anchor": captured["anchor"],
                    "sampled_keyframes": captured["sampled_keyframes"],
                    "video_indices": captured["video_indices"],
                    "sample_seed": sample_seed,
                }
                sample_rows = _run_sample(
                    model, batch, sample_index, metadata, sample_seed,
                    args.inference_seed,
                )
                rows.extend(sample_rows)
                for row in sample_rows:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                sample_index += 1
                logger.info("training sample %d/%d done", sample_index,
                            len(args.episode_indices) * args.samples_per_episode)
    write_json(args.output_dir / "summary.json", {
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_dir": str(args.data_dir),
        "data_config_path": str(evaluator.config.data.train.data_path),
        "progress_prediction_type": model.progress_prediction_type,
        "training_progress_shift": model.train_progress_scheduler.shift,
        "inference_progress_shift": model.infer_progress_scheduler.shift,
        "progress_steps": list(PROGRESS_STEPS),
        "episode_indices": args.episode_indices,
        "samples_per_episode": args.samples_per_episode,
        "inference_seed": args.inference_seed,
        "results": summarize_rows(rows),
    })
    logger.info("Wrote %d diagnostic rows for %d samples to %s",
                len(rows), sample_index, args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
