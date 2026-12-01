"""Single-XPU Stage 1 qpos transfer using HOST's existing staged-freeze policy."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import resource
import time

import _ensure_project_src

_ensure_project_src.ensure()

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

from prepare_robotwin_xpu_data import DELTA_KEYS, TRAIN_TASKS, WIDTHS, write_json
from validate_robotwin_xpu import build_config, load_released_weights
from self_grounded_prediction.datasets.custom.mydatasets import CustomCollator
from self_grounded_prediction.models.wan22.lora import LORA_EXPERTS, BlockLoRA
from self_grounded_prediction.trainer import Wan22Trainer
from self_grounded_prediction.utils.stage1_checkpoint import (
    file_sha256, load_trainable_checkpoint, save_trainable_checkpoint,
    trainable_names, verify_frozen_base,
)
from self_grounded_prediction.utils.pytorch_utils import resolve_torch_device

logger = logging.getLogger(__name__)

SWITCHABLE_RESUME_DATA_FIELDS = {
    f"{split}.{field}"
    for split in ("train", "val")
    for field in ("data_path", "cam_mapping_dir", "joint_action_mapping_dir")
} | {f"{split}.qpos_delta_norm_mode" for split in ("train", "val")}


def balanced_recovery_index(index, recovery_slots, sampler_size, dataset_size, rng, probability=None):
    if index not in recovery_slots:
        return index
    recovery_count = dataset_size - sampler_size
    if recovery_count <= 0:
        raise ValueError("Recovery slots require recovery episodes")
    if probability is None:
        offset = rng.randrange(len(recovery_slots) + recovery_count)
        return sampler_size + offset - len(recovery_slots) if offset >= len(recovery_slots) else index
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Recovery mixture probability must be between 0 and 1")
    return sampler_size + rng.randrange(recovery_count) if rng.random() < probability else index


def load_fixed_sample_specs(path: Path, data_dir: Path) -> list[dict]:
    cases = json.loads(path.read_text())
    if not isinstance(cases, dict) or not isinstance(cases.get("cases"), list) or not cases["cases"]:
        raise ValueError(f"Fixed-sample file must contain a non-empty 'cases' list: {path}")
    specs = []
    for case in cases["cases"]:
        task = case["task"]
        if task not in TRAIN_TASKS:
            raise ValueError(f"Unknown fixed-sample task: {task}")
        episode = int(case["episode"])
        demo_episode = int(case["demo_episode"])
        frame = int(case["frame"])
        anchor = int(case.get("demo_window_anchor", 3))
        if min(episode, demo_episode, frame, anchor) < 0:
            raise ValueError(f"Fixed-sample indices must be non-negative: {case}")
        episode_path = data_dir / "train" / task / f"episode{episode}"
        demo_path = data_dir / "train" / task / f"episode{demo_episode}"
        for directory in (episode_path, demo_path):
            if not directory.is_dir():
                raise FileNotFoundError(f"Fixed-sample episode directory not found: {directory}")
        episode_data = json.loads(
            (episode_path / f"{episode_path.name}.json").read_text()
        )["data"]
        if frame + 1 >= len(episode_data):
            raise ValueError(
                f"Fixed-sample frame {frame} has no following action frame in {episode_path}"
            )
        task_paths = json.loads((episode_path / "task_paths.json").read_text()).get("same", [])
        if sum(Path(candidate).resolve() == demo_path.resolve() for candidate in task_paths) != 1:
            raise ValueError(
                f"Fixed demonstration {demo_path} must occur exactly once in "
                f"{episode_path / 'task_paths.json'}"
            )
        specs.append({
            "episode_path": str(episode_path.resolve()),
            "frame": frame,
            "demo_episode_path": str(demo_path.resolve()),
            "demo_window_anchor": anchor,
        })
    return specs


def build_training_config(args):
    config = build_config(args.model_root.resolve(), 10)
    config.data = OmegaConf.load(args.data_dir / "data_config.yaml").data
    config.model.mot_checkpoint_mixed_attn = True
    config.model.video_dit_config.use_gradient_checkpointing = True
    config.model.action_dit_config.use_gradient_checkpointing = True
    config.model.video_progress_keys = args.video_progress_keys or "legacy"
    train_shift = float(config.model.action_scheduler.train_shift)
    if args.action_noise_sampling_shift is not None:
        if not np.isfinite(args.action_noise_sampling_shift) or args.action_noise_sampling_shift <= 0:
            raise ValueError("--action-noise-sampling-shift must be finite and positive")
        config.model.action_scheduler.sampling_shift = args.action_noise_sampling_shift
    else:
        configured_sampling_shift = config.model.action_scheduler.get("sampling_shift")
        config.model.action_scheduler.sampling_shift = float(
            train_shift if configured_sampling_shift is None else configured_sampling_shift
        )
    config.device = args.device
    config.stage = 1
    config.learning_rate = args.learning_rate
    config.max_steps = args.max_steps
    config.gradient_accumulation_steps = args.gradient_accumulation_steps
    config.batch_size = 1
    config.activation_offload = args.activation_offload
    config.qpos_encoder_init = args.qpos_encoder_init
    config.action_mode = args.action_mode
    config.proprio_lr_scale = args.proprio_lr_scale
    for name, rank, alpha in (("action_lora", args.lora_rank, args.lora_alpha),
                              ("video_lora", args.video_lora_rank, args.video_lora_alpha)):
        config[name] = None if rank == 0 else {
            "rank": rank, "alpha": alpha, "targets": list(BlockLoRA.DEFAULT_TARGETS),
        }
    for split in ("train", "val"):
        if split not in config.data:
            continue
        if args.action_mode == "qpos_delta":
            config.data[split].qpos_delta_keys = list(DELTA_KEYS)
            config.data[split].qpos_delta_clip = args.qpos_delta_clip
        if args.fixed_chunk_span:
            # Without demo-conditioned timing, random 0.5x-2x spans make the chunk speed
            # ambiguous from the observation; same-speed RoboTwin demos do not need them.
            config.data[split].sampling_interval_min_mult = 1.0
            config.data[split].sampling_interval_max_mult = 1.0
    if args.fixed_samples:
        if not args.fixed_chunk_span:
            raise ValueError("--fixed-samples requires --fixed-chunk-span")
        config.data.train.fixed_samples = load_fixed_sample_specs(args.fixed_samples, args.data_dir)
        config.data.train.task_video_random_offset = False
        config.data.train.task_video_drop_prob = 0.0
    config.max_action_loss = args.max_action_loss
    config.mixed_precision = "bf16"
    config.seed = args.seed
    config.output_dir = str(args.output_dir.resolve())
    return config


def resolve_feedback_policy(config, previous, requested):
    old_policy = previous.model.get("video_progress_keys", "legacy") if previous is not None else "legacy"
    policy = requested if requested is not None else old_policy
    if policy not in ("legacy", "mask"):
        raise ValueError(f"Unknown video_progress_keys policy: {policy}")
    config.model.video_progress_keys = policy
    transition = None
    if previous is not None and policy != old_policy:
        transition = {"from": old_policy, "to": policy}
        logger.warning("Explicit resume behavior change: video_progress_keys %s -> %s; "
                       "weights/optimizer/RNG are preserved", old_policy, policy)
    return transition


def resolve_tail_sampling_policy(config, previous, requested):
    old_policy = bool(previous.data.train.get("sample_episode_tail", False)) if previous is not None else False
    policy = old_policy if requested is None and previous is not None else (
        bool(config.data.train.get("sample_episode_tail", False)) if requested is None else requested
    )
    config.data.train.sample_episode_tail = policy
    if previous is not None and policy != old_policy:
        logger.warning("Explicit resume behavior change: sample_episode_tail %s -> %s; "
                       "weights/optimizer/RNG are preserved", old_policy, policy)
        return {"from": old_policy, "to": policy}
    return None


def resolve_action_sampling_shift_transition(previous_scheduler, current_scheduler, explicit_shift):
    old_shift = float(previous_scheduler.get("sampling_shift", previous_scheduler["train_shift"]))
    new_shift = float(current_scheduler["sampling_shift"])
    if old_shift == new_shift:
        return None
    if explicit_shift is None:
        raise ValueError(
            "Resume action sampling shift differs; specify "
            "--action-noise-sampling-shift to confirm this intentional change"
        )
    return {
        "from": old_shift,
        "to": new_shift,
        "weight_shift_unchanged": float(previous_scheduler["train_shift"]),
    }


def _changed_config_paths(previous, current, prefix=""):
    if isinstance(previous, dict) and isinstance(current, dict):
        changes = []
        for key in sorted(set(previous) | set(current)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in previous or key not in current:
                changes.append(path)
            else:
                changes.extend(_changed_config_paths(previous[key], current[key], path))
        return changes
    return [] if previous == current else [prefix]


def resolve_resume_data_change(previous_data, current_data, *, allow_data_change: bool):
    changed = _changed_config_paths(previous_data, current_data)
    if not changed:
        return None
    unexpected = sorted(set(changed) - SWITCHABLE_RESUME_DATA_FIELDS)
    if unexpected:
        raise ValueError(
            "Resume data change includes incompatible fields (only train/val data and mapping "
            "paths plus qpos-delta normalization mode can switch): "
            f"{', '.join(unexpected)}"
        )
    if not allow_data_change:
        raise ValueError(
            "Resume data paths/mappings differ; pass --allow-data-change to explicitly "
            "accept the new dataset and normalization mappings"
        )
    return changed


def _directory_sha256(path: Path) -> str:
    if not path.is_dir():
        raise FileNotFoundError(f"Data mapping directory not found: {path}")
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"Data mapping directory is empty: {path}")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(item)))
    return digest.hexdigest()


def build_resume_data_transition(previous_data, current_data, previous_root: Path,
                                 current_root: Path, changed_fields: list[str],
                                 source_checkpoint: Path) -> dict:
    def describe(data, root):
        root = root.resolve()
        data_config_sha256 = file_sha256(root / "data_config.yaml")
        validation_report_path = root / "data_validation_report.json"
        validation_report = json.loads(validation_report_path.read_text())
        if (validation_report.get("status") != "passed"
                or validation_report.get("data_config_sha256") != data_config_sha256):
            raise ValueError(f"Dataset validation report does not match data config: {root}")
        return {
            "data_dir": str(root),
            "train_data_path": data["train"]["data_path"],
            "val_data_path": data["val"]["data_path"],
            "data_config_sha256": data_config_sha256,
            "validation_report_sha256": file_sha256(validation_report_path),
            "mapping_sha256": {
                split: {
                    "camera": _directory_sha256(Path(values["cam_mapping_dir"])),
                    "joint_action": _directory_sha256(
                        Path(values["joint_action_mapping_dir"]),
                    ),
                }
                for split, values in data.items()
            },
        }

    return {
        "kind": "explicit_data_and_normalization_switch",
        "source_checkpoint": str(source_checkpoint.resolve()),
        "changed_fields": sorted(changed_fields),
        "sampler_state": "reset_for_new_dataset",
        "from": describe(previous_data, previous_root),
        "to": describe(current_data, current_root),
    }


def initialize_qpos_encoder(model, mode: str, *, resuming: bool) -> None:
    if mode not in ("released", "neutral", "random"):
        raise ValueError(f"Unknown qpos encoder initialization: {mode}")
    if resuming or mode == "released":
        return
    encoder = model.proprio_encoder
    if not isinstance(encoder, torch.nn.Linear) or encoder.in_features != 20:
        raise ValueError("Neutral/random qpos initialization requires the 20-input linear proprio encoder")
    # The pretrained input columns encode end-effector pose, not qpos. Keep the
    # neutral-state bias while learning the new input semantics from real qpos.
    with torch.no_grad():
        if mode == "neutral":
            encoder.weight.zero_()
        else:
            # Zero weights learn ~30x below the released scale in 200 steps, so the
            # policy barely sees its state. Draw qpos columns at the released per-column
            # scale with random directions; padded columns stay zero.
            qpos_dim = sum(WIDTHS)
            released = encoder.weight.float()
            column_std = released[:, :qpos_dim].std(dim=0)
            weight = torch.zeros_like(released)
            weight[:, :qpos_dim] = torch.randn_like(released[:, :qpos_dim]) * column_std
            encoder.weight.copy_(weight.to(encoder.weight.dtype))
    logger.info("Initialized qpos encoder weights (%s); preserved bias and trainable real-qpos input", mode)


def build_optimizer(model, learning_rate: float, proprio_lr_scale: float, loras=()):
    proprio = [parameter for parameter in model.proprio_encoder.parameters() if parameter.requires_grad]
    proprio_ids = {id(parameter) for parameter in proprio}
    others = [parameter for parameter in model.parameters()
              if parameter.requires_grad and id(parameter) not in proprio_ids]
    groups = [{"params": others, "lr": learning_rate}]
    if proprio:
        groups.append({"params": proprio, "lr": learning_rate * proprio_lr_scale})
    for lora in loras:
        groups.append({"params": list(lora.parameters()), "lr": learning_rate})
    return torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.95), foreach=False)


def save_training_checkpoint(model, optimizer, config, step, sampler_state, output, loras=None,
                             base_metadata=None):
    output.mkdir()
    OmegaConf.save(config, output / "config.yaml")
    weights = output / "checkpoints" / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / f"step_{step:06d}.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    if base_metadata is None:
        model.save_checkpoint(temporary, step=step)
    else:
        save_trainable_checkpoint(model, temporary, step, *base_metadata)
    temporary.replace(checkpoint)
    for name, lora in (loras or {}).items():
        # Kept separate from the model weights; the evaluator attaches them from config.
        temporary = output / f"{name}.pt.tmp"
        lora.save(temporary)
        temporary.replace(output / f"{name}.pt")
    state = {
        "optimizer": optimizer.state_dict(), "step": step, "sampler": sampler_state,
        "torch_rng": torch.get_rng_state(), "xpu_rng": torch.xpu.get_rng_state(model.device),
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
    }
    temporary = output / "training_state.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(output / "training_state.pt")
    write_json(output / "complete.json", {"stage": 1, "step": step})
    logger.info("Saved model/config/resumable state: %s", output)


MAX_SPIKE_DUMPS = 3


def dump_spike_case(path, model, loras, config, sample, rng_before, step, action_loss):
    """Save what replay_robotwin_xpu_spike.py needs to reproduce a guarded loss spike.

    Frozen weights are the released checkpoint, so only trainable tensors are stored.
    """
    torch.save({
        "step": step, "action_loss": action_loss,
        "config": OmegaConf.to_container(config, resolve=True),
        "sample": sample, "torch_rng": rng_before[0], "xpu_rng": rng_before[1],
        "trainable": {name: parameter.detach().cpu() for name, parameter in model.named_parameters()
                      if parameter.requires_grad},
        "loras": {name: {"config": lora.config, "state_dict": lora.state_dict()}
                  for name, lora in loras.items()},
    }, path)
    logger.error("Saved loss-spike case for replay: %s", path)


def train(args):
    if (args.max_steps < 1 or args.gradient_accumulation_steps < 1
            or args.save_every < 1
            or (args.save_every_updates is not None and args.save_every_updates < 1)):
        raise ValueError("Steps, accumulation and save interval must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if not np.isfinite(args.max_action_loss) or args.max_action_loss <= 0:
        raise ValueError("max_action_loss must be finite and positive")
    if not np.isfinite(args.proprio_lr_scale) or args.proprio_lr_scale <= 0:
        raise ValueError("proprio_lr_scale must be finite and positive")
    if args.allow_data_change and args.resume is None:
        raise ValueError("--allow-data-change requires --resume")
    if args.reset_data_sampler and args.resume is None:
        raise ValueError("--reset-data-sampler requires --resume")
    if (args.action_noise_sampling_shift is not None
            and (not np.isfinite(args.action_noise_sampling_shift)
                 or args.action_noise_sampling_shift <= 0)):
        raise ValueError("--action-noise-sampling-shift must be finite and positive")
    if args.probe:
        resumed_step = 0
        if args.resume:
            if not (args.resume / "complete.json").is_file():
                raise ValueError(f"Incomplete checkpoint: {args.resume}")
            resumed_step = int(json.loads((args.resume / "complete.json").read_text())["step"])
        if (args.max_steps - resumed_step) * args.gradient_accumulation_steps > 10:
            raise ValueError("Probe is limited to 10 forward/backward microbatches")
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 4096:
        raise RuntimeError("Raise this shell's file limit first: ulimit -n 65536")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    completion = None
    if args.resume:
        if not (args.resume / "complete.json").is_file():
            raise ValueError(f"Incomplete checkpoint: {args.resume}")
        if not (args.resume / "training_state.pt").is_file():
            raise ValueError(f"Checkpoint has no resumable training state: {args.resume}")
        completion = json.loads((args.resume / "complete.json").read_text())
    report_path = args.data_dir / "data_validation_report.json"
    data_report = json.loads(report_path.read_text())
    if data_report["status"] != "passed" or data_report["data_config_sha256"] != hashlib.sha256(
        (args.data_dir / "data_config.yaml").read_bytes()
    ).hexdigest():
        raise ValueError("Run validate_robotwin_xpu_data.py successfully before training")
    model_root = args.model_root.resolve()
    for key, value in {
        "DIFFSYNTH_MODEL_BASE_PATH": str(model_root / "diffsynth"),
        "DIFFSYNTH_SKIP_DOWNLOAD": "true", "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(model_root / ".cache/huggingface"),
        "TORCH_HOME": str(model_root / ".cache/torch"), "XFORMERS_DISABLED": "1",
    }.items():
        os.environ[key] = value
    torch.hub.set_dir(str(model_root / ".cache/torch/hub"))
    device = resolve_torch_device(args.device)
    if device.type != "xpu":
        raise ValueError("Stage 1 entry point requires XPU")
    torch.xpu.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.xpu.manual_seed_all(args.seed)
    config = build_training_config(args)
    previous = OmegaConf.load(args.resume / "config.yaml") if args.resume else None
    feedback_transition = resolve_feedback_policy(config, previous, args.video_progress_keys)
    tail_transition = resolve_tail_sampling_policy(config, previous, args.sample_episode_tail)
    if tail_transition:
        config.resume_tail_sampling_transition = {
            **tail_transition, "source_checkpoint": str(args.resume.resolve()),
        }
    elif previous is not None and previous.get("resume_tail_sampling_transition") is not None:
        config.resume_tail_sampling_transition = OmegaConf.to_container(
            previous.resume_tail_sampling_transition, resolve=True,
        )
    sampling_shift_transition = (
        resolve_action_sampling_shift_transition(
            previous.model.action_scheduler, config.model.action_scheduler,
            args.action_noise_sampling_shift,
        )
        if previous is not None else None
    )
    if sampling_shift_transition:
        logger.warning(
            "Explicit resume change: action noise sampling shift %g -> %g; "
            "action training_weight still uses train_shift=%g",
            sampling_shift_transition["from"], sampling_shift_transition["to"],
            sampling_shift_transition["weight_shift_unchanged"],
        )
    data_transition_fields = None
    if previous is not None:
        previous_values = OmegaConf.to_container(previous, resolve=True)
        current_values = OmegaConf.to_container(config, resolve=True)
        previous_values["model"].setdefault("video_progress_keys", "legacy")
        previous_values["model"]["action_scheduler"].setdefault(
            "sampling_shift", previous_values["model"]["action_scheduler"]["train_shift"]
        )
        if feedback_transition:
            previous_values["model"]["video_progress_keys"] = config.model.video_progress_keys
        if sampling_shift_transition:
            previous_values["model"]["action_scheduler"]["sampling_shift"] = (
                config.model.action_scheduler.sampling_shift
            )
        for split, values in previous_values["data"].items():
            if split == "train":
                values.setdefault("sample_episode_tail", False)
                if tail_transition:
                    values["sample_episode_tail"] = tail_transition["to"]
            if "qpos_delta_clip" in current_values["data"].get(split, {}):
                values.setdefault("qpos_delta_clip", 1.0)
            if args.fixed_samples and split == "train":
                if "fixed_samples" not in values:
                    values["fixed_samples"] = current_values["data"][split]["fixed_samples"]
                    logger.warning("Explicit resume change: restricting training to %d fixed samples",
                                   len(values["fixed_samples"]))
                if values.get("task_video_random_offset", True) and not current_values["data"][split][
                    "task_video_random_offset"
                ]:
                    values["task_video_random_offset"] = False
                    logger.warning("Explicit resume change: disable random offsets for fixed demo windows")
        data_transition_fields = resolve_resume_data_change(
            previous_values["data"], current_values["data"],
            allow_data_change=args.allow_data_change,
        )
        if data_transition_fields:
            config.resume_data_transition = build_resume_data_transition(
                previous_values["data"], current_values["data"],
                Path(previous_values["data"]["train"]["data_path"]).parent.parent,
                args.data_dir, data_transition_fields, args.resume,
            )
            logger.warning(
                "Explicit resume data/normalization switch: %s -> %s; fingerprints saved in checkpoint",
                config.resume_data_transition["from"]["data_dir"],
                config.resume_data_transition["to"]["data_dir"],
            )
        elif previous.get("resume_data_transition") is not None:
            config.resume_data_transition = OmegaConf.to_container(
                previous.resume_data_transition, resolve=True,
            )
        legacy_defaults = {"action_mode": "absolute", "proprio_lr_scale": 1.0,
                           "action_lora": None, "video_lora": None}
        for field in (
            "data", "model", "gradient_accumulation_steps", "learning_rate", "activation_offload",
            "qpos_encoder_init", "max_action_loss", "action_mode", "proprio_lr_scale", "action_lora",
            "video_lora",
        ):
            if field == "data" and data_transition_fields:
                continue
            if previous_values.get(field, legacy_defaults.get(field)) != current_values[field]:
                raise ValueError(f"Resume configuration mismatch: {field}")
    args.output_dir.mkdir(parents=True)
    OmegaConf.save(config, args.output_dir / "config.yaml")
    dataset = instantiate(config.data.train)
    sampler_size = len(dataset)
    recovery_slots = set()
    if data_report.get("recovery_episodes"):
        if not args.balance_recovery_tasks:
            raise ValueError("Recovery datasets require --balance-recovery-tasks")
        paths_file = Path(config.data.train.data_path)
        matching_maps = list(Path(config.data.train.joint_action_mapping_dir).glob(
            "robotwin_aloha_joint_joint_action_mapping.json"
        ))
        if (len(matching_maps) != 1 or file_sha256(matching_maps[0]) != data_report["mapping_sha256"]
                or file_sha256(paths_file) != data_report["train_list_sha256"]):
            raise ValueError("Recovery lists/mappings changed after validation")
        paths = json.loads(paths_file.read_text())
        sampler_size = len(paths) - data_report["recovery_episodes"]
        if len(paths) != len(dataset) or not 0 < sampler_size < len(paths):
            raise ValueError("Recovery data does not match validated sampler size")
        recovery_slots = {i for i, path in enumerate(paths[:sampler_size]) if Path(path).parent.name == "lift_pot"}
        if not recovery_slots:
            raise ValueError("No original lift_pot slots for recovery")
    elif args.recovery_mix_probability is not None:
        raise ValueError("--recovery-mix-probability requires a validated recovery dataset")
    model = instantiate(config.model, device=str(device), model_dtype=torch.bfloat16)
    if args.resume:
        checkpoint = args.resume / "checkpoints" / "weights" / f"step_{completion['step']:06d}.pt"
    else:
        checkpoint = model_root / "released/HOST/model.pt"
    Wan22Trainer._apply_stage_train_mode(model, 1)
    if previous is not None and previous.get("stage1_trainable_checkpoint", False):
        payload = load_trainable_checkpoint(model, checkpoint, expected_names=trainable_names(model))
        if payload["step"] != completion["step"]:
            raise ValueError("Trainable checkpoint step does not match complete.json")
    else:
        load_released_weights(model, checkpoint)
    initialize_qpos_encoder(model, args.qpos_encoder_init, resuming=args.resume is not None)
    base_metadata = None
    if args.trainable_checkpoint:
        if not args.resume or args.lora_rank or args.video_lora_rank:
            raise ValueError("--trainable-checkpoint requires resume without LoRA")
        base = model_root / "released/HOST/model.pt"
        if previous.get("stage1_trainable_checkpoint", False):
            if payload["base"] != str(base.resolve()):
                raise ValueError("Resume checkpoint uses a different published base")
            digest = payload["base_sha256"]
        else:
            digest = file_sha256(base)
            verify_frozen_base(model, checkpoint, base)
        base_metadata = (base, digest)
        config.stage1_trainable_checkpoint = True
        OmegaConf.save(config, args.output_dir / "config.yaml")
    loras = {}
    for name, attribute in LORA_EXPERTS.items():
        if config[name] is None:
            continue
        expected = OmegaConf.to_container(config[name], resolve=True)
        expert = getattr(model, attribute)
        if args.resume:
            lora = BlockLoRA.load(expert, args.resume / f"{name}.pt", device=device)
            if lora.config != expected:
                raise ValueError(f"Resume configuration mismatch: {name}")
        else:
            lora = BlockLoRA(expert, expected["rank"], expected["alpha"], expected["targets"]).to(device)
        loras[name] = lora.attach()
        logger.info("%s: rank %d, alpha %g, %d layers, %d parameters", name, expected["rank"],
                    expected["alpha"], len(lora.adapters), sum(p.numel() for p in lora.parameters()))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for lora in loras.values():
        parameters += list(lora.parameters())
    trainable = sum(parameter.numel() for parameter in parameters)
    logger.info("Stage 1 trainable parameters: %d; transformer blocks and visual encoder frozen", trainable)
    optimizer = build_optimizer(model, args.learning_rate, args.proprio_lr_scale, loras.values())
    collator = CustomCollator(512)
    order, cursor, start_step = list(range(sampler_size)), 0, 0
    random.shuffle(order)
    if args.resume:
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=False)
        if previous.get("stage1_trainable_checkpoint", False) and state["step"] != completion["step"]:
            raise ValueError("Training state step does not match complete.json")
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        torch.set_rng_state(state["torch_rng"])
        torch.xpu.set_rng_state(state["xpu_rng"], device)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        reset_data_sampler = bool(data_transition_fields or args.reset_data_sampler)
        if reset_data_sampler:
            order, cursor = list(range(sampler_size)), 0
            random.shuffle(order)
        else:
            order, cursor = state["sampler"]["order"], state["sampler"]["cursor"]
        del state
    else:
        reset_data_sampler = False
    if start_step >= args.max_steps:
        raise ValueError("max_steps must exceed the resumed step")
    gc.collect()
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats(device)
    # Track one action-output tensor to prove the optimizer actually updated bf16 weights.
    tracked = model.action_expert.head.weight
    before = tracked.detach().cpu().clone()
    proprio_before = model.proprio_encoder.weight.detach().cpu().clone()
    lora_before = {
        name: [parameter.detach().cpu().clone() for parameter in lora.parameters()]
        for name, lora in loras.items()
    }
    metrics_path = args.output_dir / "metrics.jsonl"
    start = time.monotonic()
    max_observed_action_loss = 0.0
    observed_losses = []
    skipped = []
    lift_pot_slot_count = 0
    recovery_sample_count = 0
    for step in range(start_step + 1, args.max_steps + 1):
        step_start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        max_action_loss = 0.0
        proprio_grad_max = 0.0
        sigma_loss_sums = [0.0] * 4
        sigma_counts = [0] * 4
        for microbatch in range(args.gradient_accumulation_steps):
            slot_rng = (random.Random(f"{args.seed}:{step}:{microbatch}")
                        if args.balance_recovery_tasks else None)
            if cursor == len(order):
                (slot_rng or random).shuffle(order)
                cursor = 0
            index = order[cursor]
            if slot_rng is not None and index in recovery_slots:
                # Replace only original lift_pot slots; the other tasks keep identical schedules.
                lift_pot_slot_count += 1
                index = balanced_recovery_index(index, recovery_slots, sampler_size, len(dataset), slot_rng,
                                                args.recovery_mix_probability)
                recovery_sample_count += index >= sampler_size
            sample = collator([dataset._get_single_item(index)])
            cursor += 1
            rng_before = (torch.get_rng_state(), torch.xpu.get_rng_state(device))
            offload = torch.autograd.graph.save_on_cpu(
                pin_memory=False, device_type="xpu"
            ) if args.activation_offload else nullcontext()
            with offload:
                with torch.autocast(device_type="xpu", dtype=torch.bfloat16):
                    loss, losses = model.training_loss(sample)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                action_loss = float(losses["loss_action"])
                if not np.isfinite(action_loss) or action_loss > args.max_action_loss:
                    if len(skipped) < MAX_SPIKE_DUMPS:
                        dump_spike_case(args.output_dir / f"spike_case_step{step}_{len(skipped)}.pt",
                                        model, loras, config, sample, rng_before, step, action_loss)
                    if len(skipped) >= args.max_skipped_microbatches:
                        raise FloatingPointError(
                            f"Action loss {action_loss} exceeds safety limit {args.max_action_loss} "
                            f"at step {step} after {len(skipped)} skipped microbatches; stopped before "
                            "optimizer update. Investigate before long training."
                        )
                    # Rare isolated spikes: drop this microbatch's gradient and keep training.
                    skipped.append({"step": step, "action_loss": action_loss})
                    logger.warning("Skipped microbatch at step %d: action loss %.4g (%d/%d skips)",
                                   step, action_loss, len(skipped), args.max_skipped_microbatches)
                    del sample, loss
                    continue
                max_action_loss = max(max_action_loss, action_loss)
                action_sigma = float(losses["sigma_action"])
                if not 0.0 <= action_sigma <= 1.0:
                    raise ValueError(f"Action sigma must be in [0, 1], got {action_sigma}")
                sigma_bucket = min(int(action_sigma * 4), 3)
                sigma_loss_sums[sigma_bucket] += action_loss
                sigma_counts[sigma_bucket] += 1
                (loss / args.gradient_accumulation_steps).backward()
                proprio_grad = model.proprio_encoder.weight.grad
                if proprio_grad is None or not torch.isfinite(proprio_grad).all():
                    raise FloatingPointError(f"Missing/non-finite qpos encoder gradient at step {step}")
                proprio_grad_max = max(proprio_grad_max, proprio_grad.detach().abs().amax().item())
            step_loss += loss.detach().float().item() / args.gradient_accumulation_steps
            del sample, loss
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.xpu.synchronize(device)
        metrics = {
            "step": step, "loss": step_loss, "grad_norm": float(norm),
            "seconds": time.monotonic() - step_start,
            "peak_allocated_gib": torch.xpu.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.xpu.max_memory_reserved(device) / 2**30,
            "last_microbatch_losses": {key: value for key, value in losses.items() if key.startswith("loss_")},
            "action_loss_by_sigma": {
                f"[{index * 0.25:.2f},{(index + 1) * 0.25:.2f}{']' if index == 3 else ')'}": {
                    "count": sigma_counts[index],
                    "mean_loss": (
                        sigma_loss_sums[index] / sigma_counts[index] if sigma_counts[index] else None
                    ),
                }
                for index in range(4)
            },
            "max_microbatch_action_loss": max_action_loss, "proprio_grad_absmax": proprio_grad_max,
            "skipped_microbatches": sum(item["step"] == step for item in skipped),
        }
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        observed_losses.append(step_loss)
        max_observed_action_loss = max(max_observed_action_loss, max_action_loss)
        logger.info("Stage 1: %s", metrics)
        should_save = (
            (step - start_step) % args.save_every_updates == 0
            if args.save_every_updates is not None
            else step % args.save_every == 0
        )
        if not args.probe and (should_save or step == args.max_steps):
            save_training_checkpoint(
                model, optimizer, config, step, {"order": order, "cursor": cursor},
                args.output_dir / f"step_{step}", loras, base_metadata,
            )
    updated = not torch.equal(before, tracked.detach().cpu())
    if not updated:
        raise RuntimeError("Action output weights did not change; training update verification failed")
    proprio_updated = not torch.equal(proprio_before, model.proprio_encoder.weight.detach().cpu())
    if not proprio_updated:
        raise RuntimeError("Qpos encoder weights did not change; real-qpos learning verification failed")
    lora_updated = {}
    for name, lora in loras.items():
        lora_updated[name] = any(
            not torch.equal(old, new.detach().cpu()) for old, new in zip(lora_before[name], lora.parameters())
        )
        if not lora_updated[name]:
            raise RuntimeError(f"{name} weights did not change; adapter training verification failed")
    report = {
        "status": "passed", "scope": "stage1_optimizer_probe" if args.probe else "stage1_training",
        "steps": args.max_steps - start_step, "trainable_parameters": trainable,
        "action_head_updated": updated, "seconds": time.monotonic() - start,
        "convergence": "not_evaluated",
        "resume_data_transition": OmegaConf.to_container(
            config.get("resume_data_transition"), resolve=True,
        ) if config.get("resume_data_transition") is not None else None,
        "resume_sampler_reset_for_data_change": bool(data_transition_fields),
        "resume_sampler_reset": reset_data_sampler,
        "balanced_recovery_tasks": args.balance_recovery_tasks,
        "recovery_episodes": len(dataset) - sampler_size,
        "recovery_mix_probability": args.recovery_mix_probability,
        "lift_pot_slots_seen": lift_pot_slot_count, "recovery_samples_seen": recovery_sample_count,
        "qpos_encoder_init": args.qpos_encoder_init, "qpos_encoder_updated": proprio_updated,
        "action_mode": args.action_mode, "proprio_lr_scale": args.proprio_lr_scale,
        "video_progress_keys": config.model.video_progress_keys,
        "feedback_policy_transition": feedback_transition,
        "action_noise_sampling_shift": float(config.model.action_scheduler.sampling_shift),
        "action_train_weight_shift": float(config.model.action_scheduler.train_shift),
        "action_sampling_shift_transition": sampling_shift_transition,
        "loras": {name: lora.config for name, lora in loras.items()},
        "lora_updated": lora_updated,
        "skipped_microbatches": skipped,
        "max_microbatch_action_loss": max_observed_action_loss,
        "step_loss_range": [min(observed_losses), max(observed_losses)],
        "last_step": metrics,
    }
    write_json(args.output_dir / "training_report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/llm/datasets/HOST/robotwin_prepared"))
    parser.add_argument("--model-root", type=Path, default=Path("/llm/models/HOST"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--save-every-updates", type=int,
                        help="Save every N updates after the resume point instead of using global step numbers")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Local trusted Stage 1 step directory, including training_state.pt")
    parser.add_argument("--allow-data-change", action="store_true",
                        help="Allow train/val data and mapping path or qpos-delta normalization "
                             "mode changes when resuming; "
                             "the transition fingerprints are saved in the new checkpoint")
    parser.add_argument("--reset-data-sampler", action="store_true",
                        help="Reset the training sampler after resuming, without changing optimizer or RNG state")
    parser.add_argument("--balance-recovery-tasks", action="store_true",
                        help="Use a paired task schedule and sample recovery only in lift_pot slots")
    parser.add_argument("--recovery-mix-probability", type=float,
                        help="Probability of recovery within lift_pot slots; default uses episode counts")
    parser.add_argument("--trainable-checkpoint", action="store_true",
                        help="Save Stage 1 trainable parameters relative to the verified released checkpoint")
    parser.add_argument("--fixed-samples", type=Path,
                        help="JSON case list to train only specified frames with fixed demonstrations")
    parser.add_argument("--video-progress-keys", choices=["legacy", "mask"],
                        help="Video dynamic cross-attention progress K/V policy; new runs default to legacy, "
                             "resume inherits checkpoint policy unless explicitly overridden")
    parser.add_argument("--probe", action="store_true", help="Up to 10 microbatches, without large checkpoint writes")
    parser.add_argument("--activation-offload", action=argparse.BooleanOptionalAction, default=True,
                        help="Offload tensors saved for backward to CPU to fit a B60")
    parser.add_argument("--qpos-encoder-init", choices=["released", "neutral", "random"], default="released",
                        help="Explicit new-run initialization; resume always preserves learned weights")
    parser.add_argument("--action-mode", choices=["absolute", "qpos_delta"], default="absolute",
                        help="qpos_delta trains arm actions as offsets from the current qpos")
    parser.add_argument("--qpos-delta-clip", type=float, default=1.0,
                        help="Clip for normalised qpos offsets; use ~5 with RMS-scaled norms "
                             "(prepare_robotwin_xpu_data.py --delta-norm rms)")
    parser.add_argument("--proprio-lr-scale", type=float, default=1.0,
                        help="Learning-rate multiplier for the qpos (proprio) encoder")
    parser.add_argument("--action-noise-sampling-shift", type=float,
                        help="Override only the action noise timestep sampling distribution; "
                             "the configured train_shift continues to determine loss weights")
    parser.add_argument("--lora-rank", type=int, default=0,
                        help="Action-expert LoRA rank on the frozen transformer blocks (0 disables)")
    parser.add_argument("--lora-alpha", type=float,
                        help="LoRA alpha (scale = alpha / rank); defaults to 2 * rank")
    parser.add_argument("--fixed-chunk-span", action="store_true",
                        help="Train every chunk over exactly action_frames frames (no 0.5x-2x speed augmentation)")
    parser.add_argument("--sample-episode-tail", action=argparse.BooleanOptionalAction, default=None,
                        help="Sample starts through the episode end and hold the final pose; "
                             "default off for new runs, inherited on resume unless explicitly changed")
    parser.add_argument("--video-lora-rank", type=int, default=0,
                        help="Video-expert LoRA rank on the frozen video blocks (0 disables)")
    parser.add_argument("--video-lora-alpha", type=float,
                        help="Video LoRA alpha; defaults to 2 * rank")
    parser.add_argument("--max-skipped-microbatches", type=int, default=0,
                        help="Skip up to N microbatches whose action loss exceeds --max-action-loss "
                             "(0 aborts on the first one); the first spikes are saved for replay")
    parser.add_argument("--max-action-loss", type=float, default=1e4,
                        help="Abort before update if a microbatch's weighted action loss exceeds this safety limit")
    args = parser.parse_args()
    if args.recovery_mix_probability is not None and (
        not args.balance_recovery_tasks or not np.isfinite(args.recovery_mix_probability)
        or not 0 <= args.recovery_mix_probability <= 1
    ):
        parser.error("--recovery-mix-probability requires --balance-recovery-tasks and a value in [0, 1]")
    if args.lora_rank < 0 or args.video_lora_rank < 0:
        parser.error("LoRA ranks must be >= 0")
    if not np.isfinite(args.qpos_delta_clip) or args.qpos_delta_clip < 1.0:
        parser.error("--qpos-delta-clip must be finite and >= 1")
    if args.qpos_delta_clip != 1.0 and args.action_mode != "qpos_delta":
        parser.error("--qpos-delta-clip only applies to --action-mode qpos_delta")
    if args.max_skipped_microbatches < 0:
        parser.error("--max-skipped-microbatches must be >= 0")
    if args.lora_alpha is None:
        args.lora_alpha = 2.0 * args.lora_rank
    if args.video_lora_alpha is None:
        args.video_lora_alpha = 2.0 * args.video_lora_rank
    train(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
