"""
SelfGroundedPredictor model wrapper for real open-loop evaluation.

Loads model from checkpoint_dir/config.yaml + checkpoint .pt file.
All config params (cam_mapping, normalization, image pixels, etc.) are read
from the saved training config — only a few essential params are external.

Design mirrors UniVLA2 EmuVLARealModel but adapted for SelfGroundedPredictor's
diffusion-based infer_joint interface (pixel tensors, not VQ tokens).
"""
from __future__ import annotations

import glob
import json
import logging
import os
import os.path as osp
from pathlib import Path
import sys
import textwrap
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

# Ensure project src is importable
_project_src = osp.join(osp.dirname(__file__), "..", "..", "src")
if _project_src not in sys.path:
    sys.path.insert(0, _project_src)

from omegaconf import OmegaConf
from hydra.utils import instantiate

from action_utils import (
    add_qpos_reference,
    build_action_col_map,
    decode_6d_to_euler,
    denormalize_action,
    load_action_norm_bounds,
    load_action_norm_bounds_by_horizon,
    load_joint_keys,
    load_joint_norm_min_delta,
    qpos_delta_columns,
    relative_to_absolute,
)
from self_grounded_prediction.datasets.custom.mydatasets import CustomDataset
from self_grounded_prediction.datasets.custom.task_video_alignment import (
    aligned_keyframes,
    advance_demo_frame,
    map_window_progress,
    progress_pair_at_frame,
)
from self_grounded_prediction.trainer import Wan22Trainer
from self_grounded_prediction.utils.stage1_checkpoint import load_trainable_checkpoint, trainable_names
from self_grounded_prediction.models.wan22.helpers.loader import load_wan22_text_encoder
from self_grounded_prediction.models.wan22.lora import LORA_EXPERTS, BlockLoRA
from self_grounded_prediction.utils.pytorch_utils import resolve_torch_device
from self_grounded_prediction.utils.video_io import save_mp4
from scipy.spatial.transform import Rotation as _SciRotation
from action_viz import save_action_plot

logger = logging.getLogger(__name__)


def _vstack_pil(imgs):
    """Vertically stack a list of PIL images into one."""
    total_h = sum(im.size[1] for im in imgs)
    w = imgs[0].size[0]
    out = Image.new("RGB", (w, total_h))
    y = 0
    for im in imgs:
        out.paste(im, (0, y))
        y += im.size[1]
    return out


def _update_latest_symlink(target_path: str, latest_name: str):
    """Atomically update a 'latest_*' symlink in the same directory."""
    d = os.path.dirname(target_path)
    latest = os.path.join(d, latest_name)
    tmp = latest + ".tmp"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(os.path.basename(target_path), tmp)
    os.replace(tmp, latest)


class SelfGroundedPredictorEval:
    """Stateful model wrapper for real open-loop evaluation.

    Loads model + normalization from a training checkpoint directory.
    Provides infer_real() as the single entry point for raw sensor data → action.

    Usage:
        wrapper = SelfGroundedPredictorEval(checkpoint_dir, dataset_name='10042', views=[...])
        wrapper.set_task_video(episode_dir)   # once per task video episode
        for step in range(num_steps):
            result = wrapper.infer_real(obs, joints, instruction)
            # result["action_raw"]: denormalized action
    """

    def __init__(
        self,
        checkpoint_dir: str,
        dataset_name: str,
        views: list[str],
        *,
        checkpoint_step: Optional[int] = None,
        diffusion_steps: int = 20,
        use_task_video: bool = True,
        use_task_description: bool = True,
        device: str = "auto",
        text_device: Optional[str] = None,
        remove_static_frames: bool = False,
        static_rot_threshold: float = 0.01,
        static_trans_threshold: float = 0.01,
        static_gripper_threshold: float = 0.01,
        task_video_static_threshold_ratio: float = 0.5,
        task_window_mode: str = "centered_uniform",
        task_window_anchor: int = 3,
        task_window_initial_progress: float = 0.0,
        task_window_min_advance: int = 1,
    ):
        """
        Args:
            checkpoint_dir: Training output dir containing config.yaml + checkpoints/weights/
            dataset_name: Dataset id (e.g. '10042') for norm lookup. Passed from eval script.
            views: Camera view names. Passed from eval script.
            checkpoint_step: Specific step to load (None = latest).
            diffusion_steps: Number of diffusion denoising steps for inference.
            use_task_video: If True, task_video must be provided; if False, run without.
            use_task_description: If True (and use_task_video=True), load text embedding;
                                 if False, zero out context (tv_only mode).
            device: Torch device (for example, "xpu:0", "cuda:0", "cpu", or "auto").
            text_device: Optional separate device for the UMT5 text encoder
                         (for example, "xpu:1" or "cpu"); defaults to `device`.
            task_window_mode: centered_uniform (legacy), training_dtw (oracle), or
                training_dtw_predicted (predicted progress) or
                training_dtw_predicted_frames (monotonic demo-frame state).
            task_window_anchor: Fixed training_dtw keyframe anchor; default 3.
            task_window_initial_progress: Initial normalized demo progress for predicted mode.
            task_window_min_advance: Minimum demo-frame advance per chunk in frame-state mode.
        """
        self.device = str(resolve_torch_device(device))
        self.diffusion_steps = diffusion_steps
        self.views = views
        self.use_task_video = use_task_video
        self.use_task_description = use_task_description
        self.dataset_name = dataset_name
        self.remove_static_frames = remove_static_frames
        self.static_rot_threshold = static_rot_threshold
        self.static_trans_threshold = static_trans_threshold
        self.static_gripper_threshold = static_gripper_threshold
        self.task_video_static_threshold_ratio = task_video_static_threshold_ratio
        if task_window_mode not in (
                "centered_uniform", "training_dtw", "training_dtw_predicted",
                "training_dtw_predicted_frames"):
            raise ValueError(f"Unknown task_window_mode: {task_window_mode}")
        if (task_window_mode in ("training_dtw", "training_dtw_predicted", "training_dtw_predicted_frames")
                and (remove_static_frames or not use_task_video)):
            raise ValueError("training_dtw modes require task video and unfiltered DTW metadata")
        if (not np.isfinite(task_window_initial_progress)
                or not 0.0 <= task_window_initial_progress <= 1.0):
            raise ValueError("task_window_initial_progress must be finite and in [0, 1]")
        self.task_window_mode = task_window_mode
        self.task_window_anchor = task_window_anchor
        self.task_window_initial_progress = float(task_window_initial_progress)
        if not isinstance(task_window_min_advance, int) or task_window_min_advance < 0:
            raise ValueError("task_window_min_advance must be a nonnegative integer")
        self.task_window_min_advance = task_window_min_advance

        # ---- Load training config ----
        config_path = osp.join(checkpoint_dir, "config.yaml")
        if not osp.exists(config_path):
            raise FileNotFoundError(f"config.yaml not found in {checkpoint_dir}")
        self.config = OmegaConf.load(config_path)
        cfg = self.config

        # ---- Extract data params from config ----
        dcfg = cfg.data.train
        self.joint_action_mapping_dir = dcfg.joint_action_mapping_dir
        self.cam_mapping_dir          = dcfg.cam_mapping_dir
        self.use_6d_rotation          = bool(dcfg.use_6d_rotation)
        self.use_relative_action      = bool(dcfg.use_relative_action)
        self.qpos_delta_keys          = list(dcfg.get("qpos_delta_keys", None) or [])
        self.qpos_delta_clip          = float(dcfg.get("qpos_delta_clip", None) or 1.0)
        self.qpos_delta_norm_mode     = dcfg.get("qpos_delta_norm_mode", "shared")
        if self.qpos_delta_keys and self.use_relative_action:
            raise ValueError("qpos_delta_keys and use_relative_action are mutually exclusive")
        if self.qpos_delta_norm_mode not in ("shared", "per_horizon_rms"):
            raise ValueError(f"Unknown qpos_delta_norm_mode: {self.qpos_delta_norm_mode}")
        if self.qpos_delta_norm_mode == "per_horizon_rms" and not self.qpos_delta_keys:
            raise ValueError("per_horizon_rms requires qpos_delta_keys")
        # Per-dataset image size: (W, H)
        cfg_img_size = getattr(dcfg, 'dataset_image_size', None)
        if cfg_img_size is None:
            raise ValueError(
                "config.yaml missing 'dataset_image_size'. "
                "This checkpoint was trained with an old config. "
                "Add dataset_image_size to data.train in config.yaml."
            )
        self.dataset_image_size = {}
        for k, v in cfg_img_size.items():
            self.dataset_image_size[str(k)] = (int(v[1]), int(v[0]))  # store as (W, H)
        if dataset_name not in self.dataset_image_size:
            raise ValueError(
                f"dataset '{dataset_name}' not in dataset_image_size config. "
                f"Available: {list(self.dataset_image_size.keys())}"
            )
        self.image_target_size = self.dataset_image_size[dataset_name]  # (W, H)
        self.action_dim               = int(dcfg.processor.action_output_dim)
        self.proprio_dim              = int(dcfg.processor.proprio_output_dim)
        self.action_frames            = int(dcfg.action_frames)   # default, overridden per-dataset
        self.max_action_len           = int(dcfg.max_action_len)
        self.context_len              = int(dcfg.context_len)
        self.frames                   = int(dcfg.frames)
        self.action_video_freq_ratio  = int(dcfg.action_video_freq_ratio)

        # Per-dataset FPS: override action_frames for the eval dataset
        if not hasattr(dcfg, 'dataset_fps') or dcfg.dataset_fps is None:
            raise ValueError(
                "config.yaml missing 'dataset_fps'. "
                "This checkpoint was trained with an old config. "
                "Add dataset_fps to data.train in config.yaml."
            )
        self.dataset_fps = {str(k): int(v) for k, v in dcfg.dataset_fps.items()}

        # Task max frames per num_views
        if not hasattr(dcfg, 'task_max_frames') or dcfg.task_max_frames is None:
            raise ValueError(
                "config.yaml missing 'task_max_frames'. "
                "Add task_max_frames to data.train in config.yaml."
            )
        self.task_max_frames = {int(k): list(v) for k, v in dcfg.task_max_frames.items()}

        if dataset_name not in self.dataset_fps:
            raise ValueError(
                f"dataset_name '{dataset_name}' not found in config dataset_fps. "
                f"Available: {list(self.dataset_fps.keys())}"
            )
        self.action_frames = self.dataset_fps[dataset_name]
        # Compute frames_per_seg for VAE-compatible downsampling (mirrors training)
        _raw = max(1, round(self.action_frames / self.action_video_freq_ratio))
        self.n_per_seg = max(4, ((_raw + 3) // 4) * 4) + 1  # ∈ {5, 9, 13, ...}
        self.frames_per_seg = self.n_per_seg - 1  # e.g. 4
        logger.info(
            "[SelfGroundedPredictorEval] action_frames=%d from dataset_fps[%s], n_per_seg=%d",
            self.action_frames, dataset_name, self.n_per_seg,
        )

        # Pre-load action_keys for static frame detection
        if self.remove_static_frames:
            _mp = osp.join(self.joint_action_mapping_dir,
                           f"{dataset_name}_joint_action_mapping.json")
            with open(_mp) as _f:
                self._static_action_keys = next(iter(json.load(_f).values()))["action_keys"]

        logger.info(
            "[SelfGroundedPredictorEval] Config: action_dim=%d, proprio_dim=%d, use_6d_rotation=%s, "
            "action_frames=%d, max_action_len=%d, frames=%d",
            self.action_dim, self.proprio_dim, self.use_6d_rotation,
            self.action_frames, self.max_action_len, self.frames,
        )

        # ---- Build model ----
        # Override load_text_encoder=true for eval (training uses false to save memory)
        model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
        separate_text_device = (
            text_device is not None
            and str(resolve_torch_device(text_device)) != self.device
        )
        model_cfg["load_text_encoder"] = not separate_text_device
        logger.info("[SelfGroundedPredictorEval] Building model (load_text_encoder=True for eval)...")
        self.model = instantiate(
            model_cfg,
            model_dtype=torch.bfloat16,
            device=self.device,
        )
        if separate_text_device:
            text_device = str(resolve_torch_device(text_device))
            logger.info("[SelfGroundedPredictorEval] Loading text encoder on %s", text_device)
            self.model.text_encoder, self.model.tokenizer = load_wan22_text_encoder(
                device=text_device,
                model_id=model_cfg["model_id"],
                tokenizer_model_id=model_cfg["tokenizer_model_id"],
                tokenizer_max_len=model_cfg.get("tokenizer_max_len", 512),
                redirect_common_files=model_cfg.get("redirect_common_files", True),
            )
            self.model.text_encoder.eval()

        # ---- Load checkpoint weights ----
        ckpt_path = self._find_checkpoint(checkpoint_dir, checkpoint_step)
        logger.info("[SelfGroundedPredictorEval] Loading checkpoint: %s", ckpt_path)
        if cfg.get("stage1_trainable_checkpoint", False):
            Wan22Trainer._apply_stage_train_mode(self.model, 1)
            load_trainable_checkpoint(self.model, Path(ckpt_path), expected_names=trainable_names(self.model))
        else:
            self.model.load_checkpoint(ckpt_path)
        self.model.eval()
        self.loras = {
            name: lora for name in LORA_EXPERTS
            if (lora := self._attach_lora(checkpoint_dir, name, cfg.get(name))) is not None
        }

        # ---- Normalization params ----
        self.norm_low, self.norm_high = load_action_norm_bounds(
            dataset_name,
            self.joint_action_mapping_dir,
            use_6d_rotation=self.use_6d_rotation,
            use_relative_action=self.use_relative_action,
            qpos_delta_keys=self.qpos_delta_keys,
        )
        self.norm_low_by_horizon = self.norm_high_by_horizon = None
        if self.qpos_delta_norm_mode == "per_horizon_rms":
            self.norm_low_by_horizon, self.norm_high_by_horizon = load_action_norm_bounds_by_horizon(
                dataset_name,
                self.joint_action_mapping_dir,
                horizon=self.max_action_len,
                qpos_delta_keys=self.qpos_delta_keys,
            )
        self._qpos_delta_columns = (
            qpos_delta_columns(dataset_name, self.joint_action_mapping_dir, self.qpos_delta_keys)
            if self.qpos_delta_keys else []
        )
        self.j_nm, self.j_nd = load_joint_norm_min_delta(
            dataset_name,
            self.joint_action_mapping_dir,
            use_6d_rotation=self.use_6d_rotation,
        )
        self._joint_keys = load_joint_keys(
            dataset_name, self.joint_action_mapping_dir
        )
        logger.info(
            "[SelfGroundedPredictorEval] Norm loaded: action_dim=%d, joint_dim=%s, joint_keys=%s",
            len(self.norm_low),
            len(self.j_nm) if self.j_nm is not None else "None",
            self._joint_keys,
        )

        # ---- 6D rotation col_map (for denormalization) ----
        self._action_col_map = None
        if self.use_6d_rotation:
            self._action_col_map = build_action_col_map(
                dataset_name, self.joint_action_mapping_dir
            )

        # ---- Task video state ----
        self.task_video_loaded = False
        self._task_frames = None          # list[list[PIL.Image]] per view
        self.task_total_frames = None
        self.predicted_task_frame_idx = None
        self.current_sampled_indices = None
        self._training_window_progress = None
        self._estimated_task_progress = None
        self._estimated_task_frame = None

        # ---- Cached context (encode_prompt result) ----
        self._cached_context = None       # (context, context_mask) tuple
        self._cached_prompt = None        # the prompt string that was encoded

        # ---- Async visualization ----
        self._viz_executor = ThreadPoolExecutor(max_workers=2)
        self._viz_futures: list[Future] = []

        logger.info("[SelfGroundedPredictorEval] Initialized successfully.")

    # ------------------------------------------------------------------
    # Checkpoint discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _find_checkpoint(checkpoint_dir: str, step: Optional[int] = None) -> str:
        """Find checkpoint .pt file in checkpoint_dir/checkpoints/weights/."""
        weights_dir = osp.join(checkpoint_dir, "checkpoints", "weights")
        if not osp.isdir(weights_dir):
            raise FileNotFoundError(
                f"Weights directory not found: {weights_dir}. "
                f"Expected structure: {{checkpoint_dir}}/checkpoints/weights/*.pt"
            )
        if step is not None:
            path = osp.join(weights_dir, f"step_{step:06d}.pt")
            if not osp.exists(path):
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            return path

        # Find latest by step number
        pts = sorted(glob.glob(osp.join(weights_dir, "step_*.pt")))
        if not pts:
            raise FileNotFoundError(f"No step_*.pt checkpoints in {weights_dir}")
        return pts[-1]

    # ------------------------------------------------------------------
    # Reset (for new episode)
    # ------------------------------------------------------------------

    def reset(self):
        """Reset task video state for a new episode."""
        self._drain_viz_futures()
        self.task_video_loaded = False
        self._task_frames = None
        self._task_raw_indices = None  # filtered idx → raw frame idx mapping
        self._task_aligned_progress = None  # per-frame DTW progress of the task video (oracle mode)
        self.task_total_frames = None
        self.predicted_task_frame_idx = None
        self.current_sampled_indices = None
        self.current_video_indices = None
        self._training_window_progress = None
        self._estimated_task_progress = None
        self._estimated_task_frame = None
        self._cached_context = None
        self._cached_prompt = None

    def _drain_viz_futures(self):
        """Non-blocking cleanup: log exceptions from completed viz futures."""
        remaining = []
        for fut in self._viz_futures:
            if fut.done():
                exc = fut.exception()
                if exc is not None:
                    logger.warning("[viz-async] Visualization task failed: %s", exc)
            else:
                remaining.append(fut)
        self._viz_futures = remaining

    def flush_viz(self):
        """Block until all pending visualization futures complete."""
        for fut in self._viz_futures:
            try:
                fut.result()
            except Exception as e:
                logger.warning("[viz-async] Visualization task failed: %s", e)
        self._viz_futures.clear()

    def __del__(self):
        try:
            self._viz_executor.shutdown(wait=False)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Task video: load + window + tensor
    # ------------------------------------------------------------------

    def set_task_video(self, episode_dir: str):
        """Load all frames of a task video episode. Call once per episode.

        Mirrors EmuVLARealModel.load_task_video_paths (lines 492-588)
        but stores PIL frames instead of VQ tokens.
        """
        self.reset()

        views_frames = []
        ref_count = None
        for view in self.views:
            # Discover frame files (mp4 or image dir)
            mp4_path = osp.join(episode_dir, f"{view}.mp4")
            img_dir = osp.join(episode_dir, view)

            pil_frames = []
            if osp.exists(mp4_path):
                import decord
                decord.bridge.set_bridge("native")
                vr = decord.VideoReader(mp4_path, num_threads=1)
                for i in range(len(vr)):
                    frame = vr[i].asnumpy()  # [H, W, C] uint8
                    pil_frames.append(Image.fromarray(frame))
                del vr
            elif osp.exists(img_dir) and osp.isdir(img_dir):
                import glob as _glob
                files = sorted(
                    _glob.glob(osp.join(img_dir, "*.jpg")) +
                    _glob.glob(osp.join(img_dir, "*.png")),
                    key=lambda f: osp.basename(f),
                )
                for f in files:
                    pil_frames.append(Image.open(f).convert("RGB"))
            else:
                raise FileNotFoundError(
                    f"No video data for view '{view}' in {episode_dir}. "
                    f"Expected {mp4_path} or {img_dir}/"
                )

            if ref_count is None:
                ref_count = len(pil_frames)
            elif len(pil_frames) != ref_count:
                raise ValueError(
                    f"Frame count mismatch: view '{view}' has {len(pil_frames)} "
                    f"frames but expected {ref_count}"
                )

            # Resize to per-dataset target size
            w_t, h_t = self.image_target_size
            pil_frames = [f.resize((w_t, h_t), Image.BILINEAR) for f in pil_frames]
            views_frames.append(pil_frames)

        self._task_frames = views_frames
        self.task_total_frames = ref_count
        if self.task_window_mode in ("training_dtw", "training_dtw_predicted", "training_dtw_predicted_frames"):
            self._task_aligned_progress = self._load_episode_aligned_progress(episode_dir, ref_count)
            self._estimated_task_progress = self.task_window_initial_progress
            if self.task_window_mode == "training_dtw_predicted_frames":
                self._estimated_task_frame = self._nearest_task_frame(self.task_window_initial_progress)
        self.task_video_loaded = True
        self.predicted_task_frame_idx = None
        logger.info(
            "[set_task_video] Loaded %d frames x %d views from %s",
            ref_count, len(self.views), episode_dir,
        )

        # Filter static frames from task video (matches agent-side filtering)
        if self.remove_static_frames:
            ep_name = osp.basename(episode_dir.rstrip('/'))
            json_path = osp.join(episode_dir, f"{ep_name}.json")
            if osp.exists(json_path):
                with open(json_path) as _f:
                    entries = json.load(_f)["data"]
                raw_actions, col_map, active_keys = CustomDataset._assemble_raw_actions(
                    entries, self._static_action_keys, self.use_6d_rotation,
                )
                if raw_actions is not None:
                    _r = self.task_video_static_threshold_ratio
                    active_indices = CustomDataset._get_active_indices(
                        raw_actions, active_keys, col_map,
                        self.static_rot_threshold * _r,
                        self.static_trans_threshold * _r,
                        threshold_gripper=self.static_gripper_threshold * _r,
                    )
                    if len(active_indices) < self.task_total_frames:
                        self._task_frames = [
                            [vf[i] for i in active_indices] for vf in self._task_frames
                        ]
                        self._task_raw_indices = list(active_indices)
                        logger.info(
                            "[set_task_video] remove_static: %d → %d frames",
                            self.task_total_frames, len(active_indices),
                        )
                        self.task_total_frames = len(active_indices)
            else:
                logger.warning(
                    "[set_task_video] remove_static_frames=True but no JSON at %s",
                    json_path,
                )

    def _attach_lora(self, checkpoint_dir: str, name: str, lora_cfg):
        """Attach an expert LoRA saved next to the weights (`<name>.pt`), as recorded in config."""
        path = osp.join(checkpoint_dir, f"{name}.pt")
        if lora_cfg is None:
            if osp.exists(path):
                raise ValueError(f"{path} exists but config.yaml has no {name} entry")
            return None
        if not osp.isfile(path):
            raise FileNotFoundError(f"config.yaml enables {name} but {path} is missing")
        lora = BlockLoRA.load(getattr(self.model, LORA_EXPERTS[name]), path, device=self.device)
        expected = OmegaConf.to_container(lora_cfg, resolve=True) if OmegaConf.is_config(lora_cfg) else lora_cfg
        if lora.config != expected:
            raise ValueError(f"{name}.pt config {lora.config} does not match config.yaml")
        lora.eval()
        logger.info("[SelfGroundedPredictorEval] Attached %s: %s", name, lora.config)
        return lora.attach()

    def set_task_video_frames(
        self,
        frames_by_view: dict[str, Sequence[np.ndarray | Image.Image]],
        aligned_progress: Optional[Sequence[float]] = None,
    ):
        """Set a task video from decoded RGB frames keyed by configured view.

        aligned_progress: optional per-frame DTW progress in [0, 1] (same reference as the
        observed episode), required for `infer_real(oracle_progress=...)` diagnostics.
        """
        if self.remove_static_frames:
            raise ValueError(
                "Static-frame filtering requires episode action JSON; "
                "it is not available when setting task video from frames."
            )

        expected_views = set(self.views)
        actual_views = set(frames_by_view)
        if actual_views != expected_views:
            raise ValueError(
                f"Task-video views must match configured views {self.views}; "
                f"got {sorted(actual_views)}"
            )

        view_frames = []
        frame_count = None
        w_t, h_t = self.image_target_size
        for view in self.views:
            frames = frames_by_view[view]
            if len(frames) == 0:
                raise ValueError(f"Task video view '{view}' contains no frames.")
            if frame_count is None:
                frame_count = len(frames)
            elif len(frames) != frame_count:
                raise ValueError(
                    f"Frame count mismatch: view '{view}' has {len(frames)} "
                    f"frames but expected {frame_count}"
                )

            resized_frames = []
            for index, frame in enumerate(frames):
                if isinstance(frame, Image.Image):
                    image = frame.convert("RGB")
                elif isinstance(frame, np.ndarray):
                    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                        raise ValueError(
                            f"Frame {index} for view '{view}' must be uint8 RGB [H, W, 3], "
                            f"got dtype={frame.dtype}, shape={frame.shape}"
                        )
                    image = Image.fromarray(frame)
                else:
                    raise TypeError(
                        f"Frame {index} for view '{view}' must be a NumPy array or PIL image, "
                        f"got {type(frame).__name__}"
                    )
                resized_frames.append(image.resize((w_t, h_t), Image.BILINEAR))
            view_frames.append(resized_frames)

        if aligned_progress is not None and len(aligned_progress) != frame_count:
            raise ValueError(
                f"aligned_progress has {len(aligned_progress)} values for {frame_count} frames"
            )
        if aligned_progress is not None:
            aligned_progress = np.asarray(aligned_progress, dtype=float)
            if (aligned_progress.ndim != 1 or not np.isfinite(aligned_progress).all()
                    or np.any((aligned_progress < 0) | (aligned_progress > 1))):
                raise ValueError("aligned_progress must be a finite sequence in [0, 1]")
        if (self.task_window_mode in ("training_dtw", "training_dtw_predicted", "training_dtw_predicted_frames")
                and aligned_progress is None):
            raise ValueError("training_dtw modes require aligned_progress metadata")
        self.reset()
        self._task_aligned_progress = (
            None if aligned_progress is None else np.asarray(aligned_progress, dtype=float)
        )
        self._task_frames = view_frames
        self.task_total_frames = frame_count
        if aligned_progress is not None:
            self._task_aligned_progress = aligned_progress
        if self.task_window_mode == "training_dtw_predicted":
            self._estimated_task_progress = self.task_window_initial_progress
        elif self.task_window_mode == "training_dtw_predicted_frames":
            self._estimated_task_frame = self._nearest_task_frame(self.task_window_initial_progress)
            self._estimated_task_progress = float(self._task_aligned_progress[self._estimated_task_frame])
        self.task_video_loaded = True
        self.predicted_task_frame_idx = None
        logger.info(
            "[set_task_video_frames] Loaded %d frames x %d views from arrays",
            frame_count, len(self.views),
        )

    @staticmethod
    def _load_episode_aligned_progress(episode_dir: str, frame_count: int) -> np.ndarray:
        for name in ("info_dtw.json", "info.json"):
            path = osp.join(episode_dir, name)
            if not osp.isfile(path):
                continue
            with open(path) as stream:
                metadata = json.load(stream)
            values = metadata.get("aligned_progress")
            if isinstance(values, dict):
                values = [values[key] for key in sorted(values, key=lambda key: int(key))]
            progress = np.asarray(values, dtype=float)
            if (progress.shape != (frame_count,) or not np.isfinite(progress).all()
                    or np.any((progress < 0) | (progress > 1))):
                raise ValueError(
                    f"Invalid aligned_progress in {path}: expected {frame_count} finite values in [0, 1]"
                )
            return progress
        raise FileNotFoundError(
            f"training_dtw modes require aligned_progress in {episode_dir}/info_dtw.json or info.json"
        )

    def _nearest_task_frame(self, progress: float) -> int:
        if self._task_aligned_progress is None:
            raise RuntimeError("oracle_progress requires set_task_video_frames(aligned_progress=...)")
        return int(np.argmin(np.abs(self._task_aligned_progress - float(progress))))

    def _oracle_progress_override(self, oracle_progress: Sequence[float]) -> torch.Tensor:
        """[start, end] window-relative progress in [-1, 1] for DTW-aligned chunk progress.

        Training labels mark where the agent chunk's start/end fall among the window's
        video frames; predictions are decoded the same way (index = (p + 1) / 2 * (T - 1)).
        """
        if getattr(self, "task_window_mode", "centered_uniform") == "training_dtw":
            # With no random sub-segment shift, training labels are the continuous
            # anchor span, even when source frames repeat at episode boundaries.
            if self._training_window_progress is None:
                raise RuntimeError("Build the training_dtw window before requesting its progress")
            return self._training_window_progress.clone()
        video_indices = np.asarray(self.current_video_indices)
        span = max(len(video_indices) - 1, 1)
        values = []
        for progress in oracle_progress:
            position = int(np.argmin(np.abs(video_indices - self._nearest_task_frame(progress))))
            values.append(2.0 * position / span - 1.0)
        return torch.tensor(values, dtype=torch.float32)

    def _get_training_dtw_window(self, max_frames: int, oracle_progress: Sequence[float],
                                 frame_pair: Optional[Sequence[int]] = None):
        if self._task_aligned_progress is None or self._task_frames is None:
            raise RuntimeError("training_dtw requires decoded demo frames and aligned_progress")
        progress = np.asarray(oracle_progress, dtype=float)
        if (progress.shape != (2,) or not np.isfinite(progress).all()
                or np.any((progress < 0) | (progress > 1))):
            raise ValueError("training_dtw requires two finite DTW progress values in [0, 1]")
        if self.frames != 2 or not 1 <= self.task_window_anchor <= max_frames - self.frames:
            raise ValueError("training_dtw requires two agent keyframes and a valid interior anchor")
        anchor = self.task_window_anchor
        if frame_pair is None:
            task_alignment, agent_alignment = self._task_aligned_progress, progress
        else:
            frames = np.asarray(frame_pair)
            if (frames.shape != (2,) or not np.issubdtype(frames.dtype, np.integer)
                    or np.any(frames < 0) or np.any(frames >= len(self._task_aligned_progress))
                    or frames[1] < frames[0]):
                raise ValueError("Frame pair must contain two ordered valid demo frame indices")
            task_alignment = np.arange(len(self._task_aligned_progress))
            agent_alignment = frames
        sampled = aligned_keyframes(task_alignment, agent_alignment, max_frames + 1, anchor,
                                    self.action_frames, self.action_frames)
        indices = CustomDataset._downsample_segments_to_vae_indices(
            sampled, self.action_frames, self.action_video_freq_ratio, self.task_total_frames)
        frames_per_segment = self.n_per_seg - 1
        length = 1 + (max_frames - 1) * frames_per_segment
        self.current_sampled_indices = sampled
        self.current_video_indices = indices[:length]
        start = min(anchor * frames_per_segment, max(length - 1 - frames_per_segment, 0))
        end = min(start + frames_per_segment, length - 1)
        self._training_window_progress = torch.tensor(
            [start / (length - 1), end / (length - 1)], dtype=torch.float32) * 2.0 - 1.0
        return self._frames_to_video_tensor([
            [np.asarray(frames[index], dtype=np.uint8) for index in self.current_video_indices]
            for frames in self._task_frames
        ])

    def _predicted_window_progress(self) -> list[float]:
        if self._task_aligned_progress is None:
            raise RuntimeError("Predicted training_dtw mode requires aligned task progress")
        if self._estimated_task_progress is None:
            raise RuntimeError("Reset or load the task video before predicting its progress")
        return progress_pair_at_frame(
            self._task_aligned_progress,
            self._estimated_task_progress,
            self.action_frames,
        )

    def _update_predicted_window_progress(self, normalized_progress: Sequence[float]) -> None:
        if self._task_aligned_progress is None or self.current_video_indices is None:
            raise RuntimeError("Build a task window with aligned progress before updating progress")
        _, end_progress = map_window_progress(
            self._task_aligned_progress, self.current_video_indices, normalized_progress,
        )
        self._estimated_task_progress = end_progress

    def _get_task_video_window(self, max_frames: int) -> Optional[torch.Tensor]:
        """Sample a window from loaded task video and build tensor.

        Window positioning mirrors EmuVLAModel.get_task_video_window (lines 645-703).
        After keyframe sampling, applies _downsample_segments_to_vae_indices to
        produce VAE-compatible video frame indices (matching training pipeline).

        Returns [C, T_task, H_total, W] tensor in [-1, 1], or None.
        """
        if not self.task_video_loaded or self._task_frames is None:
            return None

        total = self.task_total_frames
        step = self.action_frames

        # Determine start frame
        if self.predicted_task_frame_idx is not None:
            start_frame, step = self._frame_to_window_center_impl(
                self.predicted_task_frame_idx, total, max_frames
            )
            self.predicted_task_frame_idx = None
        else:
            start_frame = 0

        # Sample keyframe indices (mirrors get_task_video_window lines 692-693)
        sampled_indices = [
            min(start_frame + i * step, total - 1)
            for i in range(max_frames)
        ]
        self.current_sampled_indices = sampled_indices

        # Downsample keyframes → VAE-compatible video frame indices (mirrors training)
        video_indices = self._downsample_segments_to_vae_indices(
            sampled_indices, self.action_frames, self.action_video_freq_ratio, total
        )
        self.current_video_indices = video_indices

        # Build tensor from PIL frames at video indices
        views_np = []
        for v_frames in self._task_frames:
            frames_np = [np.array(v_frames[idx], dtype=np.uint8) for idx in video_indices]
            views_np.append(frames_np)

        return self._frames_to_video_tensor(views_np)

    def _frame_to_window_center_impl(
        self, absolute_frame: int, total_frames: int, max_frames: int
    ):
        """Instance version of frame_to_window_center."""
        center_pos = max_frames // 2
        step = self.action_frames
        start_frame = absolute_frame - center_pos * step
        start_frame = max(0, start_frame)
        end_frame = start_frame + (max_frames - 1) * step
        if end_frame >= total_frames:
            start_frame = max(0, total_frames - (max_frames - 1) * step - 1)
        return start_frame, step

    @staticmethod
    def _downsample_segments_to_vae_indices(keyframes, fps, ratio, total_available):
        """Downsample keyframes to VAE-compatible video indices.

        Mirrors mydatasets._downsample_segments_to_vae_indices.
        Result: T = 1 + S*(n_per_seg-1), where (T-1)%4==0.
        """
        if len(keyframes) < 2:
            return list(keyframes)
        S = len(keyframes) - 1
        raw = max(1, round(fps / ratio))
        n_per_seg = max(4, ((raw + 3) // 4) * 4) + 1
        indices = [keyframes[0]]
        for i in range(S):
            pts = np.linspace(keyframes[i], keyframes[i + 1], n_per_seg, dtype=int)
            indices.extend(pts[1:].tolist())
        return [min(idx, total_available - 1) for idx in indices]

    @staticmethod
    def _frames_to_video_tensor(views_frames: list) -> torch.Tensor:
        """Convert per-view frame lists to video tensor.

        Mirrors mydatasets._frames_to_video_tensor (lines 2190-2211).

        Args:
            views_frames: list[list[np.ndarray]] — [v_idx][frame_idx], each HWC uint8
        Returns:
            [C, T, H_total, W] tensor in [-1, 1]. Multi-view concat along H.
        """
        view_tensors = []
        for v_frames in views_frames:
            arr = np.stack(v_frames, axis=0)  # [T, H, W, C]
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).float()  # [T, C, H, W]
            view_tensors.append(t)

        if len(view_tensors) == 1:
            video = view_tensors[0]
        else:
            video = torch.cat(view_tensors, dim=-2)  # concat along H

        video = video / 255.0 * 2.0 - 1.0    # [0,255] → [-1,1]
        video = video.permute(1, 0, 2, 3)     # [T,C,H,W] → [C,T,H,W]
        return video

    # ------------------------------------------------------------------
    # Image preprocessing
    # ------------------------------------------------------------------

    def _preprocess_image(self, observations: dict) -> torch.Tensor:
        """Convert raw observation images to model input tensor.

        SelfGroundedPredictor expects input_image as [1, 3, H_total, W] in [-1, 1].
        Multi-view images are concatenated along H (same as training).

        Args:
            observations: {view_name: np.ndarray [H, W, 3] uint8}
        Returns:
            [1, 3, H_total, W] tensor in [-1, 1]
        """
        # Validate
        for view in self.views:
            if view not in observations:
                raise ValueError(
                    f"Missing view '{view}' in observations. "
                    f"Expected keys: {self.views}, got: {list(observations.keys())}"
                )
            arr = observations[view]
            if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(
                    f"View '{view}' must be np.ndarray [H, W, 3], got "
                    f"type={type(arr)}, shape={getattr(arr, 'shape', '?')}"
                )
            if arr.dtype != np.uint8:
                raise ValueError(f"View '{view}' must be uint8, got {arr.dtype}")

        # Resize each view and collect
        view_tensors = []
        for view in self.views:
            arr = observations[view]
            h, w = arr.shape[:2]
            w_t, h_t = self.image_target_size
            pil = Image.fromarray(arr).resize((w_t, h_t), Image.BILINEAR)
            t = torch.from_numpy(np.array(pil, dtype=np.float32))  # [H, W, 3]
            t = t.permute(2, 0, 1)  # [3, H, W]
            view_tensors.append(t)

        # Concat along H for multi-view
        if len(view_tensors) == 1:
            img = view_tensors[0]
        else:
            img = torch.cat(view_tensors, dim=-2)  # [3, H_total, W]

        # Normalize [0, 255] → [-1, 1]
        img = img / 255.0 * 2.0 - 1.0
        return img.unsqueeze(0)  # [1, 3, H_total, W]

    # ------------------------------------------------------------------
    # Joint normalization
    # ------------------------------------------------------------------

    def _normalize_joints(self, joints: dict) -> torch.Tensor:
        """Assemble and normalize raw joints from a dict to [-1, 1].

        Accepts a dict {joint_key: value} keyed by joint field names.
        When use_6d_rotation is enabled, rotation keys (ending in '_rotation')
        are converted from Euler ZYX [roll, pitch, yaw] to 6D representation.

        Args:
            joints: {str: list|float} raw joint values keyed by joint field name
        Returns:
            [1, D_joint] tensor in [-1, 1]
        """
        if not isinstance(joints, dict):
            raise TypeError(
                f"_normalize_joints expects a dict {{joint_key: value}}, "
                f"got {type(joints).__name__}. "
                f"Pass a dict keyed by joint field names (e.g. {self._joint_keys})."
            )
        if self.j_nm is None or self.j_nd is None:
            raise RuntimeError("Joint normalization params not loaded")
        if not self._joint_keys:
            raise RuntimeError("Joint keys not loaded")

        # Assemble flat vector from dict, applying 6D conversion for rotation keys
        vec = []
        for key in self._joint_keys:
            if key not in joints:
                raise ValueError(
                    f"Joint key '{key}' missing from input dict. "
                    f"Expected keys: {self._joint_keys}, got: {list(joints.keys())}"
                )
            if self.use_6d_rotation and key.endswith("_rotation"):
                # [roll, pitch, yaw] ZYX extrinsic → SO(3) → first two columns → 6D
                rpy = joints[key]
                R = _SciRotation.from_euler("ZYX", [rpy[2], rpy[1], rpy[0]]).as_matrix()
                vec.extend([R[0, 0], R[1, 0], R[2, 0], R[0, 1], R[1, 1], R[2, 1]])
            else:
                val = joints[key]
                if isinstance(val, (list, tuple)):
                    vec.extend(val)
                else:
                    vec.append(val)

        flat = np.array(vec, dtype=np.float32)  # [D_joint]
        assert flat.shape[0] == len(self.j_nm), (
            f"Assembled joint dim {flat.shape[0]} != norm dim {len(self.j_nm)}. "
            f"Check joint_keys and use_6d_rotation consistency."
        )

        normed = np.clip(
            2.0 * (flat - self.j_nm) / self.j_nd - 1.0,
            -1.0, 1.0,
        )
        if bool(getattr(self.config.data.train, "pad_to_model_dims", False)):
            if len(normed) > self.proprio_dim:
                raise ValueError("Joint state is larger than configured proprio dimension")
            normed = np.pad(normed, (0, self.proprio_dim - len(normed)))
        return torch.from_numpy(normed).float().unsqueeze(0)  # [1, D_joint]

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def _save_visualization(
        self,
        viz_dir: str,
        step_count: int,
        instruction: str,
        task_window_frames: Optional[list],
        predicted_video: Optional[list],
        gt_frames: Optional[list],
        start_progress: float,
        end_progress: float,
        pred_start_frame_idx: int,
        pred_end_frame_idx: int,
        gt_start_frame_idx: Optional[int] = None,
        gt_end_frame_idx: Optional[int] = None,
        sampled_indices_snapshot: Optional[list] = None,
        video_indices_snapshot: Optional[list] = None,
        predicted_task_frame_idx_snapshot: Optional[int] = None,
    ):
        """Save stitched video + meta.json.

        Columns: [task_video | gt_aligned | pred_aligned | predicted | GT]
        gt_aligned is skipped when gt_start_frame_idx is None.

        task_window_frames: list of multi-view PIL frames at video_indices (~21 frames).
        Borders: red = predicted alignment, green = GT alignment, gray = outside.

        The *_snapshot params are snapshotted copies of self state, allowing this
        method to run safely in a background thread without racing with the next
        infer_real() call.
        """
        os.makedirs(viz_dir, exist_ok=True)

        # Determine number of output frames
        n_frames = 0
        if predicted_video is not None:
            n_frames = len(predicted_video)
        elif gt_frames is not None:
            n_frames = len(gt_frames)
        if n_frames == 0:
            return

        def _to_pil(x):
            if isinstance(x, Image.Image):
                return x
            return Image.fromarray(x)

        def _resize(img, tw, th):
            if img.size == (tw, th):
                return img
            return img.resize((tw, th), Image.BILINEAR)

        def _resample_to_n(frames, n):
            """Resample a list of frames to exactly n frames."""
            if not frames:
                return []
            if len(frames) == n:
                return list(frames)
            idx = np.linspace(0, len(frames) - 1, n, dtype=int)
            return [frames[i] for i in idx]

        # ── Build raw columns ──────────────────────────────────────────
        # Column 1: task_video — all video frames with borders
        task_col_raw = []
        if task_window_frames is not None and len(task_window_frames) > 0:
            for fi, pil_frame in enumerate(task_window_frames):
                frame = pil_frame.copy()
                draw = ImageDraw.Draw(frame)
                w, h = frame.size
                if pred_start_frame_idx <= fi <= pred_end_frame_idx:
                    color = (255, 0, 0)  # red — predicted alignment
                elif (gt_start_frame_idx is not None
                      and gt_start_frame_idx <= fi <= gt_end_frame_idx):
                    color = (0, 255, 0)  # green — GT alignment
                else:
                    color = (128, 128, 128)  # gray
                for offset in range(2):
                    draw.rectangle(
                        [offset, offset, w - 1 - offset, h - 1 - offset],
                        outline=color,
                    )
                task_col_raw.append(frame)
            task_col_raw = _resample_to_n(task_col_raw, n_frames)

        # Column 2: gt_aligned — GT progress-matched segment
        gt_aligned_col_raw = []
        if (gt_start_frame_idx is not None
                and task_window_frames is not None
                and len(task_window_frames) > 0):
            gt_subset = task_window_frames[gt_start_frame_idx:gt_end_frame_idx + 1]
            gt_aligned_col_raw = _resample_to_n(gt_subset, n_frames)

        # Column 3: pred_aligned — predicted progress segment
        pred_aligned_col_raw = []
        if task_window_frames is not None and len(task_window_frames) > 0:
            pred_subset = task_window_frames[pred_start_frame_idx:pred_end_frame_idx + 1]
            pred_aligned_col_raw = _resample_to_n(pred_subset, n_frames)

        # Column 4: predicted video
        pred_col_raw = [_to_pil(f) for f in (predicted_video or [])[:n_frames]]

        # Column 5: GT
        gt_col_raw = [_to_pil(f) for f in (gt_frames or [])[:n_frames]]

        # ── Determine uniform column size ──────────────────────────────
        ref_img = None
        for col in [pred_col_raw, gt_col_raw, task_col_raw]:
            if col:
                ref_img = col[0]
                break
        if ref_img is None:
            return
        col_w, col_h = ref_img.size

        def _fill_or_resize(col):
            if not col:
                return [Image.new("RGB", (col_w, col_h), (0, 0, 0))] * n_frames
            return [_resize(img, col_w, col_h) for img in col]

        task_col = _fill_or_resize(task_col_raw)
        pred_aligned_col = _fill_or_resize(pred_aligned_col_raw)
        pred_col = _fill_or_resize(pred_col_raw)
        gt_col = _fill_or_resize(gt_col_raw)

        # ── Assemble columns ───────────────────────────────────────────
        columns = [("task_video", task_col)]
        if gt_start_frame_idx is not None:
            gt_aligned_col = _fill_or_resize(gt_aligned_col_raw)
            columns.append(("gt_aligned", gt_aligned_col))
        columns += [
            ("pred_aligned", pred_aligned_col),
            ("predicted", pred_col),
            ("GT", gt_col),
        ]

        n_cols = len(columns)
        total_w = col_w * n_cols

        info_text = (
            f"step={step_count} | progress={start_progress:.3f}->{end_progress:.3f} "
            f"| pred_fi=[{pred_start_frame_idx},{pred_end_frame_idx}]"
        )
        if gt_start_frame_idx is not None:
            info_text += f" | gt_fi=[{gt_start_frame_idx},{gt_end_frame_idx}]"
        info_text += f" | {instruction[:80]}"

        _line_h = 11
        _wrapped = textwrap.wrap(info_text, width=max(20, total_w // 7)) or [""]
        _text_h = len(_wrapped) * _line_h + 6

        stitched_frames = []
        for t in range(n_frames):
            canvas = Image.new("RGB", (total_w, col_h + _text_h), (0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            x = 0
            for label, col_imgs in columns:
                canvas.paste(col_imgs[t], (x, 0))
                draw.rectangle([(x, 0), (x + len(label) * 6 + 8, 13)], fill=(0, 0, 0))
                draw.text((x + 4, 2), label, fill=(255, 255, 255))
                x += col_w
            # Frame counter
            _fc = f"{t+1}/{n_frames}"
            _fc_w = len(_fc) * 6 + 8
            draw.rectangle([(total_w - _fc_w, 0), (total_w, 13)], fill=(0, 0, 0))
            draw.text((total_w - _fc_w + 4, 2), _fc, fill=(255, 255, 255))
            # Text strip
            for i, line in enumerate(_wrapped):
                draw.text((4, col_h + 3 + i * _line_h), line, fill=(255, 255, 255))
            stitched_frames.append(canvas)

        # Save MP4
        mp4_path = os.path.join(viz_dir, f"step_{step_count:05d}_stitched.mp4")
        save_mp4(stitched_frames, mp4_path, fps=8)
        _update_latest_symlink(mp4_path, "latest_stitched.mp4")

        # Save meta.json
        meta = {
            "step_count": step_count,
            "sampled_indices": sampled_indices_snapshot,
            "video_indices": video_indices_snapshot,
            "start_progress": start_progress,
            "end_progress": end_progress,
            "pred_start_frame_idx": pred_start_frame_idx,
            "pred_end_frame_idx": pred_end_frame_idx,
            "gt_start_frame_idx": gt_start_frame_idx,
            "gt_end_frame_idx": gt_end_frame_idx,
            "predicted_absolute_frame": predicted_task_frame_idx_snapshot,
            "instruction": instruction,
        }
        meta_path = os.path.join(viz_dir, f"step_{step_count:05d}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        _update_latest_symlink(meta_path, "latest_meta.json")

        logger.info("[viz] Saved %s", mp4_path)

    # ------------------------------------------------------------------
    # Main inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_real(
        self,
        observations: dict,
        joints: dict,
        instruction: str,
        *,
        episode_dir: Optional[str] = None,
        seed: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        save_intermediates: bool = False,
        visualize: bool = False,
        viz_dir: Optional[str] = None,
        step_count: int = 0,
        gt_frames: Optional[list] = None,
        gt_progress_list: Optional[dict] = None,
        current_agent_idx: Optional[int] = None,
        gt_action_chunk: Optional[np.ndarray] = None,
        oracle_progress: Optional[Sequence[float]] = None,
        predict_progress_with_oracle_window: bool = False,
    ) -> dict:
        """Main inference entry point. Takes raw sensor data, returns denormalized action.

        Args:
            observations: {view_name: np.ndarray [H, W, 3] uint8}
            joints: {str: list|float} raw joint values keyed by joint field name
            instruction: task description text
            episode_dir: task video episode dir (auto-loads on first call)
            seed: random seed for diffusion sampling
            num_inference_steps: override self.diffusion_steps
            save_intermediates: if True, include predicted video frames in output
            visualize: if True, save stitched video + meta to viz_dir
            viz_dir: directory for visualization output (required if visualize=True)
            step_count: current step index (for file naming)
            gt_frames: list[np.ndarray [H,W,3] uint8] GT frames for visualization
            gt_progress_list: dict {frame_idx_str: progress} from info_dtw.json, or None
            current_agent_idx: current agent frame index for GT alignment
            gt_action_chunk: [K, D] GT action chunk for action plot (optional)
            predict_progress_with_oracle_window: use oracle progress only to select
                a training_dtw window, while predicting progress without an override.

        Returns:
            dict with keys:
                action_raw:    [max_action_len, D_euler] denormalized action
                action_normed: [max_action_len, action_dim] model output in [-1, 1]
                predicted_video: list[PIL.Image] (only if save_intermediates)
                task_video_indices: list[int] sampled keyframe indices
        """
        steps = num_inference_steps or self.diffusion_steps

        task_window_mode = getattr(self, "task_window_mode", "centered_uniform")
        if predict_progress_with_oracle_window and (
                task_window_mode != "training_dtw" or oracle_progress is None):
            raise ValueError("Predicting progress with an oracle window requires training_dtw and oracle_progress")
        if task_window_mode == "training_dtw" and oracle_progress is None:
            raise ValueError(
                "training_dtw currently requires oracle_progress; predicted-progress "
                "window alignment must be validated before free-running deployment")
        if task_window_mode in ("training_dtw_predicted", "training_dtw_predicted_frames") and oracle_progress is not None:
            raise ValueError(
                "training_dtw_predicted estimates progress from model outputs and does not accept oracle_progress")
        # Phase 1: Input validation + preprocessing
        input_image = self._preprocess_image(observations)  # [1, 3, H_total, W]
        proprio = self._normalize_joints(joints)             # [1, D_joint]

        # Phase 2: Task video
        task_video_tensor = None
        task_video_dropped = False
        task_window_pil_frames = None
        training_window_progress_pair = None
        if self.use_task_video:
            if episode_dir is not None and not self.task_video_loaded:
                self.set_task_video(episode_dir)
            if not self.task_video_loaded:
                raise RuntimeError(
                    "use_task_video=True but task video not loaded. "
                    "Provide episode_dir or call set_task_video() first."
                )
            n_views = len(self.views)
            max_frames = self.task_max_frames[n_views][1]
            if oracle_progress is not None:
                # Place the window where perfect progress tracking would have put it.
                self.predicted_task_frame_idx = self._nearest_task_frame(oracle_progress[0])
            if task_window_mode == "training_dtw":
                task_video_tensor = self._get_training_dtw_window(max_frames, oracle_progress)
            elif task_window_mode == "training_dtw_predicted":
                training_window_progress_pair = self._predicted_window_progress()
                task_video_tensor = self._get_training_dtw_window(
                    max_frames, training_window_progress_pair
                )
            elif task_window_mode == "training_dtw_predicted_frames":
                if self._estimated_task_frame is None or self._task_aligned_progress is None:
                    raise RuntimeError("Predicted frame mode requires a loaded task video")
                start = self._estimated_task_frame
                end = min(start + self.action_frames, self.task_total_frames - 1)
                training_window_progress_pair = [
                    float(self._task_aligned_progress[start]),
                    float(self._task_aligned_progress[end]),
                ]
                task_video_tensor = self._get_training_dtw_window(
                    max_frames, training_window_progress_pair, frame_pair=(start, end))
            else:
                task_video_tensor = self._get_task_video_window(max_frames)
            # Build multi-view PIL frames for visualization (all video_indices frames)
            if visualize and self._task_frames is not None:
                task_window_pil_frames = []
                for idx in (self.current_video_indices or []):
                    view_imgs = [self._task_frames[v][idx]
                                 for v in range(len(self.views))]
                    task_window_pil_frames.append(_vstack_pil(view_imgs))

        if not self.use_task_video:
            # Construct zero task_video to match training's "all dropped" behavior.
            # Training dataset returns zeros [C, T_task, H_total, W] with task_video_dropped=True;
            # this ensures inference walks the same prepend_cross_attn path.
            n_views = len(self.views)
            max_frames = self.task_max_frames[n_views][1]
            S = max_frames - 1
            T_task = 1 + S * (self.n_per_seg - 1)
            _, _, H_total, W = input_image.shape  # [1, 3, H_total, W]
            task_video_tensor = torch.zeros(3, T_task, H_total, W)
            task_video_dropped = True

        # Phase 3: Text encoding
        if self.use_task_video and not self.use_task_description:
            if self._cached_context is None:
                context, context_mask = self.model.encode_prompt(instruction)
                self._cached_context = (torch.zeros_like(context), torch.zeros_like(context_mask))
                self._cached_prompt = None
            context, context_mask = self._cached_context
        else:
            if self._cached_prompt != instruction or self._cached_context is None:
                context, context_mask = self.model.encode_prompt(instruction)
                self._cached_context = (context, context_mask)
                self._cached_prompt = instruction
            else:
                context, context_mask = self._cached_context

        # Phase 4: Model inference
        num_video_frames = max(5, self.frames)
        if num_video_frames % 4 != 1:
            num_video_frames = (num_video_frames // 4) * 4 + 1

        result = self.model.infer_joint(
            prompt=None,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=self.max_action_len,
            context=context.clone(),
            context_mask=context_mask.clone(),
            proprio=proprio,
            task_video=task_video_tensor,
            num_inference_steps=steps,
            seed=seed,
            test_action_with_infer_action=False,
            task_video_dropped=task_video_dropped,
            progress_override=(
                None if oracle_progress is None or task_window_mode in (
                    "training_dtw_predicted", "training_dtw_predicted_frames")
                or predict_progress_with_oracle_window
                else self._oracle_progress_override(oracle_progress)
            ),
        )

        action_full = result["action"].cpu().numpy()  # [max_action_len, action_dim+2]
        action_normed = action_full[:, :len(self.norm_low)]
        norm_low_by_horizon = getattr(self, "norm_low_by_horizon", None)
        norm_high_by_horizon = getattr(self, "norm_high_by_horizon", None)
        # Bound rare exploding outputs to the training-target clip range ([-1, 1], or
        # +-qpos_delta_clip on qpos-offset columns).
        bound = np.ones(
            (action_normed.shape[0], action_normed.shape[1])
            if norm_low_by_horizon is not None
            else action_normed.shape[1],
            dtype=np.float32,
        )
        for start, dim in self._qpos_delta_columns:
            if bound.ndim == 1:
                bound[start:start + dim] = self.qpos_delta_clip
            else:
                bound[:, start:start + dim] = self.qpos_delta_clip
        if np.any(np.abs(action_normed) > 1.5 * bound):
            logger.warning("Clamping out-of-range normalized actions (absmax %.3g)", np.abs(action_normed).max())
        action_normed = np.clip(action_normed, -bound, bound)

        # Phase 5: Denormalize (and convert relative→absolute if needed)
        norm_low = norm_low_by_horizon if norm_low_by_horizon is not None else self.norm_low
        norm_high = norm_high_by_horizon if norm_high_by_horizon is not None else self.norm_high
        if self.use_relative_action and joints is not None:
            # Step 1: denormalize without 6D→Euler (relative_to_absolute needs 6D)
            action_raw = denormalize_action(
                action_normed,
                norm_low,
                norm_high,
                use_6d_rotation=False,
                action_col_map=self._action_col_map,
            )
            # Step 2: relative → absolute using follower state from joints dict
            action_raw = relative_to_absolute(
                action_raw, joints, self._action_col_map,
            )
            # Step 3: 6D → Euler
            if self.use_6d_rotation and self._action_col_map is not None:
                action_raw = decode_6d_to_euler(action_raw, self._action_col_map)
        else:
            action_raw = denormalize_action(
                action_normed,
                norm_low,
                norm_high,
                use_6d_rotation=self.use_6d_rotation,
                action_col_map=self._action_col_map,
            )
            if self._qpos_delta_columns:
                if joints is None:
                    raise ValueError("qpos-delta checkpoints need the current joints to decode actions")
                current_qpos = np.concatenate(
                    [np.atleast_1d(np.asarray(joints[key], dtype=np.float32)) for key in self._joint_keys]
                )
                action_raw = add_qpos_reference(action_raw, current_qpos, self._qpos_delta_columns)

        # Phase 6: Progress → video frame index mapping
        # progress ∈ [-1, 1] → frame index ∈ [0, T_task - 1]
        progress_pred = result.get("progress")
        if progress_pred is not None:
            progress_pred = progress_pred.cpu().numpy() if hasattr(progress_pred, 'cpu') else progress_pred
            if not np.isfinite(progress_pred).all():
                raise ValueError("Model produced non-finite progress prediction")
            _start_progress = float(progress_pred[0])
            _end_progress = float(progress_pred[1])
        else:
            if task_window_mode in ("training_dtw_predicted", "training_dtw_predicted_frames") or predict_progress_with_oracle_window:
                raise RuntimeError("Model did not return progress required for predicted window alignment")
            _start_progress = 0.0
            _end_progress = 0.0

        T_task = len(self.current_video_indices) if self.current_video_indices else 1
        _pred_start_fi = int((_start_progress + 1.0) / 2.0 * (T_task - 1))
        _pred_start_fi = max(0, min(_pred_start_fi, T_task - 1))
        _pred_end_fi = int((_end_progress + 1.0) / 2.0 * (T_task - 1))
        _pred_end_fi = max(0, min(_pred_end_fi, T_task - 1))

        # Advance task video window using predicted end progress → keyframe index
        if self.current_video_indices is not None:
            _abs_frame = self.current_video_indices[_pred_end_fi]
            self.predicted_task_frame_idx = _abs_frame
            if task_window_mode == "training_dtw_predicted":
                self._update_predicted_window_progress((_start_progress, _end_progress))
            elif task_window_mode == "training_dtw_predicted_frames":
                self._estimated_task_frame = advance_demo_frame(
                    self._estimated_task_frame, self.current_video_indices,
                    (_start_progress, _end_progress), self.task_total_frames,
                    self.task_window_min_advance)
                self._estimated_task_progress = float(self._task_aligned_progress[self._estimated_task_frame])
                self.predicted_task_frame_idx = self._estimated_task_frame

        # Phase 7: GT aligned computation (frame-level in video_indices)
        _gt_start_fi = None
        _gt_end_fi = None
        if (gt_progress_list is not None
                and current_agent_idx is not None
                and self.current_video_indices is not None):
            agent_progress = gt_progress_list.get(str(current_agent_idx))
            if agent_progress is not None:
                video_progresses = []
                for idx in self.current_video_indices:
                    # Map filtered index → raw frame index for progress lookup
                    raw_idx = self._task_raw_indices[idx] if self._task_raw_indices else idx
                    p = gt_progress_list.get(str(raw_idx))
                    video_progresses.append(float(p) if p is not None else float('inf'))
                video_progresses = np.array(video_progresses, dtype=float)
                _gt_start_fi = int(np.argmin(np.abs(video_progresses - float(agent_progress))))
                _gt_end_fi = min(_gt_start_fi + self.frames_per_seg, T_task - 1)

        if visualize and viz_dir is not None:
            # Snapshot mutable self state for thread safety
            _snap_sampled = list(self.current_sampled_indices) if self.current_sampled_indices else None
            _snap_video = list(self.current_video_indices) if self.current_video_indices else None
            _snap_pred_frame = self.predicted_task_frame_idx

            self._drain_viz_futures()
            self._viz_futures.append(self._viz_executor.submit(
                self._save_visualization,
                viz_dir=viz_dir,
                step_count=step_count,
                instruction=instruction,
                task_window_frames=task_window_pil_frames,
                predicted_video=result.get("video"),
                gt_frames=gt_frames,
                start_progress=_start_progress,
                end_progress=_end_progress,
                pred_start_frame_idx=_pred_start_fi,
                pred_end_frame_idx=_pred_end_fi,
                gt_start_frame_idx=_gt_start_fi,
                gt_end_frame_idx=_gt_end_fi,
                sampled_indices_snapshot=_snap_sampled,
                video_indices_snapshot=_snap_video,
                predicted_task_frame_idx_snapshot=_snap_pred_frame,
            ))

            # Action plot (if GT provided)
            if gt_action_chunk is not None:
                _pred_chunk = action_raw[:len(gt_action_chunk)].copy()
                _gt_chunk = gt_action_chunk.copy()
                def _save_action_plot_with_latest():
                    plot_path = os.path.join(viz_dir, f"step_{step_count:05d}_action.png")
                    save_action_plot(
                        plot_path, _pred_chunk, _gt_chunk,
                        title=f"Action chunk @ t={step_count}",
                    )
                    _update_latest_symlink(plot_path, "latest_action.png")
                self._viz_futures.append(
                    self._viz_executor.submit(_save_action_plot_with_latest)
                )

        # Phase 8: Build output
        output = {
            "action_raw": action_raw,
            "action_normed": action_normed,
            "task_video_indices": self.current_sampled_indices,
            "video_indices": self.current_video_indices,
            "predicted_progress": _end_progress,
            "predicted_start_progress": _start_progress,
            "pred_start_frame_idx": _pred_start_fi,
            "pred_end_frame_idx": _pred_end_fi,
        }
        if task_window_mode in ("training_dtw_predicted", "training_dtw_predicted_frames"):
            output["task_window_progress_pair"] = training_window_progress_pair
            output["estimated_task_progress"] = self._estimated_task_progress
        if task_window_mode == "training_dtw_predicted_frames":
            output["estimated_task_frame"] = self._estimated_task_frame

        if save_intermediates and "video" in result:
            output["predicted_video"] = result["video"]

        return output
