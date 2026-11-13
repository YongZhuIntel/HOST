"""Shared anchor-based demo keyframe alignment for training and evaluation."""
import random

import numpy as np


def aligned_keyframes(task_progress, agent_progress, max_frames, anchor,
                      interval_min, interval_max):
    task = np.asarray(task_progress, dtype=float)
    agent = np.asarray(agent_progress, dtype=float)
    if (task.ndim != 1 or agent.ndim != 1 or not len(task) or not len(agent)
            or not np.isfinite(task).all() or not np.isfinite(agent).all()):
        raise ValueError("Alignment requires non-empty finite progress arrays")
    if not 0 <= anchor <= max_frames - len(agent):
        raise ValueError("Anchor and agent keyframes must fit in the demo window")
    if interval_min < 0 or interval_max < interval_min:
        raise ValueError("Invalid demo sampling interval range")
    aligned = [int(np.argmin(np.abs(task - value))) for value in agent]
    sampled = [0] * max_frames
    sampled[anchor:anchor + len(aligned)] = aligned
    current = aligned[0]
    for pos in range(anchor - 1, -1, -1):
        current = max(0, current - random.randint(interval_min, interval_max))
        sampled[pos] = current
    current = aligned[-1]
    for pos in range(anchor + len(aligned), max_frames):
        current = min(len(task) - 1, current + random.randint(interval_min, interval_max))
        sampled[pos] = current
    return sampled


def progress_pair_at_frame(task_progress, current_progress, frame_step):
    task = np.asarray(task_progress, dtype=float)
    if (task.ndim != 1 or not len(task) or not np.isfinite(task).all()
            or np.any((task < 0) | (task > 1))):
        raise ValueError("Progress tracking requires a non-empty [0, 1] progress sequence")
    if not np.isfinite(current_progress) or not 0 <= current_progress <= 1:
        raise ValueError("Current task progress must be finite and in [0, 1]")
    if frame_step <= 0:
        raise ValueError("Progress tracking frame_step must be positive")
    start = int(np.argmin(np.abs(task - current_progress)))
    end = min(start + int(frame_step), len(task) - 1)
    return [float(task[start]), float(task[end])]


def map_window_progress(task_progress, video_indices, normalized_progress):
    task = np.asarray(task_progress, dtype=float)
    indices = np.asarray(video_indices, dtype=int)
    prediction = np.asarray(normalized_progress, dtype=float)
    if (task.ndim != 1 or not len(task) or not np.isfinite(task).all()
            or np.any((task < 0) | (task > 1))):
        raise ValueError("Progress tracking requires a non-empty [0, 1] progress sequence")
    if (indices.ndim != 1 or not len(indices) or np.any(indices < 0)
            or np.any(indices >= len(task))):
        raise ValueError("Window video indices must be a non-empty valid index sequence")
    if prediction.shape != (2,) or not np.isfinite(prediction).all():
        raise ValueError("Predicted local progress must contain two finite values")
    local_indices = ((np.clip(prediction, -1.0, 1.0) + 1.0) * 0.5
                     * (len(indices) - 1)).astype(int)
    return [float(task[indices[index]]) for index in local_indices]


def advance_demo_frame(current_frame, video_indices, normalized_progress, frame_count, min_advance=1):
    indices = np.asarray(video_indices, dtype=int)
    prediction = np.asarray(normalized_progress, dtype=float)
    if (frame_count <= 0 or current_frame < 0 or current_frame >= frame_count
            or min_advance < 0):
        raise ValueError("Invalid current demo frame, frame count, or minimum advance")
    if (indices.ndim != 1 or not len(indices) or np.any(indices < 0)
            or np.any(indices >= frame_count) or np.any(np.diff(indices) < 0)):
        raise ValueError("Window video indices must be valid and nondecreasing")
    if prediction.shape != (2,) or not np.isfinite(prediction).all():
        raise ValueError("Predicted local progress must contain two finite values")
    local_indices = ((np.clip(prediction, -1.0, 1.0) + 1.0) * 0.5
                     * (len(indices) - 1)).astype(int)
    delta = max(min_advance, int(indices[local_indices[1]] - indices[local_indices[0]]))
    return min(current_frame + delta, frame_count - 1)
