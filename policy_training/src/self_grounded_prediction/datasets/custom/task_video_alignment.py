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
