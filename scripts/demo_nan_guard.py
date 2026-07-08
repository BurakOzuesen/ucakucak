"""NaN/Inf safety wrapper for demo env training (TASK-DEMO-FINAL-2)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class NaNSafeDemoWrapper(gym.Wrapper):
    """Sanitize actions and abort episodes on non-finite obs/reward."""

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        action = np.clip(action, -1.0, 1.0)
        obs, reward, terminated, truncated, info = self.env.step(action)
        nan_abort = False
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
            nan_abort = True
        if not np.isfinite(reward):
            reward = 0.0
            nan_abort = True
        if nan_abort:
            terminated = True
            info = dict(info)
            info["nan_abort"] = True
        return obs, reward, terminated, truncated, info


def sanitize_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(action, -1.0, 1.0)
