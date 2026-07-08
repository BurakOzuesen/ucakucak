"""Train PPO on JSBSim waypoint demo environment (Task-DEMO-01)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimWaypointDemoEnv

MODEL_PATH = OUTPUT_DIR / "models" / "ppo_waypoint_demo.zip"
SUMMARY_PATH = OUTPUT_DIR / "logs" / "ppo_waypoint_training_summary.json"


class EpisodeRewardCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self._current_reward = 0.0
        self._current_length = 0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if rewards is None or dones is None:
            return True
        self._current_reward += float(rewards[0])
        self._current_length += 1
        if bool(dones[0]):
            self.episode_rewards.append(self._current_reward)
            self.episode_lengths.append(self._current_length)
            self._current_reward = 0.0
            self._current_length = 0
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO waypoint demo")
    parser.add_argument("--timesteps", type=int, default=20000)
    parser.add_argument("--smoke", action="store_true", help="Quick 5k timestep smoke train")
    args = parser.parse_args()
    timesteps = 5000 if args.smoke else args.timesteps

    print("=== Task-DEMO-01: PPO Waypoint Demo Training ===")
    print(f"[config] total_timesteps={timesteps}")

    env = JSBSimWaypointDemoEnv()
    callback = EpisodeRewardCallback()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
    )
    model.learn(total_timesteps=timesteps, callback=callback)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))

    rewards = callback.episode_rewards
    summary = {
        "total_timesteps": timesteps,
        "episodes_completed": len(rewards),
        "episode_rewards": rewards,
        "episode_lengths": callback.episode_lengths,
        "mean_episode_reward": float(np.mean(rewards)) if rewards else None,
        "last_episode_reward": float(rewards[-1]) if rewards else None,
        "model_path": str(MODEL_PATH),
        "demo_mode": "jsbsim_backed_assisted_guidance",
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"[output] model: {MODEL_PATH}")
    print(f"[output] summary: {SUMMARY_PATH}")
    if rewards:
        print(f"[summary] episodes={len(rewards)} mean_reward={np.mean(rewards):.2f}")
    env.close()
    print("PPO waypoint demo training completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
