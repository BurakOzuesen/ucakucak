"""Train PPO on easy single-waypoint capture demo (Task-DEMO-02)."""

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

MODEL_PATH = OUTPUT_DIR / "models" / "ppo_single_waypoint_demo.zip"
SUMMARY_PATH = OUTPUT_DIR / "logs" / "ppo_single_waypoint_training_summary.json"
TRAINING_CURVE_PATH = OUTPUT_DIR / "plots" / "ppo_single_waypoint_training_curve.png"


class EpisodeRewardCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.capture_count: list[int] = []
        self._current_reward = 0.0
        self._current_length = 0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None:
            return True
        self._current_reward += float(rewards[0])
        self._current_length += 1
        if bool(dones[0]):
            self.episode_rewards.append(self._current_reward)
            self.episode_lengths.append(self._current_length)
            captured = 0
            if infos and len(infos) > 0:
                captured = int(infos[0].get("captured_count", 0))
            self.capture_count.append(captured)
            self._current_reward = 0.0
            self._current_length = 0
        return True


def make_env(seed: int | None = None) -> JSBSimWaypointDemoEnv:
    env = JSBSimWaypointDemoEnv(curriculum_mode="single_easy")
    if seed is not None:
        env.reset(seed=seed)
    return env


def plot_training_curve(rewards: list[float], path: Path) -> None:
    if not rewards:
        return
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(rewards) + 1), rewards, "-b", alpha=0.6, label="Episode reward")
    if len(rewards) >= 5:
        window = min(20, len(rewards))
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax.plot(
            range(window, len(rewards) + 1),
            smoothed,
            "-r",
            linewidth=2,
            label=f"Moving avg ({window})",
        )
    ax.set_title("PPO Single Waypoint Demo Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO single-waypoint easy demo")
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--quick-timesteps", type=int, default=10000)
    parser.add_argument("--quick", action="store_true", help="Use --quick-timesteps instead")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    timesteps = args.quick_timesteps if args.quick else args.timesteps

    print("=== Task-DEMO-02: PPO Single Waypoint Easy Demo Training ===")
    print(f"[config] curriculum_mode=single_easy total_timesteps={timesteps} seed={args.seed}")

    env = make_env()
    callback = EpisodeRewardCallback()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.02,
    )
    model.learn(total_timesteps=timesteps, callback=callback)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))

    rewards = callback.episode_rewards
    captures = callback.capture_count
    summary = {
        "task": "DEMO-02",
        "curriculum_mode": "single_easy",
        "total_timesteps": timesteps,
        "seed": args.seed,
        "episodes_completed": len(rewards),
        "episode_rewards": rewards,
        "episode_lengths": callback.episode_lengths,
        "capture_count_per_episode": captures,
        "mean_episode_reward": float(np.mean(rewards)) if rewards else None,
        "capture_success_rate": float(np.mean([c >= 1 for c in captures])) if captures else None,
        "model_path": str(MODEL_PATH),
        "demo_mode": "jsbsim_backed_assisted_guidance",
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    plot_training_curve(rewards, TRAINING_CURVE_PATH)

    print(f"[output] model: {MODEL_PATH}")
    print(f"[output] summary: {SUMMARY_PATH}")
    print(f"[output] training curve: {TRAINING_CURVE_PATH}")
    if rewards:
        cap_rate = np.mean([c >= 1 for c in captures]) if captures else 0.0
        print(
            f"[summary] episodes={len(rewards)} mean_reward={np.mean(rewards):.2f} "
            f"capture_rate={cap_rate:.1%}"
        )
    env.close()
    print("PPO single waypoint demo training completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
