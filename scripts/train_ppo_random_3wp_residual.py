"""PPO residual training for random 3WP after teacher baseline passes (TASK-RL-02)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimWaypointDemoEnv  # noqa: E402
from rl_benchmark_env.learnability_config import (  # noqa: E402
    curriculum_from_dict,
    learnability_from_dict,
)
from rl_benchmark_env.curriculum_config import CurriculumParams  # noqa: E402
from rl_benchmark_env.learnability_config import LearnabilityParams  # noqa: E402

CONFIG_JSON = OUTPUT_DIR / "logs" / "teacher_random_3wp_learnable_config.json"
MODEL_PATH = OUTPUT_DIR / "models" / "ppo_random_3wp_residual_best.zip"
SUMMARY_PATH = OUTPUT_DIR / "logs" / "ppo_random_3wp_residual_training_summary.json"
CURVE_PATH = OUTPUT_DIR / "plots" / "ppo_random_3wp_residual_training_curve.png"
SINGLE_EASY_CKPT = OUTPUT_DIR / "models" / "random_waypoint_campaign" / "stage_1_single_easy_best.zip"


class EpisodeRewardCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.capture_counts: list[int] = []
        self._current_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None:
            return True
        self._current_reward += float(rewards[0])
        if bool(dones[0]):
            self.episode_rewards.append(self._current_reward)
            cap = 0
            if infos and len(infos) > 0:
                cap = int(infos[0].get("captured_count", 0))
            self.capture_counts.append(cap)
            self._current_reward = 0.0
        return True


def load_learnable_config() -> tuple[CurriculumParams, LearnabilityParams]:
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(
            f"Teacher config not found: {CONFIG_JSON}. "
            "Run evaluate_teacher_random_3wp.py first."
        )
    with CONFIG_JSON.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not data.get("teacher_passed"):
        raise RuntimeError("Teacher baseline did not pass; PPO training blocked.")
    return curriculum_from_dict(data["curriculum"]), learnability_from_dict(data["learnability"])


def make_env(curriculum: CurriculumParams, learnability: LearnabilityParams) -> JSBSimWaypointDemoEnv:
    return JSBSimWaypointDemoEnv(
        curriculum_mode="random_3wp_easy",
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode="residual",
        learnability_params=learnability,
    )


def plot_curve(rewards: list[float], path: Path) -> None:
    if not rewards:
        return
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rewards, alpha=0.5)
    if len(rewards) >= 10:
        w = min(30, len(rewards) // 5)
        kernel = np.ones(w) / w
        ax.plot(np.convolve(rewards, kernel, mode="valid"), "r", linewidth=2)
    ax.set_title("PPO Residual 3WP Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO residual random 3WP")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    timesteps = 100_000 if args.quick else args.timesteps

    print("=== TASK-RL-02: PPO Residual Random 3WP Training ===")
    curriculum, learnability = load_learnable_config()
    env = make_env(curriculum, learnability)

    t0 = time.time()
    callback = EpisodeRewardCallback()
    if SINGLE_EASY_CKPT.exists():
        print(f"[init] fine-tune from {SINGLE_EASY_CKPT}")
        model = PPO.load(str(SINGLE_EASY_CKPT), env=env)
        model.set_env(env)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=args.seed,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            clip_range=0.2,
        )

    model.learn(total_timesteps=timesteps, callback=callback, reset_num_timesteps=False)
    wall = time.time() - t0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))

    caps = callback.capture_counts
    summary = {
        "timesteps": timesteps,
        "wall_clock_seconds": wall,
        "steps_per_second": timesteps / wall if wall > 0 else 0,
        "episodes": len(callback.episode_rewards),
        "mean_reward": float(np.mean(callback.episode_rewards)) if callback.episode_rewards else None,
        "capture_rate_ge2": float(np.mean([c >= 2 for c in caps])) if caps else 0.0,
        "mean_captured": float(np.mean(caps)) if caps else 0.0,
        "model_path": str(MODEL_PATH),
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    plot_curve(callback.episode_rewards, CURVE_PATH)
    env.close()

    print(f"[output] {MODEL_PATH}")
    print(f"[summary] wall={wall:.1f}s sps={summary['steps_per_second']:.1f} mean_cap={summary['mean_captured']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
