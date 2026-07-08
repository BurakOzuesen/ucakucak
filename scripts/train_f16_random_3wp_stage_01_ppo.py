"""PPO training for F-16 random nonlinear 3WP missions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from demo_nan_guard import NaNSafeDemoWrapper  # noqa: E402
from f16_nav_rl_config import (  # noqa: E402
    DEFAULT_RANDOM_3WP_STAGE01_CONFIG,
    get_curriculum_params,
    get_training_params,
    get_warm_start_params,
    load_f16_nav_rl_config,
)
from f16_random_3wp_eval_utils import run_episode  # noqa: E402
from rl_benchmark_env import F16Random3WPEnv  # noqa: E402

BEST_MODEL = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_best_agent.zip"
FINAL_MODEL = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_final_agent.zip"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_train_summary.json"
MONITOR_PATH = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_training_monitor.csv"
REWARD_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_stage_01_training_reward.png"
EVAL_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_stage_01_eval_captured.png"
WARM_START = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_selected_agent.zip"


class EpisodeStatsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_captured: list[int] = []
        self.nan_aborts = 0
        self._cur_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None:
            return True
        self._cur_reward += float(rewards[0])
        if infos and infos[0].get("nan_abort"):
            self.nan_aborts += 1
        if bool(dones[0]):
            self.episode_rewards.append(self._cur_reward)
            cap = int(infos[0].get("captured_count", 0)) if infos else 0
            self.episode_captured.append(cap)
            self._cur_reward = 0.0
        return True


class Random3WPEvalCallback(BaseCallback):
    def __init__(self, cfg: dict, eval_freq: int, best_path: Path, eval_episodes: int = 20) -> None:
        super().__init__()
        self.cfg = cfg
        self.eval_freq = eval_freq
        self.best_path = best_path
        self.eval_episodes = eval_episodes
        self.eval_points: list[dict] = []
        self.best_score = -1.0

    def _evaluate(self) -> dict[str, float]:
        env = F16Random3WPEnv(config_dict=self.cfg)
        captured: list[int] = []
        s2: list[bool] = []
        s3: list[bool] = []
        try:
            for ep in range(self.eval_episodes):
                row = run_episode(
                    env,
                    lambda obs, e: self.model.predict(obs, deterministic=True)[0],
                    seed=10000 + ep,
                )
                captured.append(row["captured_count"])
                s2.append(row["success_2plus"])
                s3.append(row["success_3of3"])
        finally:
            env.close()
        return {
            "mean_captured": float(np.mean(captured)) if captured else 0.0,
            "success_rate_2plus": float(np.mean(s2)) if s2 else 0.0,
            "success_rate_3of3": float(np.mean(s3)) if s3 else 0.0,
        }

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        metrics = self._evaluate()
        self.eval_points.append({"timestep": self.num_timesteps, **metrics})
        score = metrics["mean_captured"] + metrics["success_rate_2plus"]
        print(
            f"  eval @ {self.num_timesteps}: cap={metrics['mean_captured']:.2f} "
            f"2+={metrics['success_rate_2plus']:.2f} 3/3={metrics['success_rate_3of3']:.2f}"
        )
        if score > self.best_score:
            self.best_score = score
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_path))
        return True


def make_env(cfg: dict, seed: int) -> Monitor:
    env = F16Random3WPEnv(config_dict=cfg)
    env = NaNSafeDemoWrapper(env)
    env.reset(seed=seed)
    return Monitor(env, str(MONITOR_PATH))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_RANDOM_3WP_STAGE01_CONFIG)
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_f16_nav_rl_config(args.config)
    train_cfg = get_training_params(cfg)
    warm_cfg = get_warm_start_params(cfg)
    warm_path = ROOT / warm_cfg.get("model_path", str(WARM_START))
    if not warm_path.exists():
        print(f"Missing warm-start: {warm_path}")
        return 1

    timesteps = int(args.timesteps or train_cfg.get("total_timesteps", 75000))
    eval_freq = int(train_cfg.get("eval_freq", 10000))
    seed = int(train_cfg.get("seed", 7401))

    if MONITOR_PATH.exists():
        MONITOR_PATH.unlink()

    vec_env = DummyVecEnv([lambda: make_env(cfg, seed)])
    model = PPO.load(str(warm_path), env=vec_env)

    episode_cb = EpisodeStatsCallback()
    eval_cb = Random3WPEvalCallback(cfg, eval_freq, BEST_MODEL)
    print(f"=== F-16 Random 3WP PPO Train ({timesteps} steps) ===")
    model.learn(
        total_timesteps=timesteps,
        callback=[episode_cb, eval_cb],
        reset_num_timesteps=False,
    )

    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(FINAL_MODEL))
    vec_env.close()

    if episode_cb.episode_rewards:
        REWARD_PLOT.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(episode_cb.episode_rewards, alpha=0.4)
        fig.savefig(REWARD_PLOT, dpi=120)
        plt.close(fig)
    if eval_cb.eval_points:
        EVAL_PLOT.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot([p["timestep"] for p in eval_cb.eval_points], [p["mean_captured"] for p in eval_cb.eval_points], "o-")
        ax.set_title("Random 3WP Eval Captured")
        fig.savefig(EVAL_PLOT, dpi=120)
        plt.close(fig)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "warm_start_model_path": str(warm_path),
        "total_timesteps": timesteps,
        "seed": seed,
        "nan_aborts": episode_cb.nan_aborts,
        "best_model_path": str(BEST_MODEL) if BEST_MODEL.exists() else None,
        "final_model_path": str(FINAL_MODEL),
        "eval_points": eval_cb.eval_points,
        "verdict": "F16_RANDOM_3WP_TRAIN_OK",
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
