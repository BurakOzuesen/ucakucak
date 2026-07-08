"""Stage01 short PPO training for F-16 nav RL env."""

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
from f16_nav_rl_config import DEFAULT_STAGE01_CONFIG, get_training_params, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

BEST_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"
FINAL_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_final_agent.zip"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_train_summary.json"
MONITOR_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_training_monitor.csv"
REWARD_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_training_reward.png"
EVAL_CAPTURED_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_eval_captured.png"

EVAL_SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]


def make_env(cfg: dict[str, Any], seed: int) -> Monitor:
    env = F16NavRLEnv(config_dict=cfg)
    env = NaNSafeDemoWrapper(env)
    env.reset(seed=seed)
    return Monitor(env, str(MONITOR_PATH))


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
        if infos and len(infos) > 0 and infos[0].get("nan_abort"):
            self.nan_aborts += 1
        if bool(dones[0]):
            self.episode_rewards.append(self._cur_reward)
            cap = 0
            if infos and len(infos) > 0:
                cap = int(infos[0].get("captured_count", 0))
            self.episode_captured.append(cap)
            self._cur_reward = 0.0
        return True


class EvalCaptureCallback(BaseCallback):
    """Periodic eval: 4 scenarios x 2 episodes, save best by mean captured."""

    def __init__(
        self,
        cfg: dict[str, Any],
        eval_freq: int,
        best_path: Path,
        episodes_per_scene: int = 2,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.eval_freq = eval_freq
        self.best_path = best_path
        self.episodes_per_scene = episodes_per_scene
        self.eval_points: list[dict[str, Any]] = []
        self.best_mean_captured = -1.0

    def _evaluate(self) -> float:
        env = F16NavRLEnv(config_dict=self.cfg, fixed_heading_deg=90.0)
        captured: list[int] = []
        try:
            for scene in EVAL_SCENES:
                for ep in range(self.episodes_per_scene):
                    obs, _ = env.reset(seed=ep, options={"scenario": scene, "heading_deg": 90.0})
                    while True:
                        action, _ = self.model.predict(obs, deterministic=True)
                        obs, _, terminated, truncated, info = env.step(action)
                        if terminated or truncated:
                            captured.append(int(info.get("captured_count", 0)))
                            break
        finally:
            env.close()
        return float(np.mean(captured)) if captured else 0.0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True
        mean_cap = self._evaluate()
        self.eval_points.append({"timestep": self.num_timesteps, "mean_captured": mean_cap})
        print(f"  eval @ {self.num_timesteps}: mean_captured={mean_cap:.3f}")
        if mean_cap > self.best_mean_captured:
            self.best_mean_captured = mean_cap
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_path))
            print(f"  new best model saved (mean_captured={mean_cap:.3f})")
        return True


def plot_training_rewards(episode_rewards: list[float], out_path: Path) -> None:
    if not episode_rewards:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episode_rewards, alpha=0.4, label="episode reward")
    window = min(20, len(episode_rewards))
    if window > 1:
        kernel = np.ones(window) / window
        smoothed = np.convolve(episode_rewards, kernel, mode="valid")
        ax.plot(range(window - 1, len(episode_rewards)), smoothed, label=f"ma{window}")
    ax.set_xlabel("episode")
    ax.set_ylabel("reward")
    ax.set_title("F-16 Nav RL Stage01 Training Reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_eval_captured(eval_points: list[dict[str, Any]], out_path: Path) -> None:
    if not eval_points:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [p["timestep"] for p in eval_points]
    ys = [p["mean_captured"] for p in eval_points]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("mean captured (eval)")
    ax.set_title("F-16 Nav RL Stage01 Eval Captured Trend")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_STAGE01_CONFIG)
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_f16_nav_rl_config(args.config)
    train_cfg = get_training_params(cfg)
    timesteps = int(args.timesteps or train_cfg.get("total_timesteps", 25000))
    eval_freq = int(train_cfg.get("eval_freq", 5000))
    seed = int(train_cfg.get("seed", 7101))
    save_best = bool(train_cfg.get("save_best", True))

    MONITOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MONITOR_PATH.exists():
        MONITOR_PATH.unlink()

    vec_env = DummyVecEnv([lambda: make_env(cfg, seed)])

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        verbose=1,
        seed=seed,
    )

    episode_cb = EpisodeStatsCallback()
    callbacks: list[BaseCallback] = [episode_cb]
    if save_best:
        callbacks.append(EvalCaptureCallback(cfg, eval_freq, BEST_MODEL))

    print(f"=== F-16 Nav RL Stage01 PPO Train ({timesteps} steps) ===")
    model.learn(total_timesteps=timesteps, callback=callbacks)

    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(FINAL_MODEL))
    vec_env.close()

    plot_training_rewards(episode_cb.episode_rewards, REWARD_PLOT)
    if save_best and isinstance(callbacks[-1], EvalCaptureCallback):
        plot_eval_captured(callbacks[-1].eval_points, EVAL_CAPTURED_PLOT)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "total_timesteps": timesteps,
        "seed": seed,
        "eval_freq": eval_freq,
        "episodes_trained": len(episode_cb.episode_rewards),
        "mean_episode_reward": float(np.mean(episode_cb.episode_rewards)) if episode_cb.episode_rewards else 0.0,
        "mean_episode_captured": float(np.mean(episode_cb.episode_captured)) if episode_cb.episode_captured else 0.0,
        "nan_aborts": episode_cb.nan_aborts,
        "best_model_path": str(BEST_MODEL) if BEST_MODEL.exists() else None,
        "final_model_path": str(FINAL_MODEL),
        "monitor_csv": str(MONITOR_PATH),
        "verdict": "F16_NAV_RL_STAGE_01_TRAIN_OK",
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Best: {BEST_MODEL}")
    print(f"Final: {FINAL_MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
