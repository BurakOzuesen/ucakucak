"""Reward and action diagnosis for Stage01 best PPO."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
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

from f16_nav_rl_config import DEFAULT_STAGE01_CONFIG, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

BEST_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json"
ACTION_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_action_distribution.png"
REWARD_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_reward_terms.png"
EPISODES = 20


def main() -> int:
    if not BEST_MODEL.exists():
        print(f"Missing best model: {BEST_MODEL}")
        return 1

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE01_CONFIG)
    model = PPO.load(str(BEST_MODEL))
    env = F16NavRLEnv(config_dict=cfg)

    actions: list[list[float]] = []
    saturated = 0
    total_steps = 0
    bank_deltas: list[float] = []
    unsafe_penalty_steps = 0
    reward_term_sums: dict[str, list[float]] = defaultdict(list)

    try:
        for ep in range(EPISODES):
            obs, _ = env.reset(seed=ep)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32).reshape(3)
                actions.append(action.tolist())
                if np.any(np.abs(action) > 0.95):
                    saturated += 1
                total_steps += 1

                obs, reward, terminated, truncated, info = env.step(action)
                teacher_bank = float(info.get("teacher_target_bank_deg") or 0)
                applied_bank = float(info.get("applied_target_bank_deg") or 0)
                bank_deltas.append(applied_bank - teacher_bank)

                terms = info.get("reward_terms") or {}
                for k, v in terms.items():
                    reward_term_sums[k].append(float(v))
                if float(terms.get("unsafe_penalty", 0)) != 0:
                    unsafe_penalty_steps += 1

                if terminated or truncated:
                    break
    finally:
        env.close()

    actions_arr = np.array(actions) if actions else np.zeros((0, 3))
    term_stats = {
        k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
        for k, v in reward_term_sums.items()
    }

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": EPISODES,
        "total_steps": total_steps,
        "action_mean": actions_arr.mean(axis=0).tolist() if len(actions_arr) else [0, 0, 0],
        "action_std": actions_arr.std(axis=0).tolist() if len(actions_arr) else [0, 0, 0],
        "saturation_rate": saturated / total_steps if total_steps else 0.0,
        "bank_delta_mean": float(np.mean(bank_deltas)) if bank_deltas else 0.0,
        "bank_delta_std": float(np.std(bank_deltas)) if bank_deltas else 0.0,
        "unsafe_penalty_frequency": unsafe_penalty_steps / total_steps if total_steps else 0.0,
        "reward_terms": term_stats,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    if len(actions_arr):
        ACTION_PLOT.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        labels = ["bank", "pitch", "speed"]
        for i, ax in enumerate(axes):
            ax.hist(actions_arr[:, i], bins=30, alpha=0.8)
            ax.set_title(labels[i])
        fig.suptitle("F-16 Nav RL Stage01 Action Distribution")
        fig.tight_layout()
        fig.savefig(ACTION_PLOT, dpi=120)
        plt.close(fig)

    if term_stats:
        REWARD_PLOT.parent.mkdir(parents=True, exist_ok=True)
        keys = list(term_stats.keys())
        means = [term_stats[k]["mean"] for k in keys]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(keys, means)
        ax.set_title("F-16 Nav RL Stage01 Reward Terms (mean)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(REWARD_PLOT, dpi=120)
        plt.close(fig)

    print("=== F-16 Nav RL Stage01 Reward/Action Diagnosis ===")
    print(f"Saturation rate: {summary['saturation_rate']:.3f}")
    print(f"Unsafe penalty freq: {summary['unsafe_penalty_frequency']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
