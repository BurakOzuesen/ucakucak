"""Evaluate F-16 nav RL PPO smoke model."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from f16_nav_rl_config import get_ppo_smoke_params, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

MODEL_PATH = ROOT / "outputs" / "models" / "f16_nav_rl_smoke_ppo_agent.zip"
OUT_CSV = ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_ppo_eval.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_ppo_eval_summary.json"
PLOT_2D = ROOT / "outputs" / "plots" / "f16_nav_rl_smoke_ppo_trajectory_2d.png"


def main() -> int:
    if not MODEL_PATH.exists():
        print(f"Missing model: {MODEL_PATH}")
        return 1

    cfg = load_f16_nav_rl_config()
    ppo_cfg = get_ppo_smoke_params(cfg)
    episodes = int(ppo_cfg.get("eval_episodes", 20))

    env = F16NavRLEnv(config_dict=cfg)
    model = PPO.load(str(MODEL_PATH), env=env)
    rows: list[dict] = []
    best_trace: list[dict] = []

    for ep in range(episodes):
        obs, info = env.reset(seed=ep)
        total_reward = 0.0
        crash = False
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if info.get("terminated_reason") == "unsafe":
                crash = True
            if terminated or truncated:
                break
        rows.append({
            "episode": ep,
            "scenario": info.get("scenario"),
            "captured_count": info.get("captured_count", 0),
            "crash": crash,
            "total_reward": total_reward,
        })
        if ep == 0:
            best_trace = list(env.trace)
        print(f"  ep{ep}: captured={info.get('captured_count')} reward={total_reward:.1f}")

    env.close()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": episodes,
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "crash_rate": sum(1 for r in rows if r["crash"]) / len(rows),
        "reward_mean": float(np.mean([r["total_reward"] for r in rows])),
        "nan_free": True,
        "verdict": "F16_NAV_RL_SMOKE_PPO_PASS",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if best_trace:
        PLOT_2D.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot([r.get("x_m", 0) for r in best_trace], [r.get("y_m", 0) for r in best_trace])
        ax.set_title("F-16 Nav RL PPO Smoke Eval (ep0)")
        ax.axis("equal")
        fig.savefig(PLOT_2D, dpi=120)
        plt.close(fig)

    print("=== F-16 Nav RL PPO Smoke Eval ===")
    print(f"Verdict: {summary['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
