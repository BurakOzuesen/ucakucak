"""Random residual baseline for F-16 nav RL env."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import F16NavRLEnv  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_nav_rl_random_residual.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_random_residual_summary.json"

EPISODES = 20


def main() -> int:
    env = F16NavRLEnv()
    rows: list[dict] = []

    for ep in range(EPISODES):
        obs, info = env.reset(seed=ep)
        total_reward = 0.0
        crash = False
        unsafe_steps = 0
        min_speed = 9999.0
        min_alt = 9999.0
        max_roll = 0.0
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if info.get("unsafe"):
                unsafe_steps += 1
            if info.get("terminated_reason") == "unsafe":
                crash = True
            min_speed = min(min_speed, info.get("speed_kts", 9999))
            min_alt = min(min_alt, info.get("altitude_ft", 9999))
            max_roll = max(max_roll, abs(info.get("roll_deg", 0)))
            if terminated or truncated:
                break
        rows.append({
            "episode": ep,
            "scenario": info.get("scenario"),
            "captured_count": info.get("captured_count", 0),
            "crash": crash,
            "unsafe_steps": unsafe_steps,
            "min_speed_kts": min_speed,
            "min_altitude_ft": min_alt,
            "max_abs_roll_deg": max_roll,
            "total_reward": total_reward,
        })
        print(f"  ep{ep} {info.get('scenario')}: captured={info.get('captured_count')} crash={crash}")

    env.close()

    crash_rate = sum(1 for r in rows if r["crash"]) / len(rows)
    unsafe_rate = sum(1 for r in rows if r["unsafe_steps"] > 0) / len(rows)
    rewards = [r["total_reward"] for r in rows]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": EPISODES,
        "mean_captured_count": float(np.mean([r["captured_count"] for r in rows])),
        "crash_rate": crash_rate,
        "unsafe_rate": unsafe_rate,
        "min_speed_kts": float(np.min([r["min_speed_kts"] for r in rows])),
        "min_altitude_ft": float(np.min([r["min_altitude_ft"] for r in rows])),
        "max_abs_roll_deg": float(np.max([r["max_abs_roll_deg"] for r in rows])),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "needs_action_limit_tuning": crash_rate > 0.5,
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== F-16 Nav RL Random Residual ===")
    print(f"Crash rate: {crash_rate:.2f}, Mean captured: {summary['mean_captured_count']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
