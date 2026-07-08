"""F-16 nav RL env checker and random rollout smoke."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import F16NavRLEnv  # noqa: E402

OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_env_check_summary.json"
OUT_CSV = ROOT / "outputs" / "logs" / "f16_nav_rl_random_rollout.csv"
PLOT_2D = ROOT / "outputs" / "plots" / "f16_nav_rl_random_rollout_trajectory_2d.png"
PLOT_SA = ROOT / "outputs" / "plots" / "f16_nav_rl_random_rollout_speed_altitude.png"

ROLLOUT_SCENES = ["long_wp_east", "long_wp_north", "three_wp_north"]
ROLLOUT_STEPS = 200


def main() -> int:
    env = F16NavRLEnv()
    checker_ok = True
    checker_error = None
    try:
        check_env(env, warn=True)
    except Exception as exc:
        checker_ok = False
        checker_error = str(exc)

    obs, info = env.reset(seed=42, options={"scenario": "long_wp_east", "heading_deg": 90.0})
    obs_ok = (
        obs.shape == env.observation_space.shape
        and np.all(np.isfinite(obs))
        and obs.dtype == np.float32
    )

    rows: list[dict] = []
    nan_found = False
    unsafe_count = 0
    rollout_ok = True

    for scene in ROLLOUT_SCENES:
        obs, info = env.reset(seed=1, options={"scenario": scene, "heading_deg": 90.0})
        for step in range(1, ROLLOUT_STEPS + 1):
            action = env.action_space.sample()
            try:
                obs, reward, terminated, truncated, info = env.step(action)
            except Exception as exc:
                rollout_ok = False
                print(f"  rollout error {scene} step {step}: {exc}")
                break
            if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                nan_found = True
            if info.get("unsafe"):
                unsafe_count += 1
            rows.append({
                "scenario": scene,
                "step": step,
                "reward": reward,
                "unsafe": int(info.get("unsafe", False)),
                "captured_count": info.get("captured_count"),
                "distance_m": info.get("distance_to_active_wp_m"),
                "altitude_ft": info.get("altitude_ft"),
                "speed_kts": info.get("speed_kts"),
                "roll_deg": info.get("roll_deg"),
            })
            if terminated or truncated:
                break
        print(f"  rollout {scene}: steps={step} captured={info.get('captured_count')}")

    env.close()

    passed = checker_ok and obs_ok and not nan_found and rollout_ok
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": "PASS" if passed else "FAIL",
        "env_checker_pass": checker_ok,
        "env_checker_error": checker_error,
        "observation_shape": list(env.observation_space.shape),
        "action_shape": list(env.action_space.shape),
        "observation_finite": obs_ok,
        "nan_found": nan_found,
        "rollout_ok": rollout_ok,
        "unsafe_count_in_rollout": unsafe_count,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    if rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Plots from last scene trace if available
    env2 = F16NavRLEnv()
    env2.reset(seed=0, options={"scenario": "long_wp_north", "heading_deg": 90.0})
    trace_x, trace_y, trace_t, trace_speed, trace_alt = [], [], [], [], []
    for step in range(ROLLOUT_STEPS):
        _, _, term, trunc, info = env2.step(env2.action_space.sample())
        if env2.trace:
            r = env2.trace[-1]
            trace_x.append(r.get("x_m", 0))
            trace_y.append(r.get("y_m", 0))
            trace_t.append(r.get("sim_time_sec", step))
            trace_speed.append(r.get("speed_kts", 0))
            trace_alt.append(r.get("altitude_ft", 0))
        if term or trunc:
            break
    env2.close()

    PLOT_2D.parent.mkdir(parents=True, exist_ok=True)
    if trace_x:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(trace_x, trace_y)
        ax.set_title("F-16 Nav RL Random Rollout (long_wp_north)")
        ax.axis("equal")
        fig.savefig(PLOT_2D, dpi=120)
        plt.close(fig)

        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.plot(trace_t, trace_speed, label="speed")
        ax2 = ax1.twinx()
        ax2.plot(trace_t, trace_alt, color="orange", label="alt")
        ax1.set_title("F-16 Nav RL Random Rollout Speed/Altitude")
        fig.savefig(PLOT_SA, dpi=120)
        plt.close(fig)

    print("=== F-16 Nav RL Env Check ===")
    print(f"Verdict: {summary['verdict']}")
    print(f"Obs shape: {summary['observation_shape']}, Action shape: {summary['action_shape']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
