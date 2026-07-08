"""Shared helpers for random 3WP F-16 evaluation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from rl_benchmark_env import F16Random3WPEnv


def run_episode(
    env: F16Random3WPEnv,
    policy_fn: Callable,
    seed: int,
    curriculum: str = "easy",
    mission_seed: int | None = None,
) -> dict[str, Any]:
    reset_opts: dict[str, Any] = {"curriculum": curriculum}
    if mission_seed is not None:
        reset_opts["mission_seed"] = mission_seed
    obs, info = env.reset(seed=seed, options=reset_opts)
    total_reward = 0.0
    crash = False
    unsafe_steps = 0
    min_speed = 9999.0
    min_alt = 9999.0
    max_roll = 0.0
    while True:
        action = policy_fn(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if info.get("unsafe"):
            unsafe_steps += 1
        if info.get("terminated_reason") == "unsafe":
            crash = True
        min_speed = min(min_speed, float(info.get("speed_kts", 9999)))
        min_alt = min(min_alt, float(info.get("altitude_ft", 9999)))
        max_roll = max(max_roll, abs(float(info.get("roll_deg", 0))))
        if terminated or truncated:
            break
    captured = int(info.get("captured_count", 0))
    total_wp = len(env.waypoints)
    return {
        "seed": seed,
        "mission_seed": info.get("mission_seed"),
        "curriculum": curriculum,
        "captured_count": captured,
        "total_waypoints": total_wp,
        "capture_ratio": captured / total_wp if total_wp else 0.0,
        "success_3of3": captured >= total_wp,
        "success_2plus": captured >= 2,
        "crash": crash,
        "unsafe": unsafe_steps > 0,
        "total_reward": total_reward,
        "min_speed_kts": min_speed,
        "min_altitude_ft": min_alt,
        "max_abs_roll_deg": max_roll,
        "final_distance_m": float(info.get("distance_to_active_wp_m", 0)),
        "path_turn_score": float(info.get("path_turn_score") or 0),
        "turn_angles_deg": info.get("turn_angles_deg"),
        "terminated_reason": info.get("terminated_reason"),
        "trace": list(env.trace),
        "waypoints": info.get("waypoints"),
        "capture_radius_m": info.get("capture_radius_m"),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    rewards = [r["total_reward"] for r in rows]
    return {
        "episodes": len(rows),
        "mean_captured_count": float(np.mean([r["captured_count"] for r in rows])),
        "capture_ratio": float(np.mean([r["capture_ratio"] for r in rows])),
        "success_rate_3of3": float(np.mean([r["success_3of3"] for r in rows])),
        "success_rate_2plus": float(np.mean([r["success_2plus"] for r in rows])),
        "crash_rate": float(np.mean([r["crash"] for r in rows])),
        "unsafe_rate": float(np.mean([r["unsafe"] for r in rows])),
        "mean_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "min_speed_kts": float(np.min([r["min_speed_kts"] for r in rows])),
        "min_altitude_ft": float(np.min([r["min_altitude_ft"] for r in rows])),
        "max_abs_roll_deg": float(np.max([r["max_abs_roll_deg"] for r in rows])),
        "mean_final_distance": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_path_turn_score": float(np.mean([r["path_turn_score"] for r in rows])),
    }


def turn_angle_bin(mean_turn: float) -> str:
    if mean_turn < 50:
        return "low"
    if mean_turn < 90:
        return "mid"
    return "high"
