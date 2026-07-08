"""Robust Stage01 evaluation: 25 ep/scene, 100 ep/policy."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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

SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]
EPISODES_PER_SCENE = 25
HEADING = 90.0

BEST_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"
FINAL_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_final_agent.zip"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json"
POLICY_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_robust_policy_comparison.png"
SCENARIO_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_robust_per_scenario_capture.png"

POLICY_SEED_OFFSET = {
    "teacher": 0,
    "random": 1000,
    "ppo_best": 2000,
    "ppo_final": 3000,
}


def run_episode(env: F16NavRLEnv, policy_fn: Callable, seed: int, scene: str) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed, options={"scenario": scene, "heading_deg": HEADING})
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
    total_wp = len(env.waypoints)
    captured = int(info.get("captured_count", 0))
    return {
        "scenario": scene,
        "captured_count": captured,
        "total_waypoints": total_wp,
        "capture_ratio": captured / total_wp if total_wp else 0.0,
        "success_full_capture": captured >= total_wp,
        "crash": crash,
        "unsafe": unsafe_steps > 0,
        "total_reward": total_reward,
        "min_speed_kts": min_speed,
        "min_altitude_ft": min_alt,
        "max_abs_roll_deg": max_roll,
        "final_distance_to_active_wp_m": float(info.get("distance_to_active_wp_m", 0)),
        "terminated_reason": info.get("terminated_reason"),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [r["total_reward"] for r in rows]
    return {
        "episodes": len(rows),
        "mean_captured_count": float(np.mean([r["captured_count"] for r in rows])) if rows else 0.0,
        "capture_ratio": float(np.mean([r["capture_ratio"] for r in rows])) if rows else 0.0,
        "success_rate_full_capture": float(np.mean([r["success_full_capture"] for r in rows])) if rows else 0.0,
        "crash_rate": float(np.mean([r["crash"] for r in rows])) if rows else 0.0,
        "unsafe_rate": float(np.mean([r["unsafe"] for r in rows])) if rows else 0.0,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "reward_std": float(np.std(rewards)) if rewards else 0.0,
        "min_speed_kts": float(np.min([r["min_speed_kts"] for r in rows])) if rows else 0.0,
        "min_altitude_ft": float(np.min([r["min_altitude_ft"] for r in rows])) if rows else 0.0,
        "max_abs_roll_deg": float(np.max([r["max_abs_roll_deg"] for r in rows])) if rows else 0.0,
        "mean_final_distance_to_active_wp_m": float(
            np.mean([r["final_distance_to_active_wp_m"] for r in rows])
        )
        if rows
        else 0.0,
        "mean_total_waypoints": float(np.mean([r["total_waypoints"] for r in rows])) if rows else 0.0,
    }


def plot_policy_comparison(policy_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    policies = list(policy_metrics.keys())
    caps = [policy_metrics[p]["capture_ratio"] for p in policies]
    crashes = [policy_metrics[p]["crash_rate"] for p in policies]
    x = np.arange(len(policies))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, caps, width, label="capture_ratio")
    ax.bar(x + width / 2, crashes, width, label="crash_rate")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=15)
    ax.set_title("F-16 Nav RL Stage01 Robust Policy Comparison")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_per_scenario(per_scenario: dict[str, dict[str, dict[str, Any]]], out_path: Path) -> None:
    policies = ["teacher", "random", "ppo_best", "ppo_final"]
    x = np.arange(len(SCENES))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, pol in enumerate(policies):
        vals = [per_scenario.get(s, {}).get(pol, {}).get("capture_ratio", 0) for s in SCENES]
        ax.bar(x + (i - 1.5) * width, vals, width, label=pol)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES, rotation=15)
    ax.set_ylabel("capture_ratio")
    ax.set_title("F-16 Nav RL Stage01 Robust Per-Scenario Capture")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def evaluate_policy(
    name: str,
    cfg: dict[str, Any],
    policy_fn: Callable,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = F16NavRLEnv(config_dict=cfg, fixed_heading_deg=HEADING)
    rows: list[dict[str, Any]] = []
    base_seed = POLICY_SEED_OFFSET.get(name, 0)
    try:
        for scene_idx, scene in enumerate(SCENES):
            for ep in range(EPISODES_PER_SCENE):
                seed = base_seed + scene_idx * EPISODES_PER_SCENE + ep
                row = run_episode(env, policy_fn, seed, scene)
                row["policy"] = name
                row["episode"] = ep
                rows.append(row)
                if ep % 5 == 0:
                    print(f"  {name} {scene} ep{ep}: {row['captured_count']}/{row['total_waypoints']}")
    finally:
        env.close()
    return rows, aggregate(rows)


def main() -> int:
    cfg = load_f16_nav_rl_config(DEFAULT_STAGE01_CONFIG)
    policy_metrics: dict[str, dict[str, Any]] = {}
    per_scenario: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in SCENES}

    def teacher_fn(obs, env):
        return np.zeros(3, dtype=np.float32)

    def random_fn(obs, env):
        return env.action_space.sample()

    ppo_best_model = PPO.load(str(BEST_MODEL)) if BEST_MODEL.exists() else None
    ppo_final_model = PPO.load(str(FINAL_MODEL)) if FINAL_MODEL.exists() else None

    def ppo_best_fn(obs, env):
        action, _ = ppo_best_model.predict(obs, deterministic=True)
        return action

    def ppo_final_fn(obs, env):
        action, _ = ppo_final_model.predict(obs, deterministic=True)
        return action

    policies: list[tuple[str, Callable | None]] = [
        ("teacher", teacher_fn),
        ("random", random_fn),
        ("ppo_best", ppo_best_fn if ppo_best_model else None),
        ("ppo_final", ppo_final_fn if ppo_final_model else None),
    ]

    print("=== F-16 Nav RL Stage01 Robust Evaluation (100 ep/policy) ===")
    for name, fn in policies:
        if fn is None:
            continue
        rows, metrics = evaluate_policy(name, cfg, fn)
        policy_metrics[name] = metrics
        csv_path = ROOT / "outputs" / "logs" / f"f16_nav_rl_stage_01_robust_eval_{name}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        for scene in SCENES:
            scene_rows = [r for r in rows if r["scenario"] == scene]
            per_scenario[scene][name] = aggregate(scene_rows)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes_per_policy": len(SCENES) * EPISODES_PER_SCENE,
        "policies": policy_metrics,
        "per_scenario": per_scenario,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    plot_policy_comparison(policy_metrics, POLICY_PLOT)
    plot_per_scenario(per_scenario, SCENARIO_PLOT)

    for name, m in policy_metrics.items():
        print(f"  {name}: capture_ratio={m['capture_ratio']:.3f} crash_rate={m['crash_rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
