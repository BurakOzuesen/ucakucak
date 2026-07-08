"""Stage02 evaluation: teacher, random, stage01 selected, stage02 best/final."""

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

from f16_nav_rl_config import DEFAULT_STAGE02_CONFIG, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]
EPISODES_PER_SCENE = 25
HEADING = 90.0
UNSAFE_THRESHOLD = 0.05

STAGE01_SELECTED = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_selected_agent.zip"
STAGE02_BEST = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_best_agent.zip"
STAGE02_FINAL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_final_agent.zip"
STAGE01_ROBUST = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_eval_summary.json"
POLICY_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_02_policy_comparison.png"
SCENARIO_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_02_per_scenario_capture.png"

POLICY_SEED_OFFSET = {
    "teacher": 0,
    "random": 1000,
    "stage01_selected": 2000,
    "stage02_best": 3000,
    "stage02_final": 4000,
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
        "full_success_rate": float(captured >= total_wp),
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
        "full_success_rate": float(np.mean([r["success_full_capture"] for r in rows])) if rows else 0.0,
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


def load_stage01_baseline() -> dict[str, Any]:
    if not STAGE01_ROBUST.exists():
        return {}
    with STAGE01_ROBUST.open(encoding="utf-8") as handle:
        data = json.load(handle)
    ppo_final = data.get("policies", {}).get("ppo_final", {})
    north = data.get("per_scenario", {}).get("three_wp_north", {}).get("ppo_final", {})
    return {
        "source": "f16_nav_rl_stage_01_robust_eval_summary.json",
        "policy": "ppo_final_as_stage01_selected",
        "mean_captured_count": ppo_final.get("mean_captured_count", 1.5),
        "capture_ratio": ppo_final.get("capture_ratio", 0.833),
        "three_wp_north_capture_ratio": north.get("capture_ratio", 0.667),
        "three_wp_north_mean_captured": north.get("mean_captured_count", 2.0),
        "crash_rate": ppo_final.get("crash_rate", 0.0),
        "unsafe_rate": ppo_final.get("unsafe_rate", 0.0),
    }


def compute_pass_gates(
    policies: dict[str, Any],
    per_scenario: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    s01 = policies.get("stage01_selected", {})
    s02_best = policies.get("stage02_best", {})
    s02_final = policies.get("stage02_final", {})
    stage02_candidates = [s02_best, s02_final]

    best_stage02 = max(
        stage02_candidates,
        key=lambda m: m.get("mean_captured_count", 0),
        default={},
    )
    baseline_cap = baseline.get("mean_captured_count", s01.get("mean_captured_count", 1.5))
    baseline_north = baseline.get(
        "three_wp_north_mean_captured",
        per_scenario.get("three_wp_north", {}).get("stage01_selected", {}).get("mean_captured_count", 2.0),
    )
    north_best = per_scenario.get("three_wp_north", {}).get("stage02_best", {})
    north_final = per_scenario.get("three_wp_north", {}).get("stage02_final", {})

    return {
        "stage01_baseline_mean_captured": baseline_cap,
        "stage01_baseline_three_wp_north": baseline_north,
        "best_stage02_policy": "stage02_final"
        if s02_final.get("mean_captured_count", 0) >= s02_best.get("mean_captured_count", 0)
        else "stage02_best",
        "stage02_improves_mean_captured": best_stage02.get("mean_captured_count", 0) >= baseline_cap,
        "stage02_improves_three_wp_north": max(
            north_best.get("mean_captured_count", 0),
            north_final.get("mean_captured_count", 0),
        )
        >= baseline_north,
        "all_stage02_crash_free": all(m.get("crash_rate", 1) == 0 for m in stage02_candidates if m),
        "unsafe_acceptable": all(m.get("unsafe_rate", 1) <= UNSAFE_THRESHOLD for m in stage02_candidates if m),
    }


def plot_policy_comparison(policy_metrics: dict[str, dict[str, Any]], out_path: Path) -> None:
    policies = list(policy_metrics.keys())
    caps = [policy_metrics[p]["capture_ratio"] for p in policies]
    crashes = [policy_metrics[p]["crash_rate"] for p in policies]
    x = np.arange(len(policies))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, caps, width, label="capture_ratio")
    ax.bar(x + width / 2, crashes, width, label="crash_rate")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=20)
    ax.set_title("F-16 Nav RL Stage02 Policy Comparison")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_per_scenario(per_scenario: dict[str, dict[str, dict[str, Any]]], out_path: Path) -> None:
    policies = ["teacher", "random", "stage01_selected", "stage02_best", "stage02_final"]
    x = np.arange(len(SCENES))
    width = 0.15
    fig, ax = plt.subplots(figsize=(14, 5))
    for i, pol in enumerate(policies):
        vals = [per_scenario.get(s, {}).get(pol, {}).get("capture_ratio", 0) for s in SCENES]
        ax.bar(x + (i - 2) * width, vals, width, label=pol)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENES, rotation=15)
    ax.set_ylabel("capture_ratio")
    ax.set_title("F-16 Nav RL Stage02 Per-Scenario Capture")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def evaluate_policy(name: str, cfg: dict[str, Any], policy_fn: Callable) -> tuple[list[dict], dict]:
    env = F16NavRLEnv(config_dict=cfg, fixed_heading_deg=HEADING)
    rows: list[dict] = []
    base_seed = POLICY_SEED_OFFSET.get(name, 0)
    try:
        for scene_idx, scene in enumerate(SCENES):
            for ep in range(EPISODES_PER_SCENE):
                seed = base_seed + scene_idx * EPISODES_PER_SCENE + ep
                row = run_episode(env, policy_fn, seed, scene)
                row["policy"] = name
                row["episode"] = ep
                rows.append(row)
                if ep % 10 == 0:
                    print(f"  {name} {scene} ep{ep}: {row['captured_count']}/{row['total_waypoints']}")
    finally:
        env.close()
    return rows, aggregate(rows)


def main() -> int:
    cfg = load_f16_nav_rl_config(DEFAULT_STAGE02_CONFIG)
    policy_metrics: dict[str, dict[str, Any]] = {}
    per_scenario: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in SCENES}
    baseline = load_stage01_baseline()

    def teacher_fn(obs, env):
        return np.zeros(3, dtype=np.float32)

    def random_fn(obs, env):
        return env.action_space.sample()

    models: dict[str, PPO | None] = {
        "stage01_selected": PPO.load(str(STAGE01_SELECTED)) if STAGE01_SELECTED.exists() else None,
        "stage02_best": PPO.load(str(STAGE02_BEST)) if STAGE02_BEST.exists() else None,
        "stage02_final": PPO.load(str(STAGE02_FINAL)) if STAGE02_FINAL.exists() else None,
    }

    def make_ppo_fn(m: PPO):
        def fn(obs, env):
            action, _ = m.predict(obs, deterministic=True)
            return action
        return fn

    policies: list[tuple[str, Callable | None]] = [
        ("teacher", teacher_fn),
        ("random", random_fn),
        ("stage01_selected", make_ppo_fn(models["stage01_selected"]) if models["stage01_selected"] else None),
        ("stage02_best", make_ppo_fn(models["stage02_best"]) if models["stage02_best"] else None),
        ("stage02_final", make_ppo_fn(models["stage02_final"]) if models["stage02_final"] else None),
    ]

    print("=== F-16 Nav RL Stage02 Evaluation (100 ep/policy) ===")
    for name, fn in policies:
        if fn is None:
            continue
        rows, metrics = evaluate_policy(name, cfg, fn)
        policy_metrics[name] = metrics
        csv_path = ROOT / "outputs" / "logs" / f"f16_nav_rl_stage_02_eval_{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        for scene in SCENES:
            scene_rows = [r for r in rows if r["scenario"] == scene]
            per_scenario[scene][name] = aggregate(scene_rows)

    pass_gates = compute_pass_gates(policy_metrics, per_scenario, baseline)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes_per_policy": len(SCENES) * EPISODES_PER_SCENE,
        "stage01_baseline": baseline,
        "policies": policy_metrics,
        "per_scenario": per_scenario,
        "pass_gates": pass_gates,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    plot_policy_comparison(policy_metrics, POLICY_PLOT)
    plot_per_scenario(per_scenario, SCENARIO_PLOT)

    for name, m in policy_metrics.items():
        print(f"  {name}: capture_ratio={m['capture_ratio']:.3f} mean_cap={m['mean_captured_count']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
