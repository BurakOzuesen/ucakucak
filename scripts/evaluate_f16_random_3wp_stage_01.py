"""Evaluate random 3WP stage01 policies and select best model."""

from __future__ import annotations

import csv
import json
import shutil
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

from f16_nav_rl_config import DEFAULT_RANDOM_3WP_STAGE01_CONFIG, load_f16_nav_rl_config  # noqa: E402
from f16_random_3wp_eval_utils import aggregate, run_episode, turn_angle_bin  # noqa: E402
from rl_benchmark_env import F16Random3WPEnv  # noqa: E402

WARM_START = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_selected_agent.zip"
PPO_BEST = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_best_agent.zip"
PPO_FINAL = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_final_agent.zip"
SELECTED_OUT = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_selected_agent.zip"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_eval_summary.json"
SELECTED_JSON = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_selected_model_summary.json"
POLICY_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_stage_01_policy_comparison.png"
SUCCESS_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_stage_01_success_rates.png"
TURN_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_stage_01_turn_angle_vs_capture.png"
EPISODES = 100


def evaluate_policy(name: str, cfg: dict, policy_fn: Callable, episodes: int) -> tuple[list[dict], dict]:
    env = F16Random3WPEnv(config_dict=cfg)
    rows: list[dict] = []
    try:
        for ep in range(episodes):
            row = run_episode(env, policy_fn, seed=ep + 5000, curriculum="easy")
            row["policy"] = name
            row["episode"] = ep
            rows.append(row)
            if ep % 20 == 0:
                print(f"  {name} ep{ep}: {row['captured_count']}/3")
    finally:
        env.close()
    return rows, aggregate(rows)


def select_ppo_model(
    policies: dict[str, dict],
    rows_by_policy: dict[str, list[dict]],
) -> tuple[str, str]:
    candidates = ["ppo_best", "ppo_final"]
    eligible = [c for c in candidates if c in policies and policies[c].get("crash_rate", 1) == 0]
    if not eligible:
        return "warm_start", str(WARM_START)

    def score(name: str) -> tuple:
        m = policies[name]
        rows = rows_by_policy.get(name, [])
        s2 = m.get("success_rate_2plus", 0)
        return (-m.get("mean_captured_count", 0), -s2, m.get("mean_final_distance", 1e9))

    winner = sorted(eligible, key=score)[0]
    path = str(PPO_BEST if winner == "ppo_best" else PPO_FINAL)
    return winner, path


def compute_verdict(selected: dict, warm: dict, teacher: dict, random_m: dict, name: str) -> str:
    if selected.get("crash_rate", 0) > 0:
        return "F16_RANDOM_3WP_NEEDS_REWARD_TUNING"
    if random_m.get("crash_rate", 0) > 0.5:
        return "F16_RANDOM_3WP_NEEDS_TEACHER_TUNING"
    t_cap = teacher.get("mean_captured_count", 0)
    w_cap = warm.get("mean_captured_count", 0)
    s_cap = selected.get("mean_captured_count", 0)
    if s_cap < w_cap or s_cap < t_cap - 0.1:
        return "F16_RANDOM_3WP_NEEDS_REWARD_TUNING"
    if (
        s_cap > t_cap
        and selected.get("success_rate_2plus", 0) >= 0.5
        and selected.get("success_rate_3of3", 0) > 0.1
        and selected.get("crash_rate", 0) == 0
    ):
        return "F16_RANDOM_3WP_TRAINING_STRONG_PASS"
    if selected.get("success_rate_2plus", 0) > 0 and selected.get("crash_rate", 0) == 0:
        return "F16_RANDOM_3WP_TRAINING_PASS"
    return "F16_RANDOM_3WP_NEEDS_REWARD_TUNING"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args()
    episodes = args.episodes

    cfg = load_f16_nav_rl_config(DEFAULT_RANDOM_3WP_STAGE01_CONFIG)
    policies: dict[str, dict] = {}
    rows_by_policy: dict[str, list] = {}
    turn_capture: dict[str, list] = {}

    def teacher_fn(obs, env):
        return np.zeros(3, dtype=np.float32)

    def random_fn(obs, env):
        return env.action_space.sample()

    models = {
        "warm_start": PPO.load(str(WARM_START)) if WARM_START.exists() else None,
        "ppo_best": PPO.load(str(PPO_BEST)) if PPO_BEST.exists() else None,
        "ppo_final": PPO.load(str(PPO_FINAL)) if PPO_FINAL.exists() else None,
    }

    def make_ppo_fn(m: PPO):
        def fn(obs, env):
            action, _ = m.predict(obs, deterministic=True)
            return action
        return fn

    policy_list: list[tuple[str, Callable | None]] = [
        ("teacher", teacher_fn),
        ("random", random_fn),
        ("warm_start", make_ppo_fn(models["warm_start"]) if models["warm_start"] else None),
        ("ppo_best", make_ppo_fn(models["ppo_best"]) if models["ppo_best"] else None),
        ("ppo_final", make_ppo_fn(models["ppo_final"]) if models["ppo_final"] else None),
    ]

    print("=== F-16 Random 3WP Stage01 Eval ===")
    for name, fn in policy_list:
        if fn is None:
            continue
        rows, metrics = evaluate_policy(name, cfg, fn, episodes)
        rows_by_policy[name] = rows
        policies[name] = metrics
        csv_path = ROOT / "outputs" / "logs" / f"f16_random_3wp_stage_01_eval_{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0].keys() if k not in ("trace", "waypoints")])
            writer.writeheader()
            for r in rows:
                writer.writerow({k: v for k, v in r.items() if k not in ("trace", "waypoints")})
        if name in ("ppo_best", "ppo_final", "warm_start"):
            for r in rows:
                turns = r.get("turn_angles_deg") or [0, 0]
                turn_capture.setdefault(name, []).append(
                    (float(np.mean([abs(t) for t in turns])), r["captured_count"])
                )

    selected_name, selected_path = select_ppo_model(policies, rows_by_policy)
    if selected_name in ("ppo_best", "ppo_final"):
        SELECTED_OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected_path, SELECTED_OUT)
    elif WARM_START.exists():
        shutil.copy2(WARM_START, SELECTED_OUT)
        selected_name = "warm_start"
        selected_path = str(WARM_START)

    selected_metrics = policies.get(selected_name, policies.get("warm_start", {}))
    verdict = compute_verdict(
        selected_metrics,
        policies.get("warm_start", {}),
        policies.get("teacher", {}),
        policies.get("random", {}),
        selected_name,
    )
    if verdict in ("F16_RANDOM_3WP_TRAINING_PASS", "F16_RANDOM_3WP_TRAINING_STRONG_PASS"):
        verdict = "F16_RANDOM_3WP_GIF_READY"

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": episodes,
        "policies": policies,
        "selected": selected_name,
        "selected_model_path": str(SELECTED_OUT),
        "verdict": verdict,
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    sel_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selected": selected_name,
        "source_path": selected_path,
        "selected_model_path": str(SELECTED_OUT),
        "metrics": selected_metrics,
        "verdict": verdict,
    }
    with SELECTED_JSON.open("w", encoding="utf-8") as handle:
        json.dump(sel_summary, handle, indent=2)

    POLICY_PLOT.parent.mkdir(parents=True, exist_ok=True)
    names = list(policies.keys())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, [policies[n]["mean_captured_count"] for n in names])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20)
    ax.set_title("Random 3WP Policy Comparison")
    fig.savefig(POLICY_PLOT, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for n in names:
        ax.bar(n, policies[n].get("success_rate_2plus", 0), alpha=0.6, label=f"{n} 2+")
    ax.set_title("Success Rates")
    fig.savefig(SUCCESS_PLOT, dpi=120)
    plt.close(fig)

    ppo_rows = rows_by_policy.get(selected_name, [])
    if ppo_rows:
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = [float(np.mean([abs(t) for t in (r.get("turn_angles_deg") or [0, 0])])) for r in ppo_rows]
        ys = [r["captured_count"] for r in ppo_rows]
        ax.scatter(xs, ys, alpha=0.5)
        ax.set_xlabel("mean |turn|")
        ax.set_ylabel("captured")
        fig.savefig(TURN_PLOT, dpi=120)
        plt.close(fig)

    print(f"Selected: {selected_name} | Verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
