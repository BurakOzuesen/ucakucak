"""Teacher gate for F-16 random nonlinear 3WP missions."""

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

from f16_nav_rl_config import DEFAULT_RANDOM_3WP_GATE_CONFIG, load_f16_nav_rl_config  # noqa: E402
from f16_random_3wp_eval_utils import aggregate, run_episode, turn_angle_bin  # noqa: E402
from rl_benchmark_env import F16Random3WPEnv  # noqa: E402

SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_random_3wp_teacher_gate_summary.json"
CAPTURE_HIST = ROOT / "outputs" / "plots" / "f16_random_3wp_teacher_gate_capture_hist.png"
TURN_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_teacher_gate_turn_angle_vs_capture.png"
EPISODES_EASY = 50


def compute_gate_verdict(teacher: dict[str, Any], random_m: dict[str, Any]) -> str:
    t_cap = teacher.get("mean_captured_count", 0)
    t_crash = teacher.get("crash_rate", 1)
    r_crash = random_m.get("crash_rate", 1)
    if t_crash > 0 or r_crash > 0.5:
        return "F16_RANDOM_3WP_TEACHER_GATE_FAIL"
    if t_cap >= 1.5 and t_crash == 0:
        return "F16_RANDOM_3WP_TEACHER_GATE_PASS"
    if t_cap >= 1.0 and t_crash == 0:
        return "F16_RANDOM_3WP_TEACHER_GATE_PARTIAL"
    return "F16_RANDOM_3WP_TEACHER_GATE_FAIL"


def evaluate_policy(name: str, cfg: dict, policy_fn: Callable, episodes: int) -> tuple[list[dict], dict]:
    env = F16Random3WPEnv(config_dict=cfg)
    rows: list[dict] = []
    try:
        for ep in range(episodes):
            row = run_episode(env, policy_fn, seed=ep, curriculum="easy")
            row["policy"] = name
            rows.append(row)
            if ep % 10 == 0:
                print(f"  {name} ep{ep}: captured={row['captured_count']}/3")
    finally:
        env.close()
    return rows, aggregate(rows)


def main() -> int:
    cfg = load_f16_nav_rl_config(DEFAULT_RANDOM_3WP_GATE_CONFIG)
    policies_metrics: dict[str, dict] = {}
    all_rows: dict[str, list] = {}

    def teacher_fn(obs, env):
        return np.zeros(3, dtype=np.float32)

    def random_fn(obs, env):
        return env.action_space.sample()

    print("=== F-16 Random 3WP Teacher Gate ===")
    for name, fn in [("teacher", teacher_fn), ("random", random_fn)]:
        rows, metrics = evaluate_policy(name, cfg, fn, EPISODES_EASY)
        all_rows[name] = rows
        policies_metrics[name] = metrics
        csv_path = ROOT / "outputs" / "logs" / f"f16_random_3wp_teacher_gate_{name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0].keys() if k != "trace"])
            writer.writeheader()
            for r in rows:
                writer.writerow({k: v for k, v in r.items() if k != "trace"})

    teacher_rows = all_rows["teacher"]
    turn_bins: dict[str, list] = {"low": [], "mid": [], "high": []}
    for r in teacher_rows:
        turns = r.get("turn_angles_deg") or [0, 0]
        mean_turn = float(np.mean([abs(t) for t in turns]))
        turn_bins[turn_angle_bin(mean_turn)].append(r["captured_count"])

    verdict = compute_gate_verdict(policies_metrics["teacher"], policies_metrics["random"])
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes_easy": EPISODES_EASY,
        "policies": policies_metrics,
        "per_turn_bin_teacher_capture_mean": {
            k: float(np.mean(v)) if v else 0.0 for k, v in turn_bins.items()
        },
        "verdict": verdict,
        "ppo_training_allowed": verdict in (
            "F16_RANDOM_3WP_TEACHER_GATE_PASS",
            "F16_RANDOM_3WP_TEACHER_GATE_PARTIAL",
        ),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    CAPTURE_HIST.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist([r["captured_count"] for r in teacher_rows], bins=[-0.5, 0.5, 1.5, 2.5, 3.5], alpha=0.7, label="teacher")
    ax.hist([r["captured_count"] for r in all_rows["random"]], bins=[-0.5, 0.5, 1.5, 2.5, 3.5], alpha=0.5, label="random")
    ax.set_xlabel("captured_count")
    ax.set_title("Teacher Gate Capture Histogram")
    ax.legend()
    fig.savefig(CAPTURE_HIST, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [float(np.mean([abs(t) for t in (r.get("turn_angles_deg") or [0, 0])])) for r in teacher_rows]
    ys = [r["captured_count"] for r in teacher_rows]
    ax.scatter(xs, ys, alpha=0.6)
    ax.set_xlabel("mean |turn_angle| deg")
    ax.set_ylabel("captured_count")
    ax.set_title("Turn Angle vs Capture (teacher)")
    fig.savefig(TURN_PLOT, dpi=120)
    plt.close(fig)

    print(f"Verdict: {verdict}")
    print(f"Teacher mean captured: {policies_metrics['teacher']['mean_captured_count']:.2f}")
    return 0 if summary["ppo_training_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
