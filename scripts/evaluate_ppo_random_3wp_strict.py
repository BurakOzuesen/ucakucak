"""Strict evaluation for random 3WP with capture_radius_m=150 (TASK-RL-03 audit)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capture_audit_utils import (  # noqa: E402
    make_env_from_cfg,
    plot_audited_trajectory,
    run_episode_with_capture_log,
    summarize_capture_events,
    write_capture_events_csv,
    write_trace_csv,
)

CONFIG_JSON = OUTPUT_DIR / "logs" / "teacher_random_3wp_learnable_config.json"
MODEL_PATH = OUTPUT_DIR / "models" / "random_3wp_until_3of3" / "checkpoint_100k.zip"
EVAL_CSV = OUTPUT_DIR / "logs" / "ppo_random_3wp_strict_eval.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "ppo_random_3wp_strict_eval_summary.json"
STRICT_TRACE_CSV = OUTPUT_DIR / "logs" / "random_3wp_strict_3of3_success_trace.csv"
STRICT_PLOT = OUTPUT_DIR / "plots" / "random_3wp_strict_3of3_success_trajectory.png"
STRICT_CAPTURE_EVENTS_CSV = OUTPUT_DIR / "logs" / "random_3wp_strict_3of3_capture_events.csv"

STRICT_CAPTURE_RADIUS_M = 150.0
STRICT_MAX_STEPS = 4000


def load_base_cfg() -> dict[str, Any]:
    with CONFIG_JSON.open(encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_strict(
    model: PPO | None,
    cfg: dict[str, Any],
    episodes: int,
    base_seed: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = make_env_from_cfg(
        cfg,
        "residual",
        capture_radius_m=STRICT_CAPTURE_RADIUS_M,
        max_steps=STRICT_MAX_STEPS,
    )
    details: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            details.append(
                run_episode_with_capture_log(env, model, base_seed + ep, episode_index=ep)
            )
    finally:
        env.close()

    captured = [d["captured_count"] for d in details]
    finals = [d["final_distance"] for d in details]
    crash = [d["unsafe_termination"] for d in details]
    timeout = [d["timeout_termination"] for d in details]
    metrics = {
        "capture_radius_m": STRICT_CAPTURE_RADIUS_M,
        "max_steps": float(STRICT_MAX_STEPS),
        "episodes": float(episodes),
        "mean_captured_waypoints": float(np.mean(captured)),
        "max_captured_waypoints": float(np.max(captured)),
        "success_rate_all_waypoints": float(np.mean([d["all_captured"] for d in details])),
        "mean_final_distance": float(np.mean(finals)),
        "crash_rate": float(np.mean(crash)),
        "timeout_rate": float(np.mean(timeout)),
    }
    return metrics, details


def write_eval_csv(path: Path, details: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "seed",
                "captured_count",
                "all_captured",
                "final_distance_m",
                "episode_length",
                "unsafe_termination",
                "timeout_termination",
                "strict_valid_capture_count",
            ],
        )
        writer.writeheader()
        for d in details:
            writer.writerow(
                {
                    "episode": d["episode_index"],
                    "seed": d["seed"],
                    "captured_count": d["captured_count"],
                    "all_captured": int(d["all_captured"]),
                    "final_distance_m": d["final_distance"],
                    "episode_length": d["episode_length"],
                    "unsafe_termination": d["unsafe_termination"],
                    "timeout_termination": d["timeout_termination"],
                    "strict_valid_capture_count": d["strict_valid_capture_count"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict PPO eval random 3WP")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=80000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = load_base_cfg()
    model = PPO.load(str(MODEL_PATH), device=args.device)
    metrics, details = evaluate_strict(model, cfg, args.episodes, args.base_seed)
    write_eval_csv(EVAL_CSV, details)

    success_eps = [d for d in details if d["captured_count"] >= 3]
    best_success: dict[str, Any] | None = None
    if success_eps:
        best_success = min(success_eps, key=lambda d: d["final_distance"])

    all_capture_events: list[dict[str, Any]] = []
    for d in details:
        all_capture_events.extend(d["capture_events"])
    write_capture_events_csv(STRICT_CAPTURE_EVENTS_CSV, all_capture_events)

    trace_path: str | None = None
    plot_path: str | None = None
    if best_success is not None:
        trace_rows: list[dict[str, Any]] = []
        env = make_env_from_cfg(
            cfg,
            "residual",
            capture_radius_m=STRICT_CAPTURE_RADIUS_M,
            max_steps=STRICT_MAX_STEPS,
        )
        try:
            traced = run_episode_with_capture_log(
                env,
                model,
                best_success["seed"],
                episode_index=int(best_success["episode_index"]),
                trace_rows=trace_rows,
            )
        finally:
            env.close()
        write_trace_csv(STRICT_TRACE_CSV, trace_rows)
        plot_audited_trajectory(
            traced,
            STRICT_PLOT,
            title="Strict 3/3 Success Episode",
            plot_capture_radius_m=STRICT_CAPTURE_RADIUS_M,
        )
        trace_path = str(STRICT_TRACE_CSV)
        plot_path = str(STRICT_PLOT)

    summary = {
        **metrics,
        "model_path": str(MODEL_PATH),
        "eval_csv": str(EVAL_CSV),
        "has_strict_3of3": best_success is not None,
        "best_strict_3of3_seed": best_success["seed"] if best_success else None,
        "best_strict_capture_events": summarize_capture_events(
            best_success["capture_events"]
        )
        if best_success
        else [],
        "strict_trace_csv": trace_path,
        "strict_plot": plot_path,
        "capture_events_csv": str(STRICT_CAPTURE_EVENTS_CSV),
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Strict PPO Eval (capture_radius=150) ===")
    print(f"mean_captured_waypoints: {metrics['mean_captured_waypoints']:.2f}")
    print(f"max_captured_waypoints: {metrics['max_captured_waypoints']:.0f}")
    print(f"success_rate_all_waypoints: {metrics['success_rate_all_waypoints']:.2f}")
    print(f"mean_final_distance: {metrics['mean_final_distance']:.1f} m")
    print(f"crash_rate: {metrics['crash_rate']:.2f}")
    print(f"timeout_rate: {metrics['timeout_rate']:.2f}")
    if best_success:
        print("Strict 3/3 episode found:")
        for line in summarize_capture_events(best_success["capture_events"]):
            print(f"  {line}")
        print(f"Trace CSV: {trace_path}")
        print(f"Plot: {plot_path}")
    else:
        max_cap = int(metrics["max_captured_waypoints"])
        best_partial = max(details, key=lambda d: (d["captured_count"], -d["final_distance"]))
        print(
            f"No strict 3/3. Best: {max_cap}/3 capture, "
            f"final distance {best_partial['final_distance']:.1f} m"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
