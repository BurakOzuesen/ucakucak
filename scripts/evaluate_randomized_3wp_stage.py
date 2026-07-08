"""Evaluate PPO vs random vs teacher on a randomized 3WP stage."""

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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import load_stage_strategy_config, make_randomized_stage_env, run_demo_episode  # noqa: E402
from demo_viz_utils import plot_policy_comparison  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    comparison_plot_path,
    eval_csv_path,
    eval_summary_path,
    model_path,
    strategy_config_path,
)


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    def _finite_mean(key: str) -> float:
        vals = [r[key] for r in rows if key in r and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in rows])),
        "max_captured": float(np.max([r["captured_count"] for r in rows])),
        "mean_final_distance_m": _finite_mean("final_distance_m"),
        "mean_reward": _finite_mean("total_reward"),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout_termination"] for r in rows])),
        "mean_path_length_m": _finite_mean("path_length_m"),
        "mean_capture_distance_m": _finite_mean("mean_capture_distance_m"),
        "min_speed_kts": _finite_mean("min_speed_kts"),
    }


def episode_row(d: dict[str, Any], policy: str) -> dict[str, Any]:
    return {
        "policy": policy,
        "seed": d["seed"],
        "captured_count": d["captured_count"],
        "all_captured": int(d["all_captured"]),
        "final_distance_m": d["final_distance"],
        "total_reward": d["total_reward"],
        "episode_length": d["episode_length"],
        "unsafe_termination": d["unsafe_termination"],
        "timeout_termination": d["timeout_termination"],
        "path_length_m": d.get("path_length_m", 0.0),
        "mean_capture_distance_m": d.get("mean_capture_distance_m", float("nan")),
        "min_speed_kts": d.get("min_speed_kts", float("nan")),
        "min_altitude_ft": d.get("min_altitude_ft", float("nan")),
        "heading_offset_deg": d.get("heading_offset_deg", 0.0),
        "wp1_x_m": d.get("wp1_x_m", 0.0),
        "wp1_y_m": d.get("wp1_y_m", 0.0),
        "wp2_x_m": d.get("wp2_x_m", 0.0),
        "wp2_y_m": d.get("wp2_y_m", 0.0),
        "wp3_x_m": d.get("wp3_x_m", 0.0),
        "wp3_y_m": d.get("wp3_y_m", 0.0),
    }


def eval_policy(stage, policy, curriculum, learnability, reward, action, episodes, base_seed, model=None):
    mode = "teacher" if policy == "teacher" else "residual"
    env = make_randomized_stage_env(
        stage, mode=mode, curriculum=curriculum, learnability=learnability,
        reward_strategy=reward, action_strategy=action,
        energy_aware=learnability.energy_aware_guidance,
        airspeed_first=learnability.airspeed_first_guidance,
    )
    rows = []
    try:
        for ep in range(episodes):
            d = run_demo_episode(env, base_seed + ep, model=model, policy=policy, episode_index=ep)
            rows.append(episode_row(d, policy))
    finally:
        env.close()
    return rows


def verdict(ppo: dict[str, float], n_3of3: int = 0) -> str:
    if ppo["success_rate_3of3"] >= 0.50 and n_3of3 >= 5:
        return "STRONG PASS"
    if ppo["mean_captured"] >= 2.5 and n_3of3 >= 3:
        return "PASS"
    if ppo["mean_captured"] >= 2.0 and n_3of3 >= 1:
        return "PARTIAL"
    return "FAIL"


def build_commentary(ppo: dict[str, float], teacher: dict[str, float], random: dict[str, float]) -> dict[str, Any]:
    delta_teacher = abs(ppo["mean_captured"] - teacher["mean_captured"])
    return {
        "ppo_better_than_random": ppo["mean_captured"] > random["mean_captured"],
        "ppo_near_teacher": delta_teacher < 0.15,
        "ppo_teacher_delta": delta_teacher,
        "crash_near_zero": ppo["crash_rate"] < 0.05,
        "success_rate_3of3": ppo["success_rate_3of3"],
        "notes": (
            f"PPO mean {ppo['mean_captured']:.2f} vs random {random['mean_captured']:.2f} "
            f"vs teacher {teacher['mean_captured']:.2f}; crash {ppo['crash_rate']:.2%}"
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate randomized 3WP stage")
    parser.add_argument("--stage", required=True, choices=["easy", "easy_northbound", "medium", "full"])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=4000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--energy-aware", action="store_true")
    parser.add_argument("--airspeed-first", action="store_true")
    parser.add_argument("--model", default=None, help="Override PPO model path")
    parser.add_argument("--output-suffix", default=None, help="Suffix for output files, e.g. final_100ep")
    args = parser.parse_args()

    suffix = args.output_suffix
    curriculum, learnability, reward, action, _ = load_stage_strategy_config(strategy_config_path(args.stage))
    if args.airspeed_first:
        learnability = learnability.with_overrides(airspeed_first_guidance=True)
    elif args.energy_aware:
        learnability = learnability.with_overrides(energy_aware_guidance=True)

    model_file = Path(args.model) if args.model else model_path(args.stage)
    model = PPO.load(str(model_file), device=args.device)

    ppo_rows = eval_policy(args.stage, "residual", curriculum, learnability, reward, action, args.episodes, args.base_seed, model)
    random_rows = eval_policy(args.stage, "random", curriculum, learnability, reward, action, args.episodes, args.base_seed + 10000)
    teacher_rows = eval_policy(args.stage, "teacher", curriculum, learnability, reward, action, args.episodes, args.base_seed + 20000)

    write_csv(eval_csv_path(args.stage, "ppo", suffix), ppo_rows)
    write_csv(eval_csv_path(args.stage, "random", suffix), random_rows)
    write_csv(eval_csv_path(args.stage, "teacher", suffix), teacher_rows)

    ppo_s = summarize(ppo_rows)
    random_s = summarize(random_rows)
    teacher_s = summarize(teacher_rows)
    summary = {
        "stage": args.stage,
        "episodes_per_policy": args.episodes,
        "output_suffix": suffix,
        "ppo": ppo_s,
        "random": random_s,
        "teacher": teacher_s,
        "verdict": verdict(ppo_s),
        "model_path": str(model_file),
        "commentary": build_commentary(ppo_s, teacher_s, random_s),
    }
    out_summary = eval_summary_path(args.stage, suffix)
    with out_summary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    plot_policy_comparison(
        ppo_s, random_s, teacher_s,
        comparison_plot_path(args.stage, suffix),
        title=f"Randomized 3WP {args.stage}: PPO vs Random vs Teacher"
        + (f" ({suffix})" if suffix else ""),
    )

    print(f"=== Eval {args.stage}" + (f" [{suffix}]" if suffix else "") + " ===")
    print(f"PPO mean captured: {ppo_s['mean_captured']:.2f}")
    print(f"Teacher mean captured: {teacher_s['mean_captured']:.2f}")
    print(f"Random mean captured: {random_s['mean_captured']:.2f}")
    print(f"PPO crash rate: {ppo_s['crash_rate']:.2%}")
    print(f"PPO success_rate_3of3: {ppo_s['success_rate_3of3']:.2%}")
    print(f"Verdict: {summary['verdict']}")
    print(f"Summary: {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
