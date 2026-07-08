"""Tune AirspeedFirst teacher parameters (TASK-RL-ENERGY-AWARE-HARD-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    check_teacher_gate,
    get_randomized_stage_curriculum,
    get_randomized_stage_learnability,
    make_randomized_stage_env,
    save_stage_strategy_config,
)
from randomized_3wp_utils import strategy_config_path  # noqa: E402
from rl_benchmark_env.curriculum_config import get_curriculum_params  # noqa: E402
from rl_benchmark_env.strategy_config import DEFAULT_ACTION_STRATEGY, DEFAULT_REWARD_STRATEGY  # noqa: E402

BEST_JSON = ROOT / "outputs" / "logs" / "airspeed_first_teacher_best_config.json"
SWEEP_CSV = ROOT / "outputs" / "logs" / "airspeed_first_teacher_tune_sweep.csv"

LONG_SCENES = {
    "long_wp_east_1200": [(1200.0, 0.0)],
    "long_wp_north_1200": [(0.0, 1200.0)],
}
THREE_SCENES = {
    **LONG_SCENES,
    "three_wp_east": [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)],
    "three_wp_north": [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)],
}


def run_fixed(waypoints: list[tuple[float, float]], learn, seed: int, max_steps: int) -> dict[str, Any]:
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=len(waypoints), max_steps=max_steps, capture_radius_m=220.0
    )
    if len(waypoints) == 1:
        wx, wy = waypoints[0]
        curriculum = curriculum.with_overrides(
            x_ranges_m=((wx - 1.0, wx + 1.0),),
            y_ranges_m=((wy - 1.0, wy + 1.0),),
        )
    env = make_randomized_stage_env(
        "easy", mode="teacher", curriculum=curriculum, learnability=learn, airspeed_first=True
    )
    zero = np.zeros(3, dtype=np.float32)
    min_speed = float("inf")
    try:
        obs, info = env.reset(seed=seed, options={"fixed_waypoints": waypoints})
        crashed = False
        while True:
            obs, reward, terminated, truncated, info = env.step(zero)
            min_speed = min(min_speed, float(info.get("speed_kts", 0)))
            crashed = crashed or bool(info.get("unsafe_termination", False))
            if terminated or truncated:
                break
        return {
            "captured_count": int(info["captured_count"]),
            "crashed": crashed,
            "all_captured": int(info["captured_count"]) >= len(waypoints),
            "final_distance": float(info.get("distance_to_waypoint_m", 0)),
            "min_speed_kts": float(min_speed if min_speed != float("inf") else 0),
        }
    finally:
        env.close()


def run_randomized(learn, seed: int, stage: str) -> dict[str, Any]:
    curriculum = get_curriculum_params(
        "demo_3wp_randomized_easy_northbound" if stage == "easy_northbound" else "demo_3wp_randomized_easy"
    )
    env = make_randomized_stage_env(
        stage, mode="teacher", curriculum=curriculum, learnability=learn, airspeed_first=True
    )
    zero = np.zeros(3, dtype=np.float32)
    min_speed = float("inf")
    try:
        obs, info = env.reset(seed=seed)
        crashed = False
        while True:
            obs, reward, terminated, truncated, info = env.step(zero)
            min_speed = min(min_speed, float(info.get("speed_kts", 0)))
            crashed = crashed or bool(info.get("unsafe_termination", False))
            if terminated or truncated:
                break
        return {
            "captured_count": int(info["captured_count"]),
            "crashed": crashed,
            "all_captured": int(info["captured_count"]) >= 3,
            "final_distance": float(info.get("distance_to_waypoint_m", 0)),
            "min_speed_kts": float(min_speed if min_speed != float("inf") else 0),
        }
    finally:
        env.close()


def metrics_from_results(results: list[dict[str, Any]]) -> dict[str, float]:
    caps = [r["captured_count"] for r in results]
    min_spd = min(r["min_speed_kts"] for r in results)
    crash = float(np.mean([r["crashed"] for r in results]))
    mean_dist = float(np.mean([r["final_distance"] for r in results]))
    score = float(np.mean(caps)) - 3.0 * crash + 0.01 * min_spd - 0.001 * mean_dist
    return {
        "mean_captured": float(np.mean(caps)),
        "crash_rate": crash,
        "min_speed_kts": min_spd,
        "mean_final_distance": mean_dist,
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
        "max_captured": float(np.max(caps)),
        "score": score,
    }


def eval_fixed_scenes(learn, scenes: dict, seeds: int, base_seed: int) -> dict[str, float]:
    results = []
    for name, wps in scenes.items():
        max_steps = 6000 if name.startswith("long") else 4000
        for i in range(seeds):
            results.append(run_fixed(wps, learn, base_seed + i, max_steps))
    return metrics_from_results(results)


def eval_randomized(learn, seeds: int, base_seed: int) -> dict[str, float]:
    results = []
    for stage in ("easy", "easy_northbound"):
        for i in range(seeds):
            results.append(run_randomized(learn, base_seed + i, stage))
    return metrics_from_results(results)


def build_grid(focused: bool) -> list[dict[str, Any]]:
    if focused:
        speeds, banks_n, banks_sb, hard_p, soft_p, norm_up, sb_up, bases, hg = (
            [105.0],
            [10.0, 12.0],
            [8.0],
            [-5.0],
            [-3.0],
            [5.0],
            [2.0],
            [0.9],
            [0.5],
        )
    else:
        speeds, banks_n, banks_sb, hard_p, soft_p, norm_up, sb_up, bases, hg = (
            [100.0, 105.0, 110.0],
            [8.0, 10.0, 12.0],
            [5.0, 8.0],
            [-7.0, -5.0, -3.0],
            [-5.0, -3.0],
            [3.0, 5.0],
            [0.0, 2.0],
            [0.9, 0.95],
            [0.3, 0.5],
        )
    grid = []
    for spd, bn, bsb, hp, sp, nu, sbu, base, hgb in product(
        speeds, banks_n, banks_sb, hard_p, soft_p, norm_up, sb_up, bases, hg
    ):
        grid.append(
            {
                "airspeed_first_guidance": True,
                "af_target_speed_kts": spd,
                "af_normal_max_bank_deg": bn,
                "af_speed_build_max_bank_deg": bsb,
                "af_hard_recovery_pitch_deg": hp,
                "af_soft_recovery_pitch_deg": sp,
                "af_normal_pitch_up_limit_deg": nu,
                "af_speed_build_pitch_up_limit_deg": sbu,
                "af_cruise_throttle_base": base,
                "af_heading_gain_speed_build": hgb,
            }
        )
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune AirspeedFirst teacher")
    parser.add_argument("--stage", default="easy_northbound")
    parser.add_argument("--phase1-seeds", type=int, default=3)
    parser.add_argument("--phase2-seeds", type=int, default=5)
    parser.add_argument("--phase3-seeds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--max-configs", type=int, default=None)
    args = parser.parse_args()

    base_learn = get_randomized_stage_learnability(args.stage)
    grid = build_grid(args.focused)
    if args.max_configs:
        grid = grid[: args.max_configs]

    ranked = []
    for vid, overrides in enumerate(grid):
        learn = base_learn.with_overrides(**overrides)
        metrics = eval_fixed_scenes(learn, LONG_SCENES, args.phase1_seeds, 4000 + vid * 13)
        if metrics["crash_rate"] > 0.2:
            continue
        ranked.append({"variant_id": vid, "overrides": overrides, "phase1": metrics})
    ranked.sort(key=lambda x: (-x["phase1"]["score"], x["phase1"]["crash_rate"]))
    top = ranked[: args.top_k] if ranked else [
        {"variant_id": -1, "overrides": {"airspeed_first_guidance": True}, "phase1": {"score": -999}}
    ]

    sweep_rows = []
    best = None
    for entry in top[:3]:
        learn = base_learn.with_overrides(**entry["overrides"])
        p2 = eval_fixed_scenes(learn, THREE_SCENES, args.phase2_seeds, 7000 + entry["variant_id"])
        row = {**entry, "phase2": p2}
        sweep_rows.append({"variant_id": entry["variant_id"], **entry["overrides"], **p2})
        if best is None or p2["score"] > best["phase2"]["score"]:
            best = row

    assert best is not None
    best_learn = base_learn.with_overrides(**best["overrides"])
    p3 = eval_randomized(best_learn, args.phase3_seeds, 9000)
    best["phase3"] = p3

    teacher_passed = check_teacher_gate(args.stage, best["phase2"])
    save_stage_strategy_config(
        strategy_config_path(args.stage),
        stage=args.stage,
        curriculum=get_randomized_stage_curriculum(args.stage),
        learnability=best_learn,
        reward=DEFAULT_REWARD_STRATEGY,
        action=DEFAULT_ACTION_STRATEGY,
        teacher_passed=teacher_passed,
        teacher_metrics=best["phase2"],
        ease_notes=[f"airspeed_first_tune_v{best['variant_id']}"],
    )

    out = {
        "stage": args.stage,
        "best_variant_id": best["variant_id"],
        "best_overrides": best["overrides"],
        "phase2_metrics": best["phase2"],
        "phase3_metrics": p3,
        "teacher_passed": teacher_passed,
    }
    BEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with BEST_JSON.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    if sweep_rows:
        with SWEEP_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sweep_rows)
    print(f"Best variant {best['variant_id']}: crash={best['phase2']['crash_rate']:.2f} mean={best['phase2']['mean_captured']:.2f}")
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
