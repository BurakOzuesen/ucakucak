"""Tune energy-aware teacher parameters (TASK-RL-ENERGY-AWARE-TEACHER-REPAIR)."""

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
from rl_benchmark_env.strategy_config import DEFAULT_ACTION_STRATEGY, DEFAULT_REWARD_STRATEGY  # noqa: E402

BEST_JSON = ROOT / "outputs" / "logs" / "energy_aware_teacher_best_config.json"
SWEEP_CSV = ROOT / "outputs" / "logs" / "energy_aware_teacher_tune_sweep.csv"

LONG_SCENES = {
    "long_wp_east_1200": [(1200.0, 0.0)],
    "long_wp_north_1200": [(0.0, 1200.0)],
}
VALIDATE_SCENES = {
    **LONG_SCENES,
    "three_wp_east": [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)],
    "three_wp_north": [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)],
}


def run_fixed(waypoints: list[tuple[float, float]], learn, seed: int, max_steps: int) -> dict[str, Any]:
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=len(waypoints), max_steps=max_steps, capture_radius_m=220.0
    )
    env = make_randomized_stage_env("easy", mode="teacher", curriculum=curriculum, learnability=learn, energy_aware=True)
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


def eval_config(learn, scenes: dict, seeds: int, base_seed: int) -> dict[str, float]:
    results = []
    for name, wps in scenes.items():
        max_steps = 6000 if name.startswith("long") else 4000
        for i in range(seeds):
            results.append(run_fixed(wps, learn, base_seed + i, max_steps))
    caps = [r["captured_count"] for r in results]
    min_spd = min(r["min_speed_kts"] for r in results)
    crash = float(np.mean([r["crashed"] for r in results]))
    mean_dist = float(np.mean([r["final_distance"] for r in results]))
    score = float(np.mean(caps)) - 2.5 * crash + 0.005 * min_spd - 0.001 * mean_dist
    return {
        "mean_captured": float(np.mean(caps)),
        "crash_rate": crash,
        "min_speed_kts": min_spd,
        "mean_final_distance": mean_dist,
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
        "max_captured": float(np.max(caps)),
        "score": score,
    }


def build_grid(focused: bool) -> list[dict[str, Any]]:
    if focused:
        speeds, banks_n, banks_s, pitches, bases, gains, alt_mult = (
            [100.0],
            [12.0, 15.0],
            [8.0],
            [-2.0, 0.0],
            [0.85, 0.9],
            [0.025],
            [0.0, 0.25],
        )
    else:
        speeds, banks_n, banks_s, pitches, bases, gains, alt_mult = (
            [95.0, 100.0, 105.0],
            [10.0, 12.0, 15.0],
            [5.0, 8.0],
            [-3.0, -2.0, 0.0],
            [0.85, 0.9, 0.95],
            [0.02, 0.03],
            [0.0, 0.25],
        )
    grid = []
    for spd, bn, bs, pitch, base, gain, am in product(speeds, banks_n, banks_s, pitches, bases, gains, alt_mult):
        grid.append(
            {
                "energy_aware_guidance": True,
                "target_cruise_speed_kts": spd,
                "max_bank_normal_deg": bn,
                "max_bank_slow_deg": bs,
                "recovery_pitch_deg": pitch,
                "cruise_throttle_base": base,
                "speed_throttle_gain": gain,
                "altitude_error_pitch_gain_slow_multiplier": am,
            }
        )
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune energy-aware teacher")
    parser.add_argument("--stage", default="easy_northbound")
    parser.add_argument("--phase1-seeds", type=int, default=5)
    parser.add_argument("--phase2-seeds", type=int, default=5)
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
        metrics = eval_config(learn, LONG_SCENES, args.phase1_seeds, 3000 + vid * 17)
        ranked.append({"variant_id": vid, "overrides": overrides, "phase1": metrics})

    ranked.sort(key=lambda x: (x["phase1"]["crash_rate"], -x["phase1"]["score"]))
    top = ranked[: args.top_k]
    sweep_rows = []
    best = None
    for entry in top:
        learn = base_learn.with_overrides(**entry["overrides"])
        p2 = eval_config(learn, VALIDATE_SCENES, args.phase2_seeds, 8000 + entry["variant_id"])
        row = {**entry, "phase2": p2}
        sweep_rows.append({"variant_id": entry["variant_id"], **entry["overrides"], **p2})
        if best is None or (
            p2["crash_rate"] < best["phase2"]["crash_rate"]
            or (p2["crash_rate"] == best["phase2"]["crash_rate"] and p2["mean_captured"] > best["phase2"]["mean_captured"])
        ):
            best = row

    assert best is not None
    best_learn = base_learn.with_overrides(**best["overrides"])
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
        ease_notes=[f"energy_tune_v{best['variant_id']}"],
    )

    out = {"stage": args.stage, "best_variant_id": best["variant_id"], "best_overrides": best["overrides"],
           "phase2_metrics": best["phase2"], "teacher_passed": teacher_passed}
    BEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    with BEST_JSON.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    with SWEEP_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"Best variant {best['variant_id']}: crash={best['phase2']['crash_rate']:.2f} mean={best['phase2']['mean_captured']:.2f}")
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
