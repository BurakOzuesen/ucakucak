"""Multi-WP teacher stability parameter sweep (TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR)."""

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

SWEEP_CSV = ROOT / "outputs" / "logs" / "multiwp_teacher_stability_sweep.csv"
BEST_JSON = ROOT / "outputs" / "logs" / "multiwp_teacher_stability_best_config.json"

FIXED_SCENES = {
    "three_wp_east": [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)],
    "three_wp_north": [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)],
}

RANDOM_SCENES = {
    "randomized_easy_x_current": "easy",
    "randomized_easy_y_northbound": "easy_northbound",
}


def score_episode(captured: int, crashed: bool, final_distance: float) -> float:
    return captured - 2.0 * float(crashed) - 0.001 * final_distance


def run_fixed_scene(
    scene_id: str,
    waypoints: list[tuple[float, float]],
    learnability,
    seed: int,
    max_steps: int = 4000,
    capture_radius: float = 220.0,
) -> dict[str, Any]:
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=len(waypoints),
        capture_radius_m=capture_radius,
        max_steps=max_steps,
    )
    env = make_randomized_stage_env("easy", mode="teacher", curriculum=curriculum, learnability=learnability)
    zero = np.zeros(3, dtype=np.float32)
    try:
        obs, info = env.reset(seed=seed, options={"fixed_waypoints": waypoints})
        crashed = False
        while True:
            obs, reward, terminated, truncated, info = env.step(zero)
            crashed = crashed or bool(info.get("unsafe_termination", False))
            if terminated or truncated:
                break
        return {
            "captured_count": int(info["captured_count"]),
            "crashed": crashed,
            "final_distance": float(info.get("distance_to_waypoint_m", 0)),
            "all_captured": int(info["captured_count"]) >= len(waypoints),
        }
    finally:
        env.close()


def run_random_scene(stage: str, learnability, seed: int) -> dict[str, Any]:
    curriculum = get_randomized_stage_curriculum(stage)
    env = make_randomized_stage_env(stage, mode="teacher", curriculum=curriculum, learnability=learnability)
    zero = np.zeros(3, dtype=np.float32)
    try:
        obs, info = env.reset(seed=seed)
        crashed = False
        while True:
            obs, reward, terminated, truncated, info = env.step(zero)
            crashed = crashed or bool(info.get("unsafe_termination", False))
            if terminated or truncated:
                break
        return {
            "captured_count": int(info["captured_count"]),
            "crashed": crashed,
            "final_distance": float(info.get("distance_to_waypoint_m", 0)),
            "all_captured": int(info["captured_count"]) >= 3,
        }
    finally:
        env.close()


def eval_config(learnability, scenes: dict[str, Any], seeds: int, base_seed: int) -> dict[str, float]:
    results: list[dict[str, Any]] = []
    for scene_id, spec in scenes.items():
        for i in range(seeds):
            seed = base_seed + i
            if isinstance(spec, list):
                r = run_fixed_scene(scene_id, spec, learnability, seed)
            else:
                r = run_random_scene(spec, learnability, seed)
            r["scene"] = scene_id
            results.append(r)
    captured = [r["captured_count"] for r in results]
    return {
        "mean_captured": float(np.mean(captured)),
        "crash_rate": float(np.mean([r["crashed"] for r in results])),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
        "max_captured": float(np.max(captured)),
        "mean_final_distance": float(np.mean([r["final_distance"] for r in results])),
        "score": float(
            np.mean(
                [score_episode(r["captured_count"], r["crashed"], r["final_distance"]) for r in results]
            )
        ),
    }


def build_grid(focused: bool = False) -> list[dict[str, Any]]:
    if focused:
        holds, slews, stabs, las, speeds, banks = (
            [25, 50, 100],
            [0.25, 0.5, 0.8],
            [False, True],
            [0, 200],
            [85.0, 90.0],
            [12.0, 15.0],
        )
    else:
        holds, slews, stabs, las, speeds, banks = (
            [25, 50, 100],
            [0.25, 0.5, 0.8],
            [False, True],
            [0, 200, 300],
            [85.0, 90.0, 95.0],
            [12.0, 15.0, 18.0],
        )
    grid = []
    for hold, slew, stab, la, speed, bank in product(holds, slews, stabs, las, speeds, banks):
        grid.append(
            {
                "post_capture_hold_steps": hold,
                "max_target_heading_change_deg_per_step": slew,
                "capture_requires_stability": stab,
                "lookahead_distance_m": float(la),
                "teacher_cruise_speed_kts": speed,
                "max_bank_deg": bank,
                "post_capture_recovery_steps": 200,
                "use_pure_pursuit": True,
            }
        )
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep multi-WP teacher stability params")
    parser.add_argument("--phase1-seeds", type=int, default=10)
    parser.add_argument("--phase2-seeds", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--stage", default="easy_northbound")
    parser.add_argument("--focused", action="store_true", help="Smaller grid for faster sweep")
    parser.add_argument("--max-configs", type=int, default=None, help="Limit grid size")
    args = parser.parse_args()

    base_learn = get_randomized_stage_learnability(args.stage)
    grid = build_grid(focused=args.focused)
    if args.max_configs is not None:
        grid = grid[: args.max_configs]
    phase1_scene = {"three_wp_east": FIXED_SCENES["three_wp_east"]}
    ranked: list[dict[str, Any]] = []

    for vid, overrides in enumerate(grid):
        learn = base_learn.with_overrides(**overrides)
        metrics = eval_config(learn, phase1_scene, args.phase1_seeds, args.base_seed + vid * 50)
        ranked.append({"variant_id": vid, "overrides": overrides, "phase1_metrics": metrics, "score": metrics["score"]})

    ranked.sort(key=lambda x: (x["phase1_metrics"]["crash_rate"], -x["score"], x["phase1_metrics"]["mean_final_distance"]))

    top = ranked[: args.top_k]
    all_scenes = {**FIXED_SCENES, **RANDOM_SCENES}
    sweep_rows: list[dict[str, Any]] = []

    best: dict[str, Any] | None = None
    for entry in top:
        learn = base_learn.with_overrides(**entry["overrides"])
        p2 = eval_config(learn, all_scenes, args.phase2_seeds, args.base_seed + 9000 + entry["variant_id"])
        row = {**entry, "phase2_metrics": p2, "combined_score": p2["score"]}
        sweep_rows.append(
            {
                "variant_id": entry["variant_id"],
                "phase1_score": entry["score"],
                "phase2_score": p2["score"],
                "phase2_mean_captured": p2["mean_captured"],
                "phase2_crash_rate": p2["crash_rate"],
                **entry["overrides"],
            }
        )
        if best is None or (
            p2["crash_rate"] < best["phase2_metrics"]["crash_rate"]
            or (
                p2["crash_rate"] == best["phase2_metrics"]["crash_rate"]
                and p2["mean_captured"] > best["phase2_metrics"]["mean_captured"]
            )
        ):
            best = row

    assert best is not None
    best_learn = base_learn.with_overrides(**best["overrides"])
    teacher_passed = check_teacher_gate(args.stage, best["phase2_metrics"])

    save_stage_strategy_config(
        strategy_config_path(args.stage),
        stage=args.stage,
        curriculum=get_randomized_stage_curriculum(args.stage),
        learnability=best_learn,
        reward=DEFAULT_REWARD_STRATEGY,
        action=DEFAULT_ACTION_STRATEGY,
        teacher_passed=teacher_passed,
        teacher_metrics=best["phase2_metrics"],
        ease_notes=[f"multiwp_stability_v{best['variant_id']}"],
    )

    SWEEP_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SWEEP_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    out = {
        "stage": args.stage,
        "best_variant_id": best["variant_id"],
        "best_overrides": best["overrides"],
        "phase1_metrics": best["phase1_metrics"],
        "phase2_metrics": best["phase2_metrics"],
        "teacher_passed": teacher_passed,
        "config_path": str(strategy_config_path(args.stage)),
    }
    with BEST_JSON.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)

    print(f"=== MultiWP Stability Sweep ===")
    print(f"Best variant: {best['variant_id']}")
    print(f"Phase2 mean captured: {best['phase2_metrics']['mean_captured']:.2f}")
    print(f"Phase2 crash rate: {best['phase2_metrics']['crash_rate']:.2f}")
    print(f"Teacher passed: {teacher_passed}")
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
