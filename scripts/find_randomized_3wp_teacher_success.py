"""Teacher baseline search for randomized 3WP stages (TASK-RL-RANDOMIZED-STRATEGY)."""

from __future__ import annotations

import argparse
import json
import sys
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
    load_stage_strategy_config,
    make_randomized_stage_env,
    run_demo_episode,
    save_stage_strategy_config,
)
from randomized_3wp_utils import strategy_config_path, teacher_summary_path  # noqa: E402
from rl_benchmark_env.strategy_config import DEFAULT_ACTION_STRATEGY, DEFAULT_REWARD_STRATEGY  # noqa: E402


def _narrow_range(lo: float, hi: float, shrink: float = 0.3) -> tuple[float, float]:
    mid = (lo + hi) / 2.0
    half = (hi - lo) / 2.0 * (1.0 - shrink)
    return (mid - half, mid + half)


def build_ease_ladder(stage: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    base_cur = get_randomized_stage_curriculum(stage)
    base_learn = get_randomized_stage_learnability(stage)
    ladder: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    demo_cfg = ROOT / "outputs" / "logs" / "demo_3wp_env_config.json"
    if demo_cfg.exists() and stage == "easy":
        from demo_env_utils import load_demo_config

        cfg_cur, cfg_learn, _ = load_demo_config(demo_cfg)
        ladder.append(
            (
                "L0_demo_config_seed",
                {
                    "x_ranges_m": cfg_cur.x_ranges_m,
                    "y_range_m": cfg_cur.y_range_m,
                    "y_ranges_m": cfg_cur.y_ranges_m,
                    "capture_radius_m": cfg_cur.capture_radius_m,
                    "max_steps": cfg_cur.max_steps,
                },
                {
                    "initial_heading_offset_range_deg": cfg_learn.initial_heading_offset_range_deg,
                    "teacher_cruise_speed_kts": cfg_learn.teacher_cruise_speed_kts,
                    "use_pure_pursuit": cfg_learn.use_pure_pursuit,
                    "post_capture_hold_steps": cfg_learn.post_capture_hold_steps,
                    "max_target_heading_change_deg_per_step": cfg_learn.max_target_heading_change_deg_per_step,
                },
            )
        )

    ladder.extend([
        ("L1_stage_default", {}, {}),
        (
            "L1_slower_cruise",
            {},
            {"teacher_cruise_speed_kts": 85.0, "max_target_heading_change_deg_per_step": 0.8},
        ),
        (
            "L2_pure_pursuit_hold",
            {},
            {
                "use_pure_pursuit": True,
                "post_capture_hold_steps": 10,
                "max_target_heading_change_deg_per_step": 1.0,
            },
        ),
    ])

    y_ranges = base_cur.y_ranges_m or ((base_cur.y_range_m,) * 3)
    x_ranges = base_cur.x_ranges_m or ((0.0, 0.0),) * base_cur.n_waypoints
    northbound = stage == "easy_northbound"

    if northbound:
        ladder.append(
            (
                "L3_tight_x",
                {
                    "x_ranges_m": tuple(_narrow_range(r[0], r[1]) for r in x_ranges),
                },
                {"post_capture_hold_steps": 25, "teacher_cruise_speed_kts": 85.0},
            )
        )
        ladder.extend(
            [
                (
                    "L4_collinear_tight",
                    {
                        "x_ranges_m": ((-15.0, 15.0), (-15.0, 15.0), (-15.0, 15.0)),
                        "y_ranges_m": ((285.0, 315.0), (585.0, 615.0), (885.0, 915.0)),
                        "max_steps": 4500,
                    },
                    {
                        "initial_heading_offset_range_deg": (-3.0, 3.0),
                        "post_capture_hold_steps": 25,
                        "teacher_cruise_speed_kts": 85.0,
                        "max_target_heading_change_deg_per_step": 0.8,
                    },
                ),
                (
                    "L5_gentle_recovery",
                    {
                        "x_ranges_m": ((-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0)),
                        "y_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
                        "max_steps": 5000,
                        "min_safe_altitude_ft": 600.0,
                        "min_safe_speed_kts": 30.0,
                    },
                    {
                        "teacher_cruise_speed_kts": 85.0,
                        "recovery_grace_steps": 800,
                        "post_capture_hold_steps": 30,
                        "max_target_heading_change_deg_per_step": 0.8,
                        "use_pure_pursuit": True,
                        "pure_pursuit_max_bearing_error_deg": 20.0,
                    },
                ),
                (
                    "L6_ultra_gentle",
                    {
                        "x_ranges_m": ((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
                        "y_ranges_m": ((290.0, 310.0), (590.0, 610.0), (890.0, 910.0)),
                        "max_steps": 5000,
                        "min_safe_altitude_ft": 500.0,
                        "min_safe_speed_kts": 28.0,
                    },
                    {
                        "teacher_cruise_speed_kts": 82.0,
                        "recovery_grace_steps": 900,
                        "post_capture_hold_steps": 40,
                        "max_target_heading_change_deg_per_step": 0.5,
                        "use_pure_pursuit": True,
                        "pure_pursuit_max_bearing_error_deg": 15.0,
                        "initial_heading_offset_range_deg": (-2.0, 2.0),
                    },
                ),
            ]
        )
    else:
        ladder.extend(
            [
                (
                    "L3_tight_y",
                    {
                        "y_ranges_m": tuple(
                            (max(-25.0, r[0]), min(25.0, r[1]))
                            for r in y_ranges
                            if r[0] <= r[1]
                        )
                        or y_ranges,
                    },
                    {"post_capture_hold_steps": 10, "teacher_cruise_speed_kts": 85.0},
                ),
                (
                    "L4_collinear_tight",
                    {
                        "x_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
                        "y_ranges_m": ((-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)),
                        "max_steps": 4500,
                    },
                    {
                        "initial_heading_offset_range_deg": (-3.0, 3.0),
                        "post_capture_hold_steps": 15,
                        "teacher_cruise_speed_kts": 85.0,
                        "use_pure_pursuit": False,
                    },
                ),
                (
                    "L5_gentle_recovery",
                    {
                        "x_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
                        "y_ranges_m": ((-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)),
                        "max_steps": 5000,
                        "min_safe_altitude_ft": 600.0,
                        "min_safe_speed_kts": 30.0,
                    },
                    {
                        "teacher_cruise_speed_kts": 85.0,
                        "recovery_grace_steps": 800,
                        "post_capture_hold_steps": 20,
                        "max_target_heading_change_deg_per_step": 0.8,
                        "use_pure_pursuit": True,
                        "pure_pursuit_max_bearing_error_deg": 20.0,
                    },
                ),
                (
                    "L6_ultra_gentle",
                    {
                        "x_ranges_m": ((295.0, 305.0), (595.0, 605.0), (895.0, 905.0)),
                        "y_ranges_m": ((-15.0, 15.0), (-15.0, 15.0), (-15.0, 15.0)),
                        "max_steps": 5000,
                        "min_safe_altitude_ft": 500.0,
                        "min_safe_speed_kts": 28.0,
                    },
                    {
                        "teacher_cruise_speed_kts": 82.0,
                        "recovery_grace_steps": 900,
                        "post_capture_hold_steps": 25,
                        "max_target_heading_change_deg_per_step": 0.8,
                        "use_pure_pursuit": True,
                        "pure_pursuit_max_bearing_error_deg": 15.0,
                        "initial_heading_offset_range_deg": (-2.0, 2.0),
                    },
                ),
            ]
        )

    if northbound:
        ladder.insert(
            1,
            (
                "L1_northbound_collinear",
                {
                    "x_ranges_m": ((-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)),
                    "y_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
                    "max_steps": 4500,
                },
                {
                    "initial_heading_offset_range_deg": (-3.0, 3.0),
                    "post_capture_hold_steps": 25,
                    "teacher_cruise_speed_kts": 85.0,
                    "max_target_heading_change_deg_per_step": 0.8,
                },
            ),
        )
    if stage in ("medium", "full"):
        ladder.insert(
            -2,
            (
                "L5_medium_y_ease",
                {
                    "y_ranges_m": tuple(
                        (r[0] * 0.7, r[1] * 0.7)
                        for r in (base_cur.y_ranges_m or ((base_cur.y_range_m,) * 3))
                    )
                },
                {"post_capture_hold_steps": 10, "recovery_grace_steps": 700},
            ),
        )
    return ladder


def eval_teacher_config(
    stage: str,
    curriculum,
    learnability,
    seeds: int,
    base_seed: int,
) -> dict[str, float]:
    env = make_randomized_stage_env(stage, mode="teacher", curriculum=curriculum, learnability=learnability)
    results: list[dict[str, Any]] = []
    try:
        for i in range(seeds):
            results.append(run_demo_episode(env, base_seed + i, policy="teacher", episode_index=i))
    finally:
        env.close()
    captured = [r["captured_count"] for r in results]
    return {
        "mean_captured": float(np.mean(captured)),
        "max_captured": float(np.max(captured)),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in results])),
        "mean_final_distance": float(np.nanmean([r["final_distance"] for r in results])),
        "mean_path_length_m": float(np.nanmean([r.get("path_length_m", 0.0) for r in results])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Find teacher success for randomized 3WP stage")
    parser.add_argument("--stage", required=True, choices=["easy", "easy_northbound", "ultra_easy", "medium", "full"])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=100)
    parser.add_argument(
        "--use-stability-config",
        action="store_true",
        help="Start from multiwp stability best config if available",
    )
    parser.add_argument(
        "--energy-aware",
        action="store_true",
        help="Enable energy-aware teacher guidance",
    )
    parser.add_argument(
        "--airspeed-first",
        action="store_true",
        help="Enable AirspeedFirst teacher guidance",
    )
    args = parser.parse_args()

    stability_path = ROOT / "outputs" / "logs" / "multiwp_teacher_stability_best_config.json"
    energy_path = ROOT / "outputs" / "logs" / "energy_aware_teacher_best_config.json"
    airspeed_path = ROOT / "outputs" / "logs" / "airspeed_first_teacher_best_config.json"
    stage_config_path = strategy_config_path(args.stage)
    base_cur = get_randomized_stage_curriculum(args.stage)
    base_learn = get_randomized_stage_learnability(args.stage)

    if args.airspeed_first and airspeed_path.exists():
        with airspeed_path.open(encoding="utf-8") as handle:
            airspeed = json.load(handle)
        if airspeed.get("best_overrides"):
            base_learn = base_learn.with_overrides(**airspeed["best_overrides"])
        else:
            base_learn = base_learn.with_overrides(airspeed_first_guidance=True)
    elif args.airspeed_first:
        base_learn = base_learn.with_overrides(airspeed_first_guidance=True)
    elif args.energy_aware and energy_path.exists():
        with energy_path.open(encoding="utf-8") as handle:
            energy = json.load(handle)
        if energy.get("best_overrides"):
            base_learn = base_learn.with_overrides(**energy["best_overrides"])
        else:
            base_learn = base_learn.with_overrides(energy_aware_guidance=True)
    elif args.energy_aware:
        base_learn = base_learn.with_overrides(energy_aware_guidance=True)
    elif args.use_stability_config and stability_path.exists():
        with stability_path.open(encoding="utf-8") as handle:
            stability = json.load(handle)
        if stability.get("best_overrides"):
            base_learn = base_learn.with_overrides(**stability["best_overrides"])
    elif stage_config_path.exists():
        cfg_cur, cfg_learn, _, _, _ = load_stage_strategy_config(stage_config_path)
        base_cur = cfg_cur
        base_learn = cfg_learn

    best: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = []
    for level_name, cur_overrides, learn_overrides in build_ease_ladder(args.stage):
        curriculum = base_cur.with_overrides(**cur_overrides)
        learnability = base_learn.with_overrides(**learn_overrides)
        metrics = eval_teacher_config(args.stage, curriculum, learnability, args.seeds, args.base_seed)
        passed = check_teacher_gate(args.stage, metrics)
        row = {
            "level": level_name,
            "metrics": metrics,
            "teacher_passed": passed,
            "curriculum_overrides": cur_overrides,
            "learnability_overrides": learn_overrides,
        }
        attempts.append(row)
        score = metrics["mean_captured"] - 2.0 * metrics["crash_rate"]
        if best is None or score > best["score"]:
            best = {**row, "score": score, "curriculum": curriculum, "learnability": learnability}
        if passed:
            break

    assert best is not None
    save_stage_strategy_config(
        strategy_config_path(args.stage),
        stage=args.stage,
        curriculum=best["curriculum"],
        learnability=best["learnability"],
        reward=DEFAULT_REWARD_STRATEGY,
        action=DEFAULT_ACTION_STRATEGY,
        teacher_passed=bool(best["teacher_passed"]),
        teacher_metrics=best["metrics"],
        ease_notes=[a["level"] for a in attempts],
    )
    summary = {
        "stage": args.stage,
        "teacher_passed": bool(best["teacher_passed"]),
        "best_level": best["level"],
        "best_metrics": best["metrics"],
        "attempts": attempts,
        "config_path": str(strategy_config_path(args.stage)),
    }
    teacher_summary_path(args.stage).parent.mkdir(parents=True, exist_ok=True)
    with teacher_summary_path(args.stage).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"=== Teacher Search ({args.stage}) ===")
    print(f"Best level: {best['level']}")
    print(f"Mean captured: {best['metrics']['mean_captured']:.2f}")
    print(f"Crash rate: {best['metrics']['crash_rate']:.2f}")
    print(f"Teacher passed: {best['teacher_passed']}")
    print(f"Config: {strategy_config_path(args.stage)}")
    return 0 if best["teacher_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
