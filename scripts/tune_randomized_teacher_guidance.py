"""Guidance parameter sweep for randomized teacher (TASK-RL-RANDOMIZED-TEACHER-REPAIR)."""

from __future__ import annotations

import argparse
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
    run_demo_episode,
    save_stage_strategy_config,
)
from randomized_3wp_utils import strategy_config_path  # noqa: E402
from rl_benchmark_env.strategy_config import DEFAULT_ACTION_STRATEGY, DEFAULT_REWARD_STRATEGY  # noqa: E402


def eval_config(stage: str, curriculum, learnability, seeds: int, base_seed: int) -> dict[str, float]:
    env = make_randomized_stage_env(stage, mode="teacher", curriculum=curriculum, learnability=learnability)
    results = []
    try:
        for i in range(seeds):
            results.append(run_demo_episode(env, base_seed + i, policy="teacher", episode_index=i))
    finally:
        env.close()
    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in results])),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in results])),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
        "max_captured": float(np.max([r["captured_count"] for r in results])),
    }


def build_grid(focused: bool) -> list[tuple]:
    if focused:
        return list(
            product(
                [True, False],
                [0.5, 0.8],
                [25, 50],
                [90.0],
                [600, 800],
            )
        )
    return list(
        product(
            [True, False],
            [0.5, 0.8, 1.0],
            [10, 25, 50],
            [85.0, 90.0, 95.0],
            [600, 800],
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune teacher guidance for randomized stage")
    parser.add_argument("--stage", default="easy_northbound", choices=["easy", "easy_northbound", "medium", "full"])
    parser.add_argument("--seeds", type=int, default=5, help="Seeds per grid config during sweep")
    parser.add_argument("--validate-seeds", type=int, default=20, help="Seeds for final best-config validation")
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--focused", action="store_true", help="Smaller grid (Case2 WP transition tuning)")
    args = parser.parse_args()

    curriculum = get_randomized_stage_curriculum(args.stage)
    base_learn = get_randomized_stage_learnability(args.stage)
    ranked: list[dict[str, Any]] = []

    grid = build_grid(args.focused)
    for idx, (use_pp, rate, hold, speed, grace) in enumerate(grid):
        learn = base_learn.with_overrides(
            use_pure_pursuit=use_pp,
            max_target_heading_change_deg_per_step=rate,
            post_capture_hold_steps=hold,
            teacher_cruise_speed_kts=speed,
            recovery_grace_steps=grace,
        )
        metrics = eval_config(args.stage, curriculum, learn, args.seeds, args.base_seed + idx * 100)
        score = metrics["mean_captured"] - 2.0 * metrics["crash_rate"]
        ranked.append(
            {
                "variant_id": idx,
                "score": score,
                "metrics": metrics,
                "learnability": {
                    "use_pure_pursuit": use_pp,
                    "max_target_heading_change_deg_per_step": rate,
                    "post_capture_hold_steps": hold,
                    "teacher_cruise_speed_kts": speed,
                    "recovery_grace_steps": grace,
                },
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    best = ranked[0]
    best_learn = base_learn.with_overrides(**best["learnability"])
    validated = eval_config(args.stage, curriculum, best_learn, args.validate_seeds, args.base_seed + 9999)
    teacher_passed = check_teacher_gate(args.stage, validated)

    save_stage_strategy_config(
        strategy_config_path(args.stage),
        stage=args.stage,
        curriculum=curriculum,
        learnability=best_learn,
        reward=DEFAULT_REWARD_STRATEGY,
        action=DEFAULT_ACTION_STRATEGY,
        teacher_passed=teacher_passed,
        teacher_metrics=validated,
        ease_notes=[f"guidance_tune_v{best['variant_id']}", f"sweep_seeds={args.seeds}"],
    )

    out = {
        "stage": args.stage,
        "best_variant_id": best["variant_id"],
        "best_score": best["score"],
        "sweep_metrics": best["metrics"],
        "validated_metrics": validated,
        "teacher_passed": teacher_passed,
        "top_5": ranked[:5],
        "config_path": str(strategy_config_path(args.stage)),
    }
    out_path = ROOT / "outputs" / "logs" / f"randomized_3wp_{args.stage}_guidance_tune.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)

    print(f"=== Guidance Tune ({args.stage}) ===")
    print(f"Best sweep score: {best['score']:.3f}")
    print(f"Sweep mean captured: {best['metrics']['mean_captured']:.2f}")
    print(f"Validated ({args.validate_seeds} seeds) mean: {validated['mean_captured']:.2f}")
    print(f"Validated crash rate: {validated['crash_rate']:.2f}")
    print(f"Teacher passed: {teacher_passed}")
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
