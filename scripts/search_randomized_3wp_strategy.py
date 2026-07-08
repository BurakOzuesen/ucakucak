"""Grid search for reward/guidance strategy on randomized 3WP stages."""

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
    load_stage_strategy_config,
    make_randomized_stage_env,
    run_demo_episode,
    save_stage_strategy_config,
)
from randomized_3wp_utils import strategy_config_path  # noqa: E402
from rl_benchmark_env.strategy_config import (  # noqa: E402
    ActionStrategyParams,
    DEFAULT_ACTION_STRATEGY,
    DEFAULT_REWARD_STRATEGY,
    RewardStrategyParams,
)


def teacher_score(metrics: dict[str, float]) -> float:
    return (
        metrics["mean_captured"]
        - 2.0 * metrics["crash_rate"]
        - 0.001 * metrics.get("mean_final_distance", 0.0)
    )


def eval_config(
    stage: str,
    curriculum,
    learnability,
    reward: RewardStrategyParams,
    action: ActionStrategyParams,
    seeds: int,
    base_seed: int,
) -> dict[str, float]:
    env = make_randomized_stage_env(
        stage,
        mode="teacher",
        curriculum=curriculum,
        learnability=learnability,
        reward_strategy=reward,
        action_strategy=action,
    )
    results = []
    try:
        for i in range(seeds):
            results.append(run_demo_episode(env, base_seed + i, policy="teacher", episode_index=i))
    finally:
        env.close()
    captured = [r["captured_count"] for r in results]
    return {
        "mean_captured": float(np.mean(captured)),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in results])),
        "mean_final_distance": float(np.nanmean([r["final_distance"] for r in results])),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in results])),
    }


def build_grid() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for progress_coef, hold_steps, heading_rate, use_pp in product(
        [0.08, 0.12, 0.16],
        [0, 5, 10],
        [0.8, 1.0, 1.2],
        [False, True],
    ):
        configs.append(
            {
                "reward": {"distance_progress_coef": progress_coef},
                "learnability": {
                    "post_capture_hold_steps": hold_steps,
                    "max_target_heading_change_deg_per_step": heading_rate,
                    "use_pure_pursuit": use_pp,
                },
            }
        )
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Search randomized 3WP strategy configs")
    parser.add_argument("--stage", required=True, choices=["easy", "easy_northbound", "medium", "full"])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-configs", type=int, default=24)
    args = parser.parse_args()

    cfg_path = strategy_config_path(args.stage)
    if cfg_path.exists():
        curriculum, learnability, reward, action, meta = load_stage_strategy_config(cfg_path)
    else:
        from demo_env_utils import get_randomized_stage_curriculum, get_randomized_stage_learnability

        curriculum = get_randomized_stage_curriculum(args.stage)
        learnability = get_randomized_stage_learnability(args.stage)
        reward = DEFAULT_REWARD_STRATEGY
        action = DEFAULT_ACTION_STRATEGY
        meta = {}

    ranked: list[dict[str, Any]] = []
    for idx, variant in enumerate(build_grid()[: args.max_configs]):
        r = reward.with_overrides(**variant.get("reward", {}))
        l = learnability.with_overrides(**variant.get("learnability", {}))
        metrics = eval_config(args.stage, curriculum, l, r, action, args.seeds, args.base_seed + idx * 1000)
        ranked.append(
            {
                "variant_id": idx,
                "score": teacher_score(metrics),
                "metrics": metrics,
                "reward_overrides": variant.get("reward", {}),
                "learnability_overrides": variant.get("learnability", {}),
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    top = ranked[: args.top_k]
    best = top[0]
    best_reward = reward.with_overrides(**best.get("reward_overrides", {}))
    best_learn = learnability.with_overrides(**best.get("learnability_overrides", {}))

    save_stage_strategy_config(
        cfg_path,
        stage=args.stage,
        curriculum=curriculum,
        learnability=best_learn,
        reward=best_reward,
        action=action,
        teacher_passed=meta.get("teacher_passed", False),
        teacher_metrics=best["metrics"],
        ease_notes=meta.get("ease_notes", []) + [f"strategy_search_top_{best['variant_id']}"],
    )

    out = {
        "stage": args.stage,
        "top_k": top,
        "best_variant_id": best["variant_id"],
        "best_score": best["score"],
        "config_path": str(cfg_path),
    }
    out_path = ROOT / "outputs" / "logs" / f"randomized_3wp_{args.stage}_strategy_search.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)

    print(f"=== Strategy Search ({args.stage}) ===")
    print(f"Best score: {best['score']:.3f}")
    print(f"Mean captured: {best['metrics']['mean_captured']:.2f}")
    print(f"Config: {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
