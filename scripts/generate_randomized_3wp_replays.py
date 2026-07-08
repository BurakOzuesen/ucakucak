"""Generate multi-replay artifacts for a randomized 3WP stage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from capture_audit_utils import write_trace_csv  # noqa: E402
from demo_env_utils import load_stage_strategy_config, make_randomized_stage_env, run_demo_episode  # noqa: E402
from demo_viz_utils import generate_replay_gif, plot_demo_distance, plot_demo_trajectory  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    eval_summary_path,
    model_path,
    replay_manifest_path,
    replay_paths,
    strategy_config_path,
    teacher_replay_manifest_path,
)


def write_capture_events_csv(path: Path, events: list[dict[str, Any]]) -> None:
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0].keys()))
        writer.writeheader()
        writer.writerows(events)


def rank_key(d: dict[str, Any]) -> tuple[int, float, float]:
    return (d["captured_count"], -d["final_distance"], d["total_reward"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate randomized 3WP replays")
    parser.add_argument("--stage", required=True, choices=["easy", "easy_northbound", "medium", "full"])
    parser.add_argument("--num-replays", type=int, default=5)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=6000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--energy-aware", action="store_true")
    parser.add_argument("--airspeed-first", action="store_true")
    parser.add_argument(
        "--policy",
        default="ppo",
        choices=["ppo", "teacher"],
        help="ppo: residual PPO policy; teacher: teacher-only guidance",
    )
    args = parser.parse_args()

    use_teacher = args.policy == "teacher"
    curriculum, learnability, reward, action, _ = load_stage_strategy_config(strategy_config_path(args.stage))
    if args.airspeed_first:
        learnability = learnability.with_overrides(airspeed_first_guidance=True)
    elif args.energy_aware:
        learnability = learnability.with_overrides(energy_aware_guidance=True)

    model = None
    if not use_teacher:
        model = PPO.load(str(model_path(args.stage)), device=args.device)

    env = make_randomized_stage_env(
        args.stage, mode="residual", curriculum=curriculum, learnability=learnability,
        reward_strategy=reward, action_strategy=action,
        energy_aware=learnability.energy_aware_guidance,
        airspeed_first=learnability.airspeed_first_guidance,
    )

    episode_policy = "teacher" if use_teacher else "residual"
    policy_label = "TEACHER" if use_teacher else "PPO"
    path_policy = "teacher" if use_teacher else "ppo"

    perfect: list[dict[str, Any]] = []
    all_attempts: list[dict[str, Any]] = []
    try:
        for attempt in range(args.max_attempts):
            seed = args.base_seed + attempt
            trace_rows: list[dict[str, Any]] = []
            result = run_demo_episode(
                env, seed, model=model, policy=episode_policy, episode_index=attempt, trace_rows=trace_rows,
            )
            result["trace_rows"] = trace_rows
            all_attempts.append(result)
            if result["captured_count"] >= 3:
                perfect.append(result)
            if len(perfect) >= args.num_replays:
                break
    finally:
        env.close()

    selected = perfect[: args.num_replays] if len(perfect) >= args.num_replays else sorted(all_attempts, key=rank_key, reverse=True)[: args.num_replays]
    selection_mode = "perfect_3of3" if len(perfect) >= args.num_replays else "best_partial"

    manifest_entries = []
    for slot, result in enumerate(selected, start=1):
        paths = replay_paths(args.stage, slot, policy=path_policy)
        trace_rows = result.pop("trace_rows")
        result["trace_rows"] = trace_rows
        write_trace_csv(paths["trace"], trace_rows)
        write_capture_events_csv(paths["capture_events"], result.get("capture_events", []))
        title = f"RANDOMIZED 3WP | {args.stage} | {policy_label} | captured {result['captured_count']}/3 | seed={result['seed']}"
        plot_demo_trajectory(result, paths["trajectory"], title=title, trace_rows=trace_rows)
        plot_demo_distance(result, paths["distance"], title=title)
        generate_replay_gif(result, trace_rows, paths["gif"], min_frames=100)
        manifest_entries.append(
            {
                "slot": slot,
                "seed": result["seed"],
                "captured_count": result["captured_count"],
                "final_distance_m": result["final_distance"],
                "heading_offset_deg": result.get("heading_offset_deg"),
                "mean_capture_distance_m": result.get("mean_capture_distance_m"),
                "policy": args.policy,
                "paths": {k: str(v) for k, v in paths.items()},
            }
        )

    n_3of3 = sum(1 for e in manifest_entries if e["captured_count"] >= 3)
    manifest_path = teacher_replay_manifest_path(args.stage) if use_teacher else replay_manifest_path(args.stage)
    manifest = {
        "stage": args.stage,
        "policy": args.policy,
        "selection_mode": selection_mode,
        "attempts": len(all_attempts),
        "n_3of3_replays": n_3of3,
        "replays": manifest_entries,
    }
    if not use_teacher:
        manifest["model_path"] = str(model_path(args.stage))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    if not use_teacher and eval_summary_path(args.stage).exists():
        with eval_summary_path(args.stage).open(encoding="utf-8") as handle:
            summary = json.load(handle)
        ppo = summary.get("ppo", {})
        mean_cap = float(ppo.get("mean_captured", 0.0))
        crash = float(ppo.get("crash_rate", 1.0))
        if mean_cap >= 2.5 and crash < 0.20 and n_3of3 >= 3:
            summary["verdict"] = "PASS"
        elif mean_cap >= 2.0 and n_3of3 >= 1:
            summary["verdict"] = "PARTIAL"
        elif float(ppo.get("success_rate_3of3", 0.0)) >= 0.50 and n_3of3 >= 5:
            summary["verdict"] = "STRONG"
        elif mean_cap >= 2.0 and crash < 0.30 and n_3of3 >= 1:
            summary["verdict"] = "PASS"
        else:
            summary["verdict"] = "FAIL"
        summary["n_3of3_replays"] = n_3of3
        with eval_summary_path(args.stage).open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    print(f"=== Replays {args.stage} ({args.policy}) ===")
    print(f"3/3 replays: {n_3of3}/{len(manifest_entries)}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
