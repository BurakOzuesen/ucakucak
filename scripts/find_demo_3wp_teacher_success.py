"""Find first teacher 3/3 success on demo_3wp env (TASK-DEMO-FINAL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    default_demo_curriculum,
    make_demo_env,
    run_demo_episode,
    save_demo_config,
)
from demo_viz_utils import (  # noqa: E402
    generate_replay_gif,
    plot_demo_distance,
    plot_demo_trajectory,
)
from capture_audit_utils import write_trace_csv  # noqa: E402
from rl_benchmark_env.learnability_config import get_demo_3wp_learnability  # noqa: E402

CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"
TRACE_CSV = OUTPUT_DIR / "logs" / "demo_3wp_teacher_success_trace.csv"
TRAJ_PLOT = OUTPUT_DIR / "plots" / "demo_3wp_teacher_success_trajectory.png"
DIST_PLOT = OUTPUT_DIR / "plots" / "demo_3wp_teacher_success_distance.png"
REPLAY_GIF = OUTPUT_DIR / "plots" / "demo_3wp_teacher_success_replay.gif"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "demo_3wp_teacher_search_summary.json"


def build_ease_ladder() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    base_learn = get_demo_3wp_learnability()
    ladder: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("L0_user_spec", {}, {}),
        (
            "L1_collinear_tight",
            {
                "max_steps": 4500,
                "capture_radius_m": 220.0,
                "y_range_m": (-25.0, 25.0),
                "x_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
            },
            {},
        ),
        (
            "L2_collinear_slow",
            {
                "max_steps": 5000,
                "capture_radius_m": 220.0,
                "y_range_m": (-25.0, 25.0),
                "x_ranges_m": ((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
            },
            {"teacher_cruise_speed_kts": 85.0},
        ),
        (
            "L3_ultra_collinear",
            {
                "max_steps": 5000,
                "capture_radius_m": 220.0,
                "y_range_m": (-15.0, 15.0),
                "x_ranges_m": ((295.0, 305.0), (595.0, 605.0), (895.0, 905.0)),
            },
            {
                "teacher_cruise_speed_kts": 85.0,
                "max_target_heading_change_deg_per_step": 1.2,
            },
        ),
    ]
    return ladder


def search_teacher(
    max_episodes_per_level: int,
    base_seed: int,
) -> tuple[dict[str, Any], list[str]]:
    ease_notes: list[str] = []
    for level_name, cur_overrides, learn_overrides in build_ease_ladder():
        curriculum = default_demo_curriculum(**cur_overrides)
        learnability = get_demo_3wp_learnability(**learn_overrides)
        if cur_overrides or learn_overrides:
            ease_notes.append(f"{level_name}: curriculum={cur_overrides}, learnability={learn_overrides}")

        env = make_demo_env(curriculum, learnability, mode="teacher")
        try:
            for ep in range(max_episodes_per_level):
                seed = base_seed + ep
                trace_rows: list[dict[str, Any]] = []
                result = run_demo_episode(
                    env,
                    seed,
                    policy="teacher",
                    episode_index=ep,
                    trace_rows=trace_rows,
                )
                result["trace_rows"] = trace_rows
                result["level"] = level_name
                if result["captured_count"] >= 3:
                    result["heading_offset_deg"] = result.get("heading_offset_deg")
                    return result, ease_notes
        finally:
            env.close()

    raise RuntimeError("Teacher could not achieve 3/3 within ease ladder.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Find demo_3wp teacher 3/3 success")
    parser.add_argument("--max-episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=0)
    args = parser.parse_args()

    result, ease_notes = search_teacher(args.max_episodes, args.base_seed)
    trace_rows = result.pop("trace_rows")

    level_name = result.get("level", "L0_user_spec")
    curriculum = default_demo_curriculum()
    learnability = get_demo_3wp_learnability()
    for name, cur_o, learn_o in build_ease_ladder():
        if name == level_name:
            curriculum = default_demo_curriculum(**cur_o)
            learnability = get_demo_3wp_learnability(**learn_o)
            break

    write_trace_csv(TRACE_CSV, trace_rows)
    plot_demo_trajectory(result, TRAJ_PLOT, title="Teacher 3/3 Success", trace_rows=trace_rows)
    plot_demo_distance(result, DIST_PLOT, title="Teacher 3/3 Distance Profile")
    generate_replay_gif(result, trace_rows, REPLAY_GIF)

    save_demo_config(
        CONFIG_JSON,
        curriculum,
        learnability,
        demo_seed=int(result["seed"]),
        teacher_success=True,
        ease_notes=ease_notes,
        fixed_waypoints=[(float(x), float(y)) for x, y in result["waypoints"]],
        demo_heading_offset_deg=float(result.get("heading_offset_deg", 0.0)),
    )

    summary = {
        "teacher_success": True,
        "success_seed": result["seed"],
        "success_level": level_name,
        "captured_count": result["captured_count"],
        "episode_length": result["episode_length"],
        "final_distance_m": result["final_distance"],
        "capture_events": [
            {
                "wp": int(e["waypoint_index"]) + 1,
                "step": int(e["step"]),
                "distance_m": float(e["distance_to_waypoint_m"]),
            }
            for e in result["capture_events"]
        ],
        "ease_notes": ease_notes,
        "config_path": str(CONFIG_JSON),
        "trace_csv": str(TRACE_CSV),
        "trajectory_plot": str(TRAJ_PLOT),
        "replay_gif": str(REPLAY_GIF),
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Demo 3WP Teacher Search ===")
    print(f"Teacher 3/3 found: yes (seed={result['seed']}, level={level_name})")
    print(f"Episode length: {result['episode_length']}")
    print(f"Final distance: {result['final_distance']:.1f} m")
    print(f"Config: {CONFIG_JSON}")
    print(f"Trajectory: {TRAJ_PLOT}")
    print(f"Replay GIF: {REPLAY_GIF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
