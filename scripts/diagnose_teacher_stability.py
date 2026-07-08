"""Hidden instability diagnostic scenes (TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    compute_path_length_m,
    get_randomized_stage_curriculum,
    load_demo_config,
    make_randomized_stage_env,
)
from rl_benchmark_env.learnability_config import get_demo_3wp_learnability  # noqa: E402

SUMMARY_JSON = OUTPUT_DIR / "logs" / "teacher_stability_diagnostic_summary.json"
DIAG_CSV = OUTPUT_DIR / "logs" / "teacher_stability_diagnostic.csv"
PLOTS_DIR = OUTPUT_DIR / "plots"
CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"


@dataclass
class StabilityScene:
    scene_id: str
    fixed_waypoints: list[tuple[float, float]]
    max_steps: int = 4000
    capture_radius: float = 220.0
    defer_steps: int = 0
    continuation_target: tuple[float, float] | None = None


def build_scenes() -> list[StabilityScene]:
    return [
        StabilityScene(
            "single_wp_east_continue",
            [(300.0, 0.0)],
            defer_steps=1000,
            continuation_target=(900.0, 0.0),
        ),
        StabilityScene(
            "single_wp_north_continue",
            [(0.0, 300.0)],
            defer_steps=1000,
            continuation_target=(0.0, 900.0),
        ),
        StabilityScene("long_wp_east", [(1200.0, 0.0)], max_steps=6000),
        StabilityScene("long_wp_north", [(0.0, 1200.0)], max_steps=6000),
    ]


def load_base_learnability():
    if CONFIG_JSON.exists():
        _, learn, _ = load_demo_config(CONFIG_JSON)
        return learn
    return get_demo_3wp_learnability(
        initial_heading_offset_range_deg=(0.0, 0.0),
        post_capture_hold_steps=5,
    )


def run_episode(scene: StabilityScene, seed: int, learnability) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    wx, wy = scene.fixed_waypoints[0]
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=1,
        x_ranges_m=((wx - 1.0, wx + 1.0),),
        y_ranges_m=((wy - 1.0, wy + 1.0),),
        capture_radius_m=scene.capture_radius,
        max_steps=scene.max_steps,
    )
    env = make_randomized_stage_env(
        "easy",
        mode="teacher",
        curriculum=curriculum,
        learnability=learnability,
        diagnostic_mode=True,
    )
    options: dict[str, Any] = {"fixed_waypoints": scene.fixed_waypoints}
    if scene.defer_steps > 0:
        options["defer_mission_termination_steps"] = scene.defer_steps
    if scene.continuation_target:
        options["continuation_target_xy"] = scene.continuation_target

    obs, info = env.reset(seed=seed, options=options)
    trace_rows: list[dict[str, Any]] = []
    trajectory_x = [float(info["local_x_m"])]
    trajectory_y = [float(info["local_y_m"])]
    zero = np.zeros(3, dtype=np.float32)
    captured_step: int | None = None
    crashed = False
    step_idx = 0
    terminated = truncated = False

    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(zero)
        step_idx += 1
        adapter = info.get("adapter_info") or {}
        if captured_step is None and int(info["captured_count"]) >= 1:
            captured_step = step_idx
        crashed = crashed or bool(info.get("unsafe_termination", False))
        trajectory_x.append(float(info["local_x_m"]))
        trajectory_y.append(float(info["local_y_m"]))
        trace_rows.append(
            {
                "step": step_idx,
                "local_x_m": float(info["local_x_m"]),
                "local_y_m": float(info["local_y_m"]),
                "altitude_ft": float(info.get("altitude_ft", 0)),
                "speed_kts": float(info.get("speed_kts", 0)),
                "roll_deg": float(info.get("roll_deg", 0)),
                "pitch_deg": float(info.get("pitch_deg", 0)),
                "captured_count": int(info["captured_count"]),
                "unsafe": int(bool(info.get("unsafe_state", False))),
                "defer_steps_remaining": int(info.get("defer_steps_remaining", 0)),
            }
        )

    post_capture_crashed = False
    if captured_step is not None:
        for row in trace_rows:
            if row["step"] > captured_step and row["unsafe"]:
                post_capture_crashed = True
                break

    episode = {
        "scene": scene.scene_id,
        "seed": seed,
        "captured": int(info["captured_count"]) >= 1,
        "captured_step": captured_step or -1,
        "crashed": int(crashed),
        "post_capture_crashed": int(post_capture_crashed),
        "timeout": int(info.get("timeout_termination", False)),
        "defer_completed": int(scene.defer_steps > 0 and not crashed and captured_step is not None),
        "passed": int(
            (info["captured_count"] >= 1)
            and (not post_capture_crashed if scene.defer_steps > 0 else not crashed)
            and not info.get("timeout_termination", False)
        ),
        "final_distance": float(info.get("distance_to_waypoint_m", 0)),
        "path_length": compute_path_length_m({"trajectory_x": trajectory_x, "trajectory_y": trajectory_y}),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "trace_rows": trace_rows,
        "waypoints": scene.fixed_waypoints,
        "capture_radius_m": scene.capture_radius,
    }
    env.close()
    return episode, trace_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_episode(episode: dict[str, Any], trace_rows: list[dict[str, Any]]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sid = episode["scene"]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(episode["trajectory_x"], episode["trajectory_y"], "-b", linewidth=2)
    for idx, (wx, wy) in enumerate(episode["waypoints"], start=1):
        ax.scatter([wx], [wy], c="orange", s=100, marker="s")
        ax.add_patch(plt.Circle((wx, wy), episode["capture_radius_m"], fill=False, linestyle="--", color="gray", alpha=0.5))
        ax.annotate(f"WP{idx}", (wx, wy), xytext=(6, 6), textcoords="offset points")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{sid} | passed={episode['passed']}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_stability_{sid}_trajectory.png", dpi=150)
    plt.close(fig)

    if trace_rows:
        steps = [r["step"] for r in trace_rows]
        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        for ax, field, label in zip(
            axes,
            ["altitude_ft", "speed_kts", "roll_deg", "pitch_deg"],
            ["Altitude (ft)", "Speed (kts)", "Roll (deg)", "Pitch (deg)"],
        ):
            ax.plot(steps, [r[field] for r in trace_rows], "-b")
            if episode["captured_step"] > 0:
                ax.axvline(episode["captured_step"], color="red", linestyle="--", label="capture")
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Step")
        fig.suptitle(f"{sid} state")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"teacher_stability_{sid}_state.png", dpi=150)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hidden teacher stability diagnostic")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    args = parser.parse_args()

    learnability = load_base_learnability()
    all_eps: list[dict[str, Any]] = []
    scene_stats: dict[str, dict[str, float]] = {}

    for scene in build_scenes():
        scene_eps: list[dict[str, Any]] = []
        for i in range(args.seeds):
            seed = args.base_seed + i
            episode, trace_rows = run_episode(scene, seed, learnability)
            write_csv(OUTPUT_DIR / "logs" / f"teacher_stability_trace_{scene.scene_id}_{seed}.csv", trace_rows)
            row = {k: v for k, v in episode.items() if k not in ("trajectory_x", "trajectory_y", "trace_rows", "waypoints")}
            scene_eps.append(row)
            all_eps.append(row)
        if scene_eps:
            plot_episode(
                {**episode, "trajectory_x": episode["trajectory_x"], "trajectory_y": episode["trajectory_y"], "waypoints": episode["waypoints"]},
                trace_rows,
            )
        scene_stats[scene.scene_id] = {
            "pass_rate": float(np.mean([e["passed"] for e in scene_eps])),
            "crash_rate": float(np.mean([e["crashed"] for e in scene_eps])),
            "post_capture_crash_rate": float(np.mean([e["post_capture_crashed"] for e in scene_eps])),
        }

    write_csv(DIAG_CSV, all_eps)
    summary = {"scene_stats": scene_stats, "episodes": len(all_eps)}
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("=== Teacher Stability Diagnostic ===")
    for sid, stats in scene_stats.items():
        print(f"{sid}: pass={stats['pass_rate']:.2f} crash={stats['crash_rate']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
