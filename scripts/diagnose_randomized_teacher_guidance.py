"""Teacher/guidance diagnostic for randomized 3WP (TASK-RL-RANDOMIZED-TEACHER-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from rl_benchmark_env.curriculum_config import CurriculumParams, get_curriculum_params  # noqa: E402
from rl_benchmark_env.learnability_config import get_demo_3wp_learnability, learnability_from_dict  # noqa: E402

SUMMARY_JSON = OUTPUT_DIR / "logs" / "teacher_guidance_diagnostic_summary.json"
DIAG_CSV = OUTPUT_DIR / "logs" / "teacher_guidance_diagnostic.csv"
PLOTS_DIR = OUTPUT_DIR / "plots"
CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"

PASS_CAPTURED = 1.0  # single WP scenes
PASS_THREE_WP = 2.5


@dataclass
class DiagnosticScene:
    scene_id: str
    fixed_waypoints: list[tuple[float, float]] | None
    curriculum_mode: str
    curriculum: CurriculumParams | None = None
    random_sample: bool = False


def build_scenes() -> list[DiagnosticScene]:
    northbound_cur = get_curriculum_params("demo_3wp_randomized_easy_northbound")
    easy_cur = get_randomized_stage_curriculum("easy")
    return [
        DiagnosticScene("single_wp_north", [(0.0, 300.0)], "demo_3wp_randomized_easy"),
        DiagnosticScene("single_wp_east", [(300.0, 0.0)], "demo_3wp_randomized_easy"),
        DiagnosticScene("single_wp_south", [(0.0, -300.0)], "demo_3wp_randomized_easy"),
        DiagnosticScene("single_wp_west", [(-300.0, 0.0)], "demo_3wp_randomized_easy"),
        DiagnosticScene(
            "three_wp_north",
            [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)],
            "demo_3wp_randomized_easy",
        ),
        DiagnosticScene(
            "three_wp_east",
            [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)],
            "demo_3wp_randomized_easy",
        ),
        DiagnosticScene(
            "randomized_easy_x_current",
            None,
            "demo_3wp_randomized_easy",
            curriculum=easy_cur,
            random_sample=True,
        ),
        DiagnosticScene(
            "randomized_easy_y_northbound",
            None,
            "demo_3wp_randomized_easy_northbound",
            curriculum=northbound_cur,
            random_sample=True,
        ),
    ]


def load_base_learnability():
    if CONFIG_JSON.exists():
        _, learn, _ = load_demo_config(CONFIG_JSON)
        return learn
    return get_demo_3wp_learnability(
        initial_heading_offset_range_deg=(0.0, 0.0),
        post_capture_hold_steps=5,
    )


def expected_bearing_deg(dx: float, dy: float) -> float:
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def run_episode(
    scene: DiagnosticScene,
    seed: int,
    learnability,
    max_steps: int,
    capture_radius: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_wp = len(scene.fixed_waypoints) if scene.fixed_waypoints else 3
    if scene.fixed_waypoints and n_wp == 1:
        wx, wy = scene.fixed_waypoints[0]
        base = get_randomized_stage_curriculum("easy")
        curriculum = base.with_overrides(
            n_waypoints=1,
            x_ranges_m=((wx - 1.0, wx + 1.0),),
            y_ranges_m=((wy - 1.0, wy + 1.0),),
            capture_radius_m=capture_radius,
            max_steps=max_steps,
        )
        stage = "easy"
    elif scene.curriculum_mode == "demo_3wp_randomized_easy_northbound":
        curriculum = (scene.curriculum or get_curriculum_params("demo_3wp_randomized_easy_northbound")).with_overrides(
            capture_radius_m=capture_radius,
            max_steps=max_steps,
        )
        stage = "easy_northbound"
    else:
        curriculum = (scene.curriculum or get_randomized_stage_curriculum("easy")).with_overrides(
            capture_radius_m=capture_radius,
            max_steps=max_steps,
            n_waypoints=n_wp,
        )
        stage = "easy"

    env = make_randomized_stage_env(
        stage,
        mode="teacher",
        curriculum=curriculum,
        learnability=learnability,
        diagnostic_mode=True,
    )

    options: dict[str, Any] = {}
    if scene.fixed_waypoints:
        options["fixed_waypoints"] = scene.fixed_waypoints

    obs, info = env.reset(seed=seed, options=options or None)
    waypoints = list(info["waypoints"])
    wp0 = waypoints[0]
    expected_init_bearing = expected_bearing_deg(wp0[0], wp0[1])

    trace_rows: list[dict[str, Any]] = []
    trajectory_x = [float(info["local_x_m"])]
    trajectory_y = [float(info["local_y_m"])]
    min_alt = float("inf")
    min_speed = float("inf")
    max_roll = 0.0
    zero = np.zeros(3, dtype=np.float32)

    terminated = truncated = False
    crashed = False
    step_idx = 0
    prev_commanded = float(env._commanded_heading_deg)

    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(zero)
        step_idx += 1
        adapter = info.get("adapter_info") or {}
        commanded = float(info.get("commanded_heading_deg", env._commanded_heading_deg))
        commanded_delta = commanded - prev_commanded
        prev_commanded = commanded

        roll = float(info.get("roll_deg", 0.0))
        alt = float(info.get("altitude_ft", 0.0))
        spd = float(info.get("speed_kts", 0.0))
        min_alt = min(min_alt, alt)
        min_speed = min(min_speed, spd)
        max_roll = max(max_roll, abs(roll))
        crashed = crashed or bool(info.get("unsafe_termination", False))

        trajectory_x.append(float(info["local_x_m"]))
        trajectory_y.append(float(info["local_y_m"]))

        trace_rows.append(
            {
                "step": step_idx,
                "sim_time_sec": float(info.get("sim_time_sec", 0.0)),
                "local_x_m": float(info["local_x_m"]),
                "local_y_m": float(info["local_y_m"]),
                "active_wp_index": int(info["active_waypoint_index"]),
                "wp_x_m": float(info.get("wp_x_m", 0.0)),
                "wp_y_m": float(info.get("wp_y_m", 0.0)),
                "dx_m": float(info.get("dx_m", 0.0)),
                "dy_m": float(info.get("dy_m", 0.0)),
                "target_bearing_deg": float(info.get("target_bearing_deg", 0.0)),
                "current_heading_deg": float(info.get("current_heading_deg", 0.0)),
                "heading_error_deg": float(info.get("bearing_error_deg", 0.0)),
                "target_heading_deg": float(info.get("target_heading_deg", 0.0)),
                "commanded_heading_deg": commanded,
                "commanded_heading_delta_deg": commanded_delta,
                "target_altitude_ft": float(env.target_altitude_ft),
                "target_speed_kts": float(env.target_speed_kts),
                "residual_action_0": 0.0,
                "residual_action_1": 0.0,
                "residual_action_2": 0.0,
                "roll_deg": roll,
                "pitch_deg": float(info.get("pitch_deg", 0.0)),
                "altitude_ft": alt,
                "speed_kts": spd,
                "throttle_cmd": float(adapter.get("throttle_cmd", 0.0)),
                "aileron_cmd": float(adapter.get("aileron_cmd", 0.0)),
                "elevator_cmd": float(adapter.get("elevator_cmd", 0.0)),
                "distance_to_wp": float(info["distance_to_waypoint_m"]),
                "captured_count": int(info["captured_count"]),
                "unsafe": int(bool(info.get("unsafe_state", False))),
                "terminated_reason": info.get("terminated_reason", "none"),
            }
        )

    final_wp_idx = min(int(info["active_waypoint_index"]), len(waypoints) - 1)
    final_wp = waypoints[final_wp_idx]
    final_distance = float(
        np.hypot(float(info["local_x_m"]) - final_wp[0], float(info["local_y_m"]) - final_wp[1])
    )
    total_wp = len(waypoints)
    episode = {
        "scene": scene.scene_id,
        "seed": seed,
        "captured_count": int(info["captured_count"]),
        "all_captured": int(info["captured_count"]) >= total_wp,
        "crashed": int(crashed),
        "timeout": int(info.get("timeout_termination", False)),
        "final_distance": final_distance,
        "path_length": compute_path_length_m({"trajectory_x": trajectory_x, "trajectory_y": trajectory_y}),
        "min_altitude_ft": float(min_alt if min_alt != float("inf") else 0.0),
        "min_speed_kts": float(min_speed if min_speed != float("inf") else 0.0),
        "max_abs_roll_deg": float(max_roll),
        "final_heading_deg": float(info.get("current_heading_deg", 0.0)),
        "final_x_m": float(info["local_x_m"]),
        "final_y_m": float(info["local_y_m"]),
        "expected_initial_bearing_deg": expected_init_bearing,
        "actual_initial_bearing_deg": float(trace_rows[0]["target_bearing_deg"]) if trace_rows else 0.0,
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "waypoints": waypoints,
        "distances": [r["distance_to_wp"] for r in trace_rows],
        "heading_errors": [r["heading_error_deg"] for r in trace_rows],
        "capture_radius_m": capture_radius,
    }
    env.close()
    return episode, trace_rows


def scene_pass_threshold(scene_id: str) -> float:
    if scene_id.startswith("single_wp"):
        return PASS_CAPTURED
    if scene_id.startswith("three_wp"):
        return PASS_THREE_WP
    return 2.0


def scene_passed(episode: dict[str, Any]) -> bool:
    threshold = scene_pass_threshold(episode["scene"])
    return (
        episode["captured_count"] >= threshold
        and not episode["crashed"]
        and not episode["timeout"]
    )


def summarize_scene(episodes: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mean_captured": float(np.mean([e["captured_count"] for e in episodes])),
        "success_rate_3of3": float(np.mean([e["all_captured"] for e in episodes])),
        "crash_rate": float(np.mean([e["crashed"] for e in episodes])),
        "timeout_rate": float(np.mean([e["timeout"] for e in episodes])),
        "pass_rate": float(np.mean([scene_passed(e) for e in episodes])),
    }


def apply_decision_rules(scene_stats: dict[str, dict[str, float]]) -> tuple[str, list[str]]:
    def pass_scene(sid: str) -> bool:
        return scene_stats.get(sid, {}).get("pass_rate", 0.0) >= 0.6

    north = pass_scene("single_wp_north")
    east = pass_scene("single_wp_east")
    three_east = pass_scene("three_wp_east")
    three_north = pass_scene("three_wp_north")
    rand_x = pass_scene("randomized_easy_x_current")
    rand_nb = pass_scene("randomized_easy_y_northbound")

    actions: list[str] = []
    if north and not east:
        case = "Case1_north_pass_east_fail"
        actions = [
            "Use northbound curriculum (demo_3wp_randomized_easy_northbound)",
            "Audit east-axis mapping in plots",
        ]
    elif east and not three_east:
        case = "Case2_east_pass_three_wp_fail"
        actions = [
            "Increase post_capture_hold_steps to 25-50",
            "Reduce max_target_heading_change_deg_per_step to 0.5-0.8",
        ]
    elif not north and not east:
        case = "Case3_both_cardinal_fail"
        actions = [
            "Do not start PPO",
            "Deep guidance adapter / bearing sign audit",
        ]
    elif (north or east) and three_north and three_east and (not rand_x or not rand_nb):
        case = "Case4_cardinal_pass_randomized_fail"
        actions = [
            "Narrow y_range and heading_offset",
            "Prefer easy_northbound curriculum",
        ]
    elif rand_nb and not rand_x:
        case = "Case1_northbound_better"
        actions = ["Adopt easy_northbound as primary easy stage"]
    else:
        case = "Case_mixed"
        actions = ["Run guidance tuning sweep on best-performing scene"]

    return case, actions


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_scene(episode: dict[str, Any], trace_rows: list[dict[str, Any]], scene_id: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    title_base = (
        f"{scene_id} | captured {episode['captured_count']}/{len(episode['waypoints'])} | "
        f"crash={episode['crashed']} timeout={episode['timeout']}"
    )
    radius = float(episode["capture_radius_m"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(episode["trajectory_x"], episode["trajectory_y"], "-b", linewidth=2, label="Path")
    ax.scatter([episode["trajectory_x"][0]], [episode["trajectory_y"][0]], c="green", s=120, label="Start")
    ax.scatter([episode["final_x_m"]], [episode["final_y_m"]], c="red", s=120, marker="X", label="End")
    for idx, (wx, wy) in enumerate(episode["waypoints"], start=1):
        ax.scatter([wx], [wy], c="orange", s=100, marker="s")
        ax.add_patch(plt.Circle((wx, wy), radius, fill=False, linestyle="--", color="gray", alpha=0.5))
        ax.annotate(f"WP{idx}", (wx, wy), xytext=(6, 6), textcoords="offset points")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title_base)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_guidance_{scene_id}_trajectory.png", dpi=150)
    plt.close(fig)

    if trace_rows:
        steps = [r["step"] for r in trace_rows]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, [r["heading_error_deg"] for r in trace_rows], "-r")
        ax.set_title(f"{title_base} — heading error")
        ax.set_xlabel("Step")
        ax.set_ylabel("Heading error (deg)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"teacher_guidance_{scene_id}_heading_error.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, [r["distance_to_wp"] for r in trace_rows], "-b")
        ax.axhline(radius, linestyle="--", color="gray", label="capture radius")
        ax.set_title(f"{title_base} — distance")
        ax.set_xlabel("Step")
        ax.set_ylabel("Distance (m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"teacher_guidance_{scene_id}_distance.png", dpi=150)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose teacher/guidance on cardinal scenes")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--capture-radius", type=float, default=220.0)
    args = parser.parse_args()

    learnability = load_base_learnability()
    scenes = build_scenes()
    all_episodes: list[dict[str, Any]] = []
    scene_stats: dict[str, dict[str, float]] = {}
    best_by_scene: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}

    for scene in scenes:
        scene_eps: list[dict[str, Any]] = []
        for i in range(args.seeds):
            seed = args.base_seed + i
            episode, trace_rows = run_episode(
                scene, seed, learnability, args.max_steps, args.capture_radius
            )
            trace_path = OUTPUT_DIR / "logs" / f"teacher_guidance_trace_{scene.scene_id}_{seed}.csv"
            write_csv(trace_path, trace_rows)
            ep_row = {k: v for k, v in episode.items() if k not in ("trajectory_x", "trajectory_y", "waypoints", "distances", "heading_errors")}
            scene_eps.append(ep_row)
            all_episodes.append(ep_row)
            rank = (episode["captured_count"], -episode["crashed"], -episode["final_distance"])
            if scene.scene_id not in best_by_scene or rank > (
                best_by_scene[scene.scene_id][0]["captured_count"],
                -best_by_scene[scene.scene_id][0]["crashed"],
                -best_by_scene[scene.scene_id][0]["final_distance"],
            ):
                best_by_scene[scene.scene_id] = (episode, trace_rows)
        scene_stats[scene.scene_id] = summarize_scene(scene_eps)

    for scene_id, (episode, trace_rows) in best_by_scene.items():
        plot_scene(episode, trace_rows, scene_id)

    decision_case, recommended_actions = apply_decision_rules(scene_stats)
    bearing_audit = {
        "current_formula": "degrees(atan2(dx_m, dy_m)) % 360  where dx=east, dy=north",
        "alternative_math_atan2_dy_dx": "degrees(atan2(dy_m, dx_m)) % 360  (standard math angle)",
        "heading_error_formula": "((target - current + 180) % 360) - 180",
        "local_x_convention": "east (lon offset)",
        "local_y_convention": "north (lat offset)",
        "mismatch_found": False,
        "fix_applied": False,
        "notes": "Nav bearing uses atan2(east, north). Math angle uses atan2(north, east).",
    }

    summary = {
        "scene_stats": scene_stats,
        "bearing_audit": bearing_audit,
        "decision_case": decision_case,
        "recommended_actions": recommended_actions,
        "episodes": len(all_episodes),
    }
    write_csv(DIAG_CSV, all_episodes)
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Teacher Guidance Diagnostic ===")
    for sid, stats in scene_stats.items():
        print(f"{sid}: mean_cap={stats['mean_captured']:.2f} crash={stats['crash_rate']:.2f} pass={stats['pass_rate']:.2f}")
    print(f"Decision: {decision_case}")
    print(f"Summary: {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
