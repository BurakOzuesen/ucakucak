"""Test AirspeedFirst teacher (TASK-RL-ENERGY-AWARE-HARD-REPAIR)."""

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

from demo_env_utils import get_randomized_stage_curriculum, make_randomized_stage_env  # noqa: E402
from rl_benchmark_env.curriculum_config import get_curriculum_params  # noqa: E402
from rl_benchmark_env.learnability_config import get_randomized_stage_learnability  # noqa: E402

EVAL_CSV = OUTPUT_DIR / "logs" / "airspeed_first_teacher_eval.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "airspeed_first_teacher_summary.json"
PLOTS_DIR = OUTPUT_DIR / "plots"
BEST_JSON = OUTPUT_DIR / "logs" / "airspeed_first_teacher_best_config.json"


@dataclass
class TestScene:
    scene_id: str
    fixed_waypoints: list[tuple[float, float]] | None
    stage: str = "easy"
    max_steps: int = 4000
    random_sample: bool = False
    guidance_hold: dict[str, float] | None = None


def build_scenes() -> list[TestScene]:
    return [
        TestScene(
            "straight_level_teacher_hold",
            [(50000.0, 0.0)],
            max_steps=3000,
            guidance_hold={"heading_deg": 90.0, "altitude_ft": 3000.0, "speed_kts": 105.0},
        ),
        TestScene("long_wp_east_1200", [(1200.0, 0.0)], max_steps=6000),
        TestScene("long_wp_north_1200", [(0.0, 1200.0)], max_steps=6000),
        TestScene("three_wp_east", [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)]),
        TestScene("three_wp_north", [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)]),
        TestScene("randomized_easy_x_current", None, random_sample=True),
        TestScene("randomized_easy_y_northbound", None, stage="easy_northbound", random_sample=True),
    ]


def load_learnability():
    if BEST_JSON.exists():
        with BEST_JSON.open(encoding="utf-8") as handle:
            data = json.load(handle)
        base = get_randomized_stage_learnability("easy_northbound")
        overrides = data.get("best_overrides", {})
        if overrides:
            return base.with_overrides(**overrides)
    return get_randomized_stage_learnability("easy_northbound").with_overrides(airspeed_first_guidance=True)


def run_scene(scene: TestScene, seed: int, learn) -> dict[str, Any]:
    if scene.random_sample:
        curriculum = get_curriculum_params(
            "demo_3wp_randomized_easy_northbound"
            if scene.stage == "easy_northbound"
            else "demo_3wp_randomized_easy"
        )
    else:
        n_wp = len(scene.fixed_waypoints) if scene.fixed_waypoints else 1
        wx, wy = scene.fixed_waypoints[0] if scene.fixed_waypoints else (0.0, 300.0)
        curriculum = get_randomized_stage_curriculum("easy").with_overrides(
            n_waypoints=n_wp,
            max_steps=scene.max_steps,
            capture_radius_m=220.0,
        )
        if n_wp == 1:
            curriculum = curriculum.with_overrides(
                x_ranges_m=((wx - 1.0, wx + 1.0),),
                y_ranges_m=((wy - 1.0, wy + 1.0),),
            )
    env = make_randomized_stage_env(
        scene.stage if scene.random_sample else "easy",
        mode="teacher",
        curriculum=curriculum,
        learnability=learn,
        airspeed_first=True,
        diagnostic_mode=True,
    )
    options: dict[str, Any] = {}
    if scene.fixed_waypoints:
        options["fixed_waypoints"] = scene.fixed_waypoints
    if scene.guidance_hold:
        options["guidance_hold"] = scene.guidance_hold
    zero = np.zeros(3, dtype=np.float32)
    traj_x, traj_y = [], []
    speeds, alts, pitches, rolls = [], [], [], []
    throttles, elevators = [], []
    min_speed, min_alt = float("inf"), float("inf")
    try:
        obs, info = env.reset(seed=seed, options=options or None)
        traj_x.append(float(info["local_x_m"]))
        traj_y.append(float(info["local_y_m"]))
        crashed = False
        while True:
            obs, reward, terminated, truncated, info = env.step(zero)
            spd = float(info.get("speed_kts", 0))
            alt = float(info.get("altitude_ft", 0))
            min_speed = min(min_speed, spd)
            min_alt = min(min_alt, alt)
            speeds.append(spd)
            alts.append(alt)
            pitches.append(float(info.get("pitch_deg", 0)))
            rolls.append(float(info.get("roll_deg", 0)))
            throttles.append(float(info.get("final_throttle_cmd", 0)))
            elevators.append(float(info.get("final_elevator_cmd", 0)))
            crashed = crashed or bool(info.get("unsafe_termination", False))
            traj_x.append(float(info["local_x_m"]))
            traj_y.append(float(info["local_y_m"]))
            if terminated or truncated:
                break
        n_wp = len(scene.fixed_waypoints) if scene.fixed_waypoints else 3
        captured = int(info["captured_count"])
        return {
            "scene": scene.scene_id,
            "seed": seed,
            "captured_count": captured,
            "all_captured": captured >= n_wp,
            "crashed": int(crashed),
            "min_speed_kts": float(min_speed if min_speed != float("inf") else 0),
            "min_altitude_ft": float(min_alt if min_alt != float("inf") else 0),
            "trajectory_x": traj_x,
            "trajectory_y": traj_y,
            "speeds": speeds,
            "alts": alts,
            "pitches": pitches,
            "rolls": rolls,
            "throttles": throttles,
            "elevators": elevators,
        }
    finally:
        env.close()


def scene_pass(scene_id: str, rows: list[dict[str, Any]]) -> bool:
    if scene_id == "straight_level_teacher_hold":
        return (
            float(np.mean([r["crashed"] for r in rows])) == 0.0
            and float(np.min([r["min_speed_kts"] for r in rows])) >= 85
            and float(np.min([r["min_altitude_ft"] for r in rows])) >= 1500
        )
    if scene_id.startswith("long_wp"):
        cap = float(np.mean([r["captured_count"] >= 1 for r in rows]))
        crash = float(np.mean([r["crashed"] for r in rows]))
        min_spd = float(np.min([r["min_speed_kts"] for r in rows]))
        return cap >= 0.8 and crash < 0.2 and min_spd >= 75
    if scene_id.startswith("three_wp"):
        return (
            float(np.mean([r["captured_count"] for r in rows])) >= 2.5
            and float(np.mean([r["crashed"] for r in rows])) < 0.2
            and any(r["all_captured"] for r in rows)
        )
    if scene_id.startswith("randomized"):
        return (
            float(np.mean([r["captured_count"] for r in rows])) >= 2.0
            and float(np.mean([r["crashed"] for r in rows])) < 0.3
        )
    return False


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "crash_rate": float(np.mean([r["crashed"] for r in rows])),
        "min_speed_kts": float(np.min([r["min_speed_kts"] for r in rows])) if rows else 0.0,
        "min_altitude_ft": float(np.min([r["min_altitude_ft"] for r in rows])) if rows else 0.0,
        "success_3of3_rate": float(np.mean([r["all_captured"] for r in rows])),
    }


def plot_scene(scene_id: str, ep: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(ep["trajectory_x"], ep["trajectory_y"], "-b")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{scene_id} trajectory")
    fig.savefig(PLOTS_DIR / f"airspeed_first_teacher_{scene_id}_trajectory.png", dpi=150)
    plt.close(fig)

    steps = range(len(ep["speeds"]))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, ep["speeds"], "-b", label="speed")
    axes[0].plot(steps, ep["alts"], "-g", label="alt")
    axes[1].plot(steps, ep["pitches"], "-m", label="pitch")
    axes[0].legend()
    axes[0].set_ylabel("Speed/Alt")
    axes[1].set_ylabel("Pitch")
    axes[1].set_xlabel("Step")
    fig.suptitle(f"{scene_id} speed/altitude/pitch")
    fig.savefig(PLOTS_DIR / f"airspeed_first_teacher_{scene_id}_speed_altitude.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, ep["pitches"], "-m", label="pitch")
    axes[1].plot(steps, ep["rolls"], "-r", label="roll")
    axes[0].set_ylabel("Pitch")
    axes[1].set_ylabel("Roll")
    fig.savefig(PLOTS_DIR / f"airspeed_first_teacher_{scene_id}_pitch_roll.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, ep["throttles"], "-b", label="throttle")
    axes[1].plot(steps, ep["elevators"], "-c", label="elevator")
    axes[0].set_ylabel("Throttle")
    axes[1].set_ylabel("Elevator")
    fig.savefig(PLOTS_DIR / f"airspeed_first_teacher_{scene_id}_commands.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test AirspeedFirst teacher")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    args = parser.parse_args()

    learn = load_learnability()
    all_rows: list[dict[str, Any]] = []
    scene_stats: dict[str, dict[str, Any]] = {}

    for scene in build_scenes():
        rows = []
        best: dict[str, Any] | None = None
        for i in range(args.seeds):
            seed = args.base_seed + i
            ep = run_scene(scene, seed, learn)
            row = {k: v for k, v in ep.items() if not isinstance(v, list)}
            rows.append(row)
            all_rows.append(row)
            if best is None or ep["captured_count"] > best["captured_count"]:
                best = ep
        scene_stats[scene.scene_id] = {**summarize(rows), "passed": scene_pass(scene.scene_id, rows)}
        if best:
            plot_scene(scene.scene_id, best)

    with EVAL_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump({"scene_stats": scene_stats}, handle, indent=2)

    print("=== AirspeedFirst Teacher Test ===")
    all_pass = True
    for sid, stats in scene_stats.items():
        print(f"{sid}: mean_cap={stats['mean_captured']:.2f} crash={stats['crash_rate']:.2f} pass={stats['passed']}")
        all_pass = all_pass and stats["passed"]
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
