"""Test energy-aware teacher vs baseline (TASK-RL-ENERGY-AWARE-TEACHER-REPAIR)."""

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

EVAL_CSV = OUTPUT_DIR / "logs" / "energy_aware_teacher_eval.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "energy_aware_teacher_summary.json"
PLOTS_DIR = OUTPUT_DIR / "plots"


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
        TestScene("straight_level_teacher_hold", [(50000.0, 0.0)], max_steps=3000,
                  guidance_hold={"heading_deg": 90.0, "altitude_ft": 3000.0, "speed_kts": 100.0}),
        TestScene("long_wp_east_1200", [(1200.0, 0.0)], max_steps=6000),
        TestScene("long_wp_north_1200", [(0.0, 1200.0)], max_steps=6000),
        TestScene("three_wp_east", [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)]),
        TestScene("three_wp_north", [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)]),
        TestScene("randomized_easy_x_current", None, random_sample=True),
        TestScene("randomized_easy_y_northbound", None, stage="easy_northbound", random_sample=True),
    ]


def run_scene(scene: TestScene, seed: int, energy_aware: bool) -> dict[str, Any]:
    if scene.random_sample:
        curriculum = get_curriculum_params(
            "demo_3wp_randomized_easy_northbound" if scene.stage == "easy_northbound"
            else "demo_3wp_randomized_easy"
        )
        learn = get_randomized_stage_learnability(scene.stage)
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
        learn = get_randomized_stage_learnability("easy")
    env = make_randomized_stage_env(
        scene.stage if scene.random_sample else "easy",
        mode="teacher",
        curriculum=curriculum,
        learnability=learn,
        energy_aware=energy_aware,
    )
    options: dict[str, Any] = {}
    if scene.fixed_waypoints:
        options["fixed_waypoints"] = scene.fixed_waypoints
    if scene.guidance_hold:
        options["guidance_hold"] = scene.guidance_hold
    zero = np.zeros(3, dtype=np.float32)
    traj_x, traj_y = [], []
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
            "energy_aware": int(energy_aware),
            "captured_count": captured,
            "all_captured": captured >= n_wp,
            "crashed": int(crashed),
            "min_speed_kts": float(min_speed if min_speed != float("inf") else 0),
            "min_altitude_ft": float(min_alt if min_alt != float("inf") else 0),
            "trajectory_x": traj_x,
            "trajectory_y": traj_y,
        }
    finally:
        env.close()


def scene_pass(scene_id: str, rows: list[dict[str, Any]]) -> bool:
    if scene_id.startswith("long_wp"):
        cap = float(np.mean([r["captured_count"] >= 1 for r in rows]))
        crash = float(np.mean([r["crashed"] for r in rows]))
        min_spd = float(np.min([r["min_speed_kts"] for r in rows]))
        min_alt = float(np.min([r["min_altitude_ft"] for r in rows]))
        return cap >= 0.8 and crash < 0.2 and min_spd >= 65 and min_alt >= 1000
    if scene_id.startswith("three_wp"):
        return (
            float(np.mean([r["captured_count"] for r in rows])) >= 2.5
            and float(np.mean([r["crashed"] for r in rows])) < 0.2
            and any(r["all_captured"] for r in rows)
        )
    if scene_id.startswith("randomized"):
        return float(np.mean([r["captured_count"] for r in rows])) >= 2.0 and float(np.mean([r["crashed"] for r in rows])) < 0.3
    return float(np.mean([r["crashed"] for r in rows])) < 0.2


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "crash_rate": float(np.mean([r["crashed"] for r in rows])),
        "min_speed_kts": float(np.min([r["min_speed_kts"] for r in rows])) if rows else 0.0,
        "success_3of3_rate": float(np.mean([r["all_captured"] for r in rows])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test energy-aware teacher")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--energy-only", action="store_true")
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    scene_stats: dict[str, dict[str, Any]] = {}
    modes = [False, True]
    if args.baseline_only:
        modes = [False]
    if args.energy_only:
        modes = [True]

    for scene in build_scenes():
        for energy in modes:
            rows = []
            best: dict[str, Any] | None = None
            for i in range(args.seeds):
                seed = args.base_seed + i
                ep = run_scene(scene, seed, energy)
                row = {k: v for k, v in ep.items() if k not in ("trajectory_x", "trajectory_y")}
                rows.append(row)
                all_rows.append(row)
                if best is None or ep["captured_count"] > best["captured_count"]:
                    best = ep
            tag = "energy" if energy else "baseline"
            scene_stats[f"{scene.scene_id}_{tag}"] = {**summarize(rows), "passed": scene_pass(scene.scene_id, rows)}
            if energy and best:
                PLOTS_DIR.mkdir(parents=True, exist_ok=True)
                fig, ax = plt.subplots(figsize=(9, 7))
                ax.plot(best["trajectory_x"], best["trajectory_y"], "-b")
                ax.set_aspect("equal", adjustable="box")
                ax.set_title(f"{scene.scene_id} energy-aware")
                fig.savefig(PLOTS_DIR / f"energy_aware_teacher_{scene.scene_id}_trajectory.png", dpi=150)
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(range(len(best["trajectory_x"])), best["trajectory_x"], label="x")
                ax.set_title(f"{scene.scene_id} path")
                fig.savefig(PLOTS_DIR / f"energy_aware_teacher_{scene.scene_id}_speed_altitude.png", dpi=150)
                plt.close(fig)

    with EVAL_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump({"scene_stats": scene_stats}, handle, indent=2)
    print("=== Energy-Aware Teacher Test ===")
    for sid, stats in scene_stats.items():
        print(f"{sid}: mean_cap={stats['mean_captured']:.2f} crash={stats['crash_rate']:.2f} pass={stats['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
