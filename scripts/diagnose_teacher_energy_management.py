"""Energy management diagnostic for teacher guidance (TASK-RL-ENERGY-AWARE-TEACHER-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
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
    get_randomized_stage_curriculum,
    load_demo_config,
    make_randomized_stage_env,
)
from rl_benchmark_env.learnability_config import get_demo_3wp_learnability  # noqa: E402

SUMMARY_JSON = OUTPUT_DIR / "logs" / "teacher_energy_diagnostic_summary.json"
DIAG_CSV = OUTPUT_DIR / "logs" / "teacher_energy_diagnostic.csv"
PLOTS_DIR = OUTPUT_DIR / "plots"
CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"


@dataclass
class EnergyScene:
    scene_id: str
    fixed_waypoints: list[tuple[float, float]] | None
    max_steps: int = 4000
    capture_radius: float = 220.0
    guidance_hold: dict[str, float] | None = None


def build_scenes() -> list[EnergyScene]:
    return [
        EnergyScene(
            "straight_level_teacher_hold",
            [(50000.0, 0.0)],
            max_steps=3000,
            guidance_hold={"heading_deg": 90.0, "altitude_ft": 3000.0, "speed_kts": 100.0},
        ),
        EnergyScene("long_wp_east_1200", [(1200.0, 0.0)], max_steps=6000),
        EnergyScene("long_wp_north_1200", [(0.0, 1200.0)], max_steps=6000),
        EnergyScene("three_wp_east", [(300.0, 0.0), (600.0, 0.0), (900.0, 0.0)]),
        EnergyScene("three_wp_north", [(0.0, 300.0), (0.0, 600.0), (0.0, 900.0)]),
    ]


def load_learnability():
    if CONFIG_JSON.exists():
        _, learn, _ = load_demo_config(CONFIG_JSON)
        return learn
    return get_demo_3wp_learnability(initial_heading_offset_range_deg=(0.0, 0.0))


def run_episode(scene: EnergyScene, seed: int, learnability) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_wp = len(scene.fixed_waypoints) if scene.fixed_waypoints else 1
    wx, wy = scene.fixed_waypoints[0] if scene.fixed_waypoints else (0.0, 300.0)
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=n_wp,
        capture_radius_m=scene.capture_radius,
        max_steps=scene.max_steps,
    )
    if scene.fixed_waypoints and n_wp == 1:
        curriculum = curriculum.with_overrides(
            x_ranges_m=((wx - 1.0, wx + 1.0),),
            y_ranges_m=((wy - 1.0, wy + 1.0),),
        )
    env = make_randomized_stage_env(
        "easy", mode="teacher", curriculum=curriculum, learnability=learnability, diagnostic_mode=True
    )
    options: dict[str, Any] = {}
    if scene.fixed_waypoints:
        options["fixed_waypoints"] = scene.fixed_waypoints
    if scene.guidance_hold:
        options["guidance_hold"] = scene.guidance_hold

    obs, info = env.reset(seed=seed, options=options or None)
    trace: list[dict[str, Any]] = []
    traj_x = [float(info["local_x_m"])]
    traj_y = [float(info["local_y_m"])]
    zero = np.zeros(3, dtype=np.float32)
    min_speed = float("inf")
    min_alt = float("inf")
    crashed = False
    step_idx = 0
    terminated = truncated = False

    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(zero)
        step_idx += 1
        adapter = info.get("adapter_info") or {}
        spd = float(info.get("speed_kts", 0))
        alt = float(info.get("altitude_ft", 0))
        min_speed = min(min_speed, spd)
        min_alt = min(min_alt, alt)
        crashed = crashed or bool(info.get("unsafe_termination", False))
        traj_x.append(float(info["local_x_m"]))
        traj_y.append(float(info["local_y_m"]))
        trace.append(
            {
                "step": step_idx,
                "sim_time_sec": float(info.get("sim_time_sec", 0)),
                "altitude_ft": alt,
                "speed_kts": spd,
                "vertical_speed_fps": float(info.get("vertical_speed_fps", float("nan"))),
                "roll_deg": float(info.get("roll_deg", 0)),
                "pitch_deg": float(info.get("pitch_deg", 0)),
                "heading_deg": float(info.get("current_heading_deg", 0)),
                "heading_error_deg": float(info.get("bearing_error_deg", 0)),
                "target_bearing_deg": float(info.get("target_bearing_deg", 0)),
                "target_heading_deg": float(info.get("target_heading_deg", 0)),
                "target_altitude_ft": float(env.target_altitude_ft),
                "target_speed_kts": float(env.target_speed_kts),
                "throttle_cmd": float(adapter.get("throttle_cmd", 0)),
                "elevator_cmd": float(adapter.get("elevator_cmd", 0)),
                "aileron_cmd": float(adapter.get("aileron_cmd", 0)),
                "rudder_cmd": float(adapter.get("rudder_cmd", 0)),
                "propeller_rpm": float(info.get("propeller_rpm", float("nan"))),
                "thrust_lbs": float(info.get("thrust_lbs", float("nan"))),
                "mixture_cmd": float(info.get("mixture_cmd", float("nan"))),
                "alpha_deg": float(info.get("alpha_deg", float("nan"))),
                "distance_to_wp": float(info.get("distance_to_waypoint_m", 0)),
                "captured_count": int(info["captured_count"]),
                "unsafe": int(bool(info.get("unsafe_state", False))),
                "terminated_reason": info.get("terminated_reason", "none"),
                "recovery_mode": adapter.get("recovery_mode", "none"),
            }
        )

    ep = {
        "scene": scene.scene_id,
        "seed": seed,
        "captured_count": int(info["captured_count"]),
        "crashed": int(crashed),
        "min_speed_kts": float(min_speed if min_speed != float("inf") else 0),
        "min_altitude_ft": float(min_alt if min_alt != float("inf") else 0),
        "trace": trace,
        "trajectory_x": traj_x,
        "trajectory_y": traj_y,
    }
    env.close()
    return ep, trace


def classify_energy_loss(trace: list[dict[str, Any]]) -> str:
    low_idx = None
    for i, row in enumerate(trace):
        if float(row["speed_kts"]) < 35 or row.get("terminated_reason") == "unsafe":
            low_idx = i
            break
    if low_idx is None or low_idx == 0:
        return "unknown"
    prev = trace[max(0, low_idx - 5)]
    cur = trace[low_idx]
    if float(cur["throttle_cmd"]) < 0.9 and float(prev["speed_kts"]) > float(cur["speed_kts"]):
        return "insufficient_throttle"
    if float(cur["throttle_cmd"]) >= 0.95 and float(cur.get("thrust_lbs", 0)) < 50:
        return "engine_thrust_issue"
    if float(cur["pitch_deg"]) > 10 and float(prev["speed_kts"]) > float(cur["speed_kts"]):
        return "excessive_pitch_up"
    if abs(float(cur["roll_deg"])) > 25 and float(prev["speed_kts"]) > float(cur["speed_kts"]):
        return "excessive_bank"
    if abs(float(cur.get("target_altitude_ft", 0) - cur["altitude_ft"])) > 200 and float(cur["pitch_deg"]) > 5:
        return "altitude_hold_aggressive"
    return "unknown"


def plot_scene(ep: dict[str, Any], trace: list[dict[str, Any]]) -> None:
    sid = ep["scene"]
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    steps = [r["step"] for r in trace]
    if not steps:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, [r["speed_kts"] for r in trace], "-b")
    ax.set_title(f"{sid} speed")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_speed.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, [r["altitude_ft"] for r in trace], "-g")
    ax.set_title(f"{sid} altitude")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_altitude.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ep["trajectory_x"], ep["trajectory_y"], "-b")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{sid} trajectory")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_trajectory.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, [r["roll_deg"] for r in trace], "-r", label="roll")
    axes[1].plot(steps, [r["pitch_deg"] for r in trace], "-m", label="pitch")
    axes[0].set_ylabel("Roll (deg)")
    axes[1].set_ylabel("Pitch (deg)")
    axes[1].set_xlabel("Step")
    fig.suptitle(f"{sid} pitch/roll")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_pitch_roll.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, field, label in zip(
        axes, ["throttle_cmd", "elevator_cmd", "aileron_cmd"], ["Throttle", "Elevator", "Aileron"]
    ):
        ax.plot(steps, [r[field] for r in trace], "-b")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{sid} commands")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_commands.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, [r["propeller_rpm"] for r in trace], "-b")
    axes[0].set_ylabel("RPM")
    axes[1].plot(steps, [r["thrust_lbs"] for r in trace], "-r")
    axes[1].set_ylabel("Thrust (lbs)")
    axes[1].set_xlabel("Step")
    fig.suptitle(f"{sid} rpm/thrust")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"teacher_energy_{sid}_rpm_thrust.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose teacher energy management")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    args = parser.parse_args()

    learn = load_learnability()
    episodes: list[dict[str, Any]] = []
    causes: list[str] = []
    throttle_at_low = []
    pitch_at_low = []
    roll_at_low = []

    for scene in build_scenes():
        best_trace: list[dict[str, Any]] = []
        best_ep: dict[str, Any] | None = None
        for i in range(args.seeds):
            seed = args.base_seed + i
            ep, trace = run_episode(scene, seed, learn)
            trace_path = OUTPUT_DIR / "logs" / f"teacher_energy_trace_{scene.scene_id}_{seed}.csv"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            if trace:
                with trace_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(trace[0].keys()))
                    writer.writeheader()
                    writer.writerows(trace)
            cause = classify_energy_loss(trace)
            causes.append(cause)
            row = {k: v for k, v in ep.items() if k not in ("trace", "trajectory_x", "trajectory_y")}
            row["energy_loss_cause"] = cause
            episodes.append(row)
            if ep["crashed"]:
                for r in trace:
                    if float(r["speed_kts"]) < 40:
                        throttle_at_low.append(float(r["throttle_cmd"]) >= 0.99)
                        pitch_at_low.append(float(r["pitch_deg"]) > 10)
                        roll_at_low.append(abs(float(r["roll_deg"])) > 25)
                        break
            if best_ep is None or ep["captured_count"] > best_ep["captured_count"]:
                best_ep, best_trace = ep, trace
        if best_ep and best_trace:
            plot_scene(best_ep, best_trace)

    cause_dist = Counter(causes)
    summary = {
        "episodes": len(episodes),
        "throttle_max_at_low_speed_rate": float(np.mean(throttle_at_low)) if throttle_at_low else 0.0,
        "excessive_pitch_before_low_speed_rate": float(np.mean(pitch_at_low)) if pitch_at_low else 0.0,
        "excessive_bank_before_low_speed_rate": float(np.mean(roll_at_low)) if roll_at_low else 0.0,
        "energy_loss_cause_distribution": dict(cause_dist),
        "primary_energy_loss_cause": cause_dist.most_common(1)[0][0] if cause_dist else "unknown",
        "answers": {
            "throttle_reaches_max_at_low_speed": float(np.mean(throttle_at_low)) > 0.5 if throttle_at_low else False,
            "excessive_pitch_before_stall": float(np.mean(pitch_at_low)) > 0.3 if pitch_at_low else False,
            "excessive_bank_before_stall": float(np.mean(roll_at_low)) > 0.3 if roll_at_low else False,
        },
    }
    DIAG_CSV.parent.mkdir(parents=True, exist_ok=True)
    with DIAG_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episodes[0].keys()))
        writer.writeheader()
        writer.writerows(episodes)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Primary energy cause: {summary['primary_energy_loss_cause']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
