"""Sweep SimplePID heading parameters and rerun waypoint visualization."""

from __future__ import annotations

import csv
import itertools
import math
import sys
from dataclasses import fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv, SimplePIDGuidanceAdapter, SimplePIDParams

SWEEP_CSV = OUTPUT_DIR / "logs" / "sweep_simple_pid_heading_tuning.csv"
BEST_PLOT = OUTPUT_DIR / "plots" / "best_simple_pid_heading_response.png"
WP_TRAJ_PLOT = OUTPUT_DIR / "plots" / "random_waypoint_trajectory_tuned_pid.png"
WP_DIST_PLOT = OUTPUT_DIR / "plots" / "random_waypoint_distance_tuned_pid.png"

AIRBORNE = {
    "init_altitude_ft": 3000.0,
    "init_speed_kts": 100.0,
    "init_heading_deg": 0.0,
}
SIM_STEPS = 10
HEADING_MAX_STEPS = 500
WP_MAX_STEPS = 1500
CAPTURE_RADIUS_M = 150.0
TARGET_ALTITUDE_FT = 3100.0
TARGET_SPEED_KTS = 105.0

WAYPOINT_SPECS = [
    ("WP1", 300.0, 1000.0),
    ("WP2", -400.0, 2000.0),
    ("WP3", 200.0, 3000.0),
]


def shortest_heading_error_deg(target_deg: float, current_deg: float) -> float:
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def run_heading_test(params: SimplePIDParams) -> dict:
    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SimplePIDGuidanceAdapter(params=params),
        max_steps=HEADING_MAX_STEPS,
        sim_steps_per_env_step=SIM_STEPS,
        **AIRBORNE,
    )
    zero_action = np.zeros(3, dtype=np.float32)
    abs_errors: list[float] = []
    rolls: list[float] = []
    altitudes: list[float] = []
    history: list[dict] = []

    try:
        _, info = env.reset()
        target_heading = (info["heading_deg"] + 30.0) % 360.0
        env.set_targets(info["altitude_ft"], info["speed_kts"], target_heading)

        for step_idx in range(1, HEADING_MAX_STEPS + 1):
            _, _, terminated, truncated, info = env.step(zero_action)
            adapter = info["guidance_adapter_info"]
            err = abs(info["heading_error_deg"])
            abs_errors.append(err)
            rolls.append(abs(info["roll_deg"]))
            altitudes.append(info["current_altitude_ft"])
            history.append(
                {
                    "step": step_idx,
                    "sim_time_sec": info["sim_time_sec"],
                    "target_heading_deg": info["target_heading_deg"],
                    "current_heading_deg": info["current_heading_deg"],
                    "heading_error_deg": info["heading_error_deg"],
                    "roll_deg": info["roll_deg"],
                    "aileron_cmd": adapter["aileron_cmd"],
                    "altitude_ft": info["current_altitude_ft"],
                    "speed_kts": info["current_speed_kts"],
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    last_100 = abs_errors[-100:] if len(abs_errors) >= 100 else abs_errors
    min_alt = min(altitudes) if altitudes else 0.0
    crashed = min_alt < 1000.0
    mean_last_100 = float(np.mean(last_100)) if last_100 else float("inf")
    max_roll = float(max(rolls)) if rolls else 0.0
    score = mean_last_100 + 0.1 * max_roll + (1000.0 if crashed else 0.0)

    return {
        "params": params,
        "final_abs_heading_error_deg": abs_errors[-1] if abs_errors else float("inf"),
        "min_abs_heading_error_deg": min(abs_errors) if abs_errors else float("inf"),
        "mean_abs_heading_error_deg_last_100": mean_last_100,
        "max_abs_roll_deg": max_roll,
        "min_altitude_ft": min_alt,
        "crashed_or_low_altitude": crashed,
        "score": score,
        "history": history,
    }


def bearing_deg(from_x: float, from_y: float, to_x: float, to_y: float) -> float:
    return (math.degrees(math.atan2(to_x - from_x, to_y - from_y)) + 360.0) % 360.0


def distance_m(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.hypot(x2 - x1, y2 - y1))


def run_waypoint_test(params: SimplePIDParams) -> dict:
    waypoints = [
        {"name": name, "x_m": x, "y_m": y, "captured": False}
        for name, x, y in WAYPOINT_SPECS
    ]
    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SimplePIDGuidanceAdapter(params=params),
        max_steps=WP_MAX_STEPS,
        sim_steps_per_env_step=SIM_STEPS,
        **AIRBORNE,
    )
    zero_action = np.zeros(3, dtype=np.float32)
    trajectory_x: list[float] = []
    trajectory_y: list[float] = []
    distances: list[float] = []
    active_index = 0
    captured_count = 0

    try:
        _, info = env.reset()
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])

        for _ in range(1, WP_MAX_STEPS + 1):
            wp = waypoints[active_index]
            local_x = info["local_x_m"]
            local_y = info["local_y_m"]
            dist = distance_m(local_x, local_y, wp["x_m"], wp["y_m"])
            target_heading = bearing_deg(local_x, local_y, wp["x_m"], wp["y_m"])
            env.set_targets(TARGET_ALTITUDE_FT, TARGET_SPEED_KTS, target_heading)
            _, _, terminated, truncated, info = env.step(zero_action)

            if dist < CAPTURE_RADIUS_M and not wp["captured"]:
                wp["captured"] = True
                captured_count += 1
                if active_index < len(waypoints) - 1:
                    active_index += 1

            trajectory_x.append(info["local_x_m"])
            trajectory_y.append(info["local_y_m"])
            distances.append(dist)

            if captured_count >= len(waypoints) or terminated or truncated:
                break

        final_wp = waypoints[min(active_index, len(waypoints) - 1)]
        final_distance = distance_m(
            info["local_x_m"], info["local_y_m"], final_wp["x_m"], final_wp["y_m"]
        )
    finally:
        env.close()

    return {
        "captured_count": captured_count,
        "final_distance": final_distance,
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
    }


def plot_best_heading(history: list[dict], params: SimplePIDParams, result: dict) -> None:
    BEST_PLOT.parent.mkdir(parents=True, exist_ok=True)
    times = [row["sim_time_sec"] for row in history]
    fig, axes = plt.subplots(6, 1, figsize=(10, 14), sharex=True)

    axes[0].plot(times, [r["target_heading_deg"] for r in history], "--g", label="Target")
    axes[0].plot(times, [r["current_heading_deg"] for r in history], "-b", label="Current")
    axes[0].set_ylabel("Heading (deg)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(times, [r["heading_error_deg"] for r in history], "-r")
    axes[1].set_ylabel("Heading error (deg)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(times, [r["roll_deg"] for r in history], "-m")
    axes[2].set_ylabel("Roll (deg)")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(times, [r["aileron_cmd"] for r in history], "-c")
    axes[3].set_ylabel("Aileron cmd")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(times, [r["altitude_ft"] for r in history], "-k")
    axes[4].set_ylabel("Altitude (ft)")
    axes[4].grid(True, alpha=0.3)

    axes[5].plot(times, [r["speed_kts"] for r in history], color="orange")
    axes[5].set_ylabel("Speed (kts)")
    axes[5].set_xlabel("Sim time (sec)")
    axes[5].grid(True, alpha=0.3)

    fig.suptitle(
        "Best SimplePID Heading Response\n"
        f"final_err={result['final_abs_heading_error_deg']:.2f} "
        f"mean_last100={result['mean_abs_heading_error_deg_last_100']:.2f} "
        f"params={params}"
    )
    fig.tight_layout()
    fig.savefig(BEST_PLOT, dpi=150)
    plt.close(fig)


def plot_waypoint(result: dict, title_suffix: str) -> None:
    WP_TRAJ_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Trajectory")
    ax.scatter([result["trajectory_x"][0]], [result["trajectory_y"][0]], c="green", s=120, label="Start")
    ax.scatter([result["trajectory_x"][-1]], [result["trajectory_y"][-1]], c="red", s=120, marker="X", label="End")

    for wp in result["waypoints"]:
        color = "gold" if wp["captured"] else "orange"
        marker = "s" if wp["captured"] else "^"
        ax.scatter([wp["x_m"]], [wp["y_m"]], c=color, s=140, marker=marker, zorder=5)
        circle = plt.Circle((wp["x_m"], wp["y_m"]), CAPTURE_RADIUS_M, fill=False, linestyle="--", color="gray")
        ax.add_patch(circle)
        ax.annotate(wp["name"], (wp["x_m"], wp["y_m"]), xytext=(8, 8), textcoords="offset points")

    ax.set_title(
        f"Random Waypoint Trajectory (Tuned PID) {title_suffix}\n"
        f"Captured: {result['captured_count']}/{len(WAYPOINT_SPECS)} | "
        f"Final distance: {result['final_distance']:.1f} m"
    )
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(WP_TRAJ_PLOT, dpi=150)
    plt.close(fig)

    if result["distances"]:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(1, len(result["distances"]) + 1), result["distances"], "-b")
        ax.axhline(CAPTURE_RADIUS_M, color="gray", linestyle="--", label="Capture radius")
        ax.set_title("Distance to Active Waypoint (Tuned PID)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Distance (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(WP_DIST_PLOT, dpi=150)
        plt.close(fig)


def main() -> int:
    print("=== SimplePID Heading Tuning Sweep ===")
    base = SimplePIDParams()
    sweep_axes = {
        "heading_to_bank_gain": [0.004, 0.006, 0.008],
        "roll_kp": [0.8, 1.2, 1.6],
        "roll_kd": [0.2, 0.4, 0.6],
        "max_bank_rad": [0.25, 0.35],
    }

    results: list[dict] = []
    keys = list(sweep_axes.keys())
    combos = list(itertools.product(*(sweep_axes[k] for k in keys)))
    print(f"[sweep] total runs={len(combos)}")

    for idx, values in enumerate(combos, start=1):
        overrides = dict(zip(keys, values))
        params = replace(base, **overrides)
        run = run_heading_test(params)
        row = {
            **{f"param_{f.name}": getattr(params, f.name) for f in fields(SimplePIDParams)},
            "final_abs_heading_error_deg": run["final_abs_heading_error_deg"],
            "min_abs_heading_error_deg": run["min_abs_heading_error_deg"],
            "mean_abs_heading_error_deg_last_100": run["mean_abs_heading_error_deg_last_100"],
            "max_abs_roll_deg": run["max_abs_roll_deg"],
            "min_altitude_ft": run["min_altitude_ft"],
            "crashed_or_low_altitude": int(run["crashed_or_low_altitude"]),
            "score": run["score"],
        }
        results.append({**row, "params": params, "history": run["history"]})
        if idx % 20 == 0 or idx == len(combos):
            print(f"[sweep] completed {idx}/{len(combos)}")

    results.sort(key=lambda item: item["score"])
    SWEEP_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SWEEP_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[k for k in results[0].keys() if k not in ("params", "history")],
        )
        writer.writeheader()
        for row in results:
            writer.writerow({k: v for k, v in row.items() if k not in ("params", "history")})

    print("\n=== Top 5 Results ===")
    for rank, row in enumerate(results[:5], start=1):
        print(
            f"#{rank} score={row['score']:.2f} "
            f"final_err={row['final_abs_heading_error_deg']:.2f} "
            f"mean_last100={row['mean_abs_heading_error_deg_last_100']:.2f} "
            f"max_roll={row['max_abs_roll_deg']:.1f} "
            f"min_alt={row['min_altitude_ft']:.1f} "
            f"params=({row['param_heading_to_bank_gain']}, "
            f"{row['param_roll_kp']}, {row['param_roll_kd']}, {row['param_max_bank_rad']})"
        )

    best = results[0]
    best_params: SimplePIDParams = best["params"]
    plot_best_heading(best["history"], best_params, best)

    print("\n=== Waypoint Rerun (Tuned PID) ===")
    wp_result = run_waypoint_test(best_params)
    plot_waypoint(wp_result, title_suffix="")
    print(f"[waypoint] captured={wp_result['captured_count']}/{len(WAYPOINT_SPECS)}")
    print(f"[waypoint] final_distance_m={wp_result['final_distance']:.2f}")
    print(f"[output] sweep CSV: {SWEEP_CSV}")
    print(f"[output] best heading plot: {BEST_PLOT}")
    print(f"[output] waypoint traj plot: {WP_TRAJ_PLOT}")
    print("SimplePID heading tuning completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
