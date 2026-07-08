"""Evaluate SafeGuidanceAdapter: heading target + waypoint rerun."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv, SafeGuidanceAdapter

OUTPUT_DIR = ROOT / "outputs"
HEADING_PLOT = OUTPUT_DIR / "plots" / "safe_guidance_heading_response.png"

AIRBORNE = {
    "init_altitude_ft": 3000.0,
    "init_speed_kts": 100.0,
    "init_heading_deg": 0.0,
}
SIM_STEPS = 10
HEADING_MAX_STEPS = 1000
TARGET_ALTITUDE_FT = 3000.0
TARGET_SPEED_KTS = 100.0
TARGET_HEADING_OFFSET_DEG = 30.0

WP_LOG = OUTPUT_DIR / "logs" / "random_waypoint_tracking_safe_guidance.csv"
WP_TRAJ_PLOT = OUTPUT_DIR / "plots" / "random_waypoint_trajectory_safe_guidance.png"
WP_DIST_PLOT = OUTPUT_DIR / "plots" / "random_waypoint_distance_safe_guidance.png"
CAPTURE_RADIUS_M = 150.0
WP_TARGET_ALT_FT = 3100.0
WP_TARGET_SPEED_KTS = 105.0
WP_MAX_STEPS = 2000

WAYPOINT_SPECS = [
    ("WP1", 300.0, 1000.0),
    ("WP2", -400.0, 2000.0),
    ("WP3", 200.0, 3000.0),
]


def bearing_deg(from_x: float, from_y: float, to_x: float, to_y: float) -> float:
    return (math.degrees(math.atan2(to_x - from_x, to_y - from_y)) + 360.0) % 360.0


def distance_m(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.hypot(x2 - x1, y2 - y1))


def run_heading_test() -> dict:
    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SafeGuidanceAdapter(),
        max_steps=HEADING_MAX_STEPS,
        sim_steps_per_env_step=SIM_STEPS,
        **AIRBORNE,
    )
    zero_action = np.zeros(3, dtype=np.float32)
    abs_errors: list[float] = []
    rolls: list[float] = []
    altitudes: list[float] = []
    speeds: list[float] = []
    recovery_flags: list[int] = []
    history: list[dict] = []

    try:
        _, info = env.reset()
        target_heading = (info["heading_deg"] + TARGET_HEADING_OFFSET_DEG) % 360.0
        env.set_targets(TARGET_ALTITUDE_FT, TARGET_SPEED_KTS, target_heading)

        for step_idx in range(1, HEADING_MAX_STEPS + 1):
            _, _, terminated, truncated, info = env.step(zero_action)
            adapter = info["guidance_adapter_info"]
            abs_errors.append(abs(info["heading_error_deg"]))
            rolls.append(abs(info["roll_deg"]))
            altitudes.append(info["current_altitude_ft"])
            speeds.append(info["current_speed_kts"])
            recovery_flags.append(int(adapter["recovery_mode"]))
            history.append(
                {
                    "step": step_idx,
                    "sim_time_sec": info["sim_time_sec"],
                    "target_heading_deg": info["target_heading_deg"],
                    "current_heading_deg": info["current_heading_deg"],
                    "heading_error_deg": info["heading_error_deg"],
                    "roll_deg": info["roll_deg"],
                    "altitude_ft": info["current_altitude_ft"],
                    "speed_kts": info["current_speed_kts"],
                    "aileron_cmd": adapter["aileron_cmd"],
                    "elevator_cmd": adapter["elevator_cmd"],
                    "throttle_cmd": adapter["throttle_cmd"],
                    "recovery_mode": adapter["recovery_mode"],
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    last_100 = abs_errors[-100:] if len(abs_errors) >= 100 else abs_errors
    min_alt = min(altitudes) if altitudes else 0.0
    min_speed = min(speeds) if speeds else 0.0

    return {
        "final_abs_heading_error": abs_errors[-1] if abs_errors else float("inf"),
        "mean_abs_heading_error_last_100": float(np.mean(last_100)) if last_100 else float("inf"),
        "max_abs_roll_deg": max(rolls) if rolls else 0.0,
        "min_altitude_ft": min_alt,
        "min_speed_kts": min_speed,
        "recovery_count": sum(recovery_flags),
        "crashed_or_low_altitude": min_alt < 1000.0,
        "history": history,
    }


def run_waypoint_test() -> dict:
    waypoints = [
        {"name": name, "x_m": x, "y_m": y, "captured": False}
        for name, x, y in WAYPOINT_SPECS
    ]
    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SafeGuidanceAdapter(),
        max_steps=WP_MAX_STEPS,
        sim_steps_per_env_step=SIM_STEPS,
        **AIRBORNE,
    )
    zero_action = np.zeros(3, dtype=np.float32)
    rows: list[dict] = []
    trajectory_x: list[float] = []
    trajectory_y: list[float] = []
    distances: list[float] = []
    active_index = 0
    captured_count = 0
    recovery_count = 0

    try:
        _, info = env.reset()
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])

        for step_idx in range(1, WP_MAX_STEPS + 1):
            wp = waypoints[active_index]
            local_x = info["local_x_m"]
            local_y = info["local_y_m"]
            dist = distance_m(local_x, local_y, wp["x_m"], wp["y_m"])
            target_heading = bearing_deg(local_x, local_y, wp["x_m"], wp["y_m"])
            env.set_targets(WP_TARGET_ALT_FT, WP_TARGET_SPEED_KTS, target_heading)
            _, reward, terminated, truncated, info = env.step(zero_action)
            adapter = info["guidance_adapter_info"]
            if adapter["recovery_mode"]:
                recovery_count += 1

            captured = dist < CAPTURE_RADIUS_M
            if captured and not wp["captured"]:
                wp["captured"] = True
                captured_count += 1
                if active_index < len(waypoints) - 1:
                    active_index += 1

            rows.append(
                {
                    "step": step_idx,
                    "active_waypoint_index": active_index,
                    "local_x_m": local_x,
                    "local_y_m": local_y,
                    "waypoint_x_m": wp["x_m"],
                    "waypoint_y_m": wp["y_m"],
                    "distance_to_waypoint_m": dist,
                    "target_heading_deg": target_heading,
                    "current_heading_deg": info["current_heading_deg"],
                    "heading_error_deg": info["heading_error_deg"],
                    "altitude_ft": info["current_altitude_ft"],
                    "speed_kts": info["current_speed_kts"],
                    "recovery_mode": int(adapter["recovery_mode"]),
                    "reward": reward,
                    "captured": int(captured),
                }
            )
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
        "rows": rows,
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "captured_count": captured_count,
        "final_distance": final_distance,
        "recovery_count": recovery_count,
        "waypoints": waypoints,
    }


def plot_heading(history: list[dict], metrics: dict) -> None:
    HEADING_PLOT.parent.mkdir(parents=True, exist_ok=True)
    times = [r["sim_time_sec"] for r in history]
    has_recovery = any(r["recovery_mode"] for r in history)
    nrows = 8 if has_recovery else 7
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 2.2 * nrows), sharex=True)
    row = 0

    axes[row].plot(times, [r["target_heading_deg"] for r in history], "--g", label="Target")
    axes[row].plot(times, [r["current_heading_deg"] for r in history], "-b", label="Current")
    axes[row].set_ylabel("Heading (deg)")
    axes[row].legend()
    axes[row].grid(True, alpha=0.3)
    row += 1

    axes[row].plot(times, [r["heading_error_deg"] for r in history], "-r")
    axes[row].set_ylabel("Heading err (deg)")
    axes[row].grid(True, alpha=0.3)
    row += 1

    axes[row].plot(times, [r["roll_deg"] for r in history], "-m")
    axes[row].set_ylabel("Roll (deg)")
    axes[row].grid(True, alpha=0.3)
    row += 1

    axes[row].plot(times, [r["altitude_ft"] for r in history], "-k")
    axes[row].set_ylabel("Altitude (ft)")
    axes[row].grid(True, alpha=0.3)
    row += 1

    axes[row].plot(times, [r["speed_kts"] for r in history], color="orange")
    axes[row].set_ylabel("Speed (kts)")
    axes[row].grid(True, alpha=0.3)
    row += 1

    axes[row].plot(times, [r["aileron_cmd"] for r in history], label="Aileron")
    axes[row].plot(times, [r["elevator_cmd"] for r in history], label="Elevator")
    axes[row].plot(times, [r["throttle_cmd"] for r in history], label="Throttle")
    axes[row].set_ylabel("Surface cmd")
    axes[row].legend(fontsize=8)
    axes[row].grid(True, alpha=0.3)
    row += 1

    if has_recovery:
        axes[row].plot(
            times, [int(r["recovery_mode"]) for r in history], "-r", drawstyle="steps-post"
        )
        axes[row].set_ylabel("Recovery")
        axes[row].set_ylim(-0.1, 1.1)
        axes[row].grid(True, alpha=0.3)
        row += 1

    axes[row].set_xlabel("Sim time (sec)")
    fig.suptitle(
        "SafeGuidanceAdapter Heading Response\n"
        f"final_err={metrics['final_abs_heading_error']:.2f}° "
        f"mean_last100={metrics['mean_abs_heading_error_last_100']:.2f}° "
        f"min_alt={metrics['min_altitude_ft']:.0f} ft "
        f"recovery={metrics['recovery_count']}"
    )
    fig.tight_layout()
    fig.savefig(HEADING_PLOT, dpi=150)
    plt.close(fig)


def write_waypoint_csv(rows: list[dict]) -> None:
    WP_LOG.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with WP_LOG.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_waypoint(result: dict) -> None:
    WP_TRAJ_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Trajectory")
    ax.scatter(
        [result["trajectory_x"][0]], [result["trajectory_y"][0]], c="green", s=120, label="Start"
    )
    ax.scatter(
        [result["trajectory_x"][-1]], [result["trajectory_y"][-1]], c="red", s=120, marker="X", label="End"
    )
    for wp in result["waypoints"]:
        color = "gold" if wp["captured"] else "orange"
        marker = "s" if wp["captured"] else "^"
        ax.scatter([wp["x_m"]], [wp["y_m"]], c=color, s=140, marker=marker, zorder=5)
        circle = plt.Circle((wp["x_m"], wp["y_m"]), CAPTURE_RADIUS_M, fill=False, linestyle="--", color="gray")
        ax.add_patch(circle)
        ax.annotate(wp["name"], (wp["x_m"], wp["y_m"]), xytext=(8, 8), textcoords="offset points")

    ax.set_title(
        f"Random Waypoint Trajectory (SafeGuidanceAdapter)\n"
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
        ax.set_title("Distance to Active Waypoint (SafeGuidanceAdapter)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Distance (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(WP_DIST_PLOT, dpi=150)
        plt.close(fig)


def assess_heading(metrics: dict) -> str:
    checks = [
        metrics["min_altitude_ft"] > 1000,
        metrics["min_speed_kts"] > 60,
        metrics["max_abs_roll_deg"] < 45,
        metrics["mean_abs_heading_error_last_100"] < 20,
    ]
    if all(checks):
        return "PASS"
    if metrics["min_altitude_ft"] > 1000 and metrics["min_speed_kts"] > 60:
        return "PARTIAL"
    return "FAIL"


def assess_waypoint(result: dict) -> str:
    if result["captured_count"] >= 1:
        return "PASS"
    if result["final_distance"] < 791.0:
        return "PARTIAL"
    return "FAIL"


def main() -> int:
    print("=== SafeGuidanceAdapter Evaluation ===")

    print("\n--- Test A: Heading Target (+30 deg) ---")
    heading = run_heading_test()
    plot_heading(heading["history"], heading)
    heading_status = assess_heading(heading)
    print(f"final_abs_heading_error={heading['final_abs_heading_error']:.2f}°")
    print(f"mean_abs_heading_error_last_100={heading['mean_abs_heading_error_last_100']:.2f}°")
    print(f"max_abs_roll_deg={heading['max_abs_roll_deg']:.2f}°")
    print(f"min_altitude_ft={heading['min_altitude_ft']:.1f}")
    print(f"min_speed_kts={heading['min_speed_kts']:.1f}")
    print(f"recovery_count={heading['recovery_count']}")
    print(f"crashed_or_low_altitude={heading['crashed_or_low_altitude']}")
    print(f"heading_status={heading_status}")

    print("\n--- Test B: Waypoint Rerun ---")
    waypoint = run_waypoint_test()
    write_waypoint_csv(waypoint["rows"])
    plot_waypoint(waypoint)
    waypoint_status = assess_waypoint(waypoint)
    print(f"captured={waypoint['captured_count']}/{len(WAYPOINT_SPECS)}")
    print(f"final_distance_m={waypoint['final_distance']:.2f}")
    print(f"recovery_count={waypoint['recovery_count']}")
    print(f"waypoint_status={waypoint_status}")

    overall = "PASS" if heading_status == "PASS" and waypoint_status in ("PASS", "PARTIAL") else (
        "PARTIAL" if heading_status != "FAIL" else "FAIL"
    )
    print(f"\n=== Overall: {overall} ===")
    print(f"[output] heading plot: {HEADING_PLOT}")
    print(f"[output] waypoint CSV: {WP_LOG}")
    print(f"[output] waypoint traj: {WP_TRAJ_PLOT}")
    print(f"[output] waypoint dist: {WP_DIST_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
