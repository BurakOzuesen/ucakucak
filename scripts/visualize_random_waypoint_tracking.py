"""Task-02A: Random waypoint trajectory visualization with guidance adapter."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import (
    JSBSimGymEnv,
    SafeGuidanceAdapter,
    SimplePIDGuidanceAdapter,
)

OUTPUT_DIR = ROOT / "outputs"
LOG_PATH = OUTPUT_DIR / "logs" / "random_waypoint_tracking.csv"
TRAJ_PLOT_PATH = OUTPUT_DIR / "plots" / "random_waypoint_trajectory.png"
DIST_PLOT_PATH = OUTPUT_DIR / "plots" / "random_waypoint_distance.png"

CAPTURE_RADIUS_M = 150.0
TARGET_ALTITUDE_FT = 3100.0
TARGET_SPEED_KTS = 105.0


@dataclass
class Waypoint:
    name: str
    x_m: float
    y_m: float
    captured: bool = False


WAYPOINTS = [
    Waypoint("WP1", 300.0, 1000.0),
    Waypoint("WP2", -400.0, 2000.0),
    Waypoint("WP3", 200.0, 3000.0),
]


def bearing_deg(from_x: float, from_y: float, to_x: float, to_y: float) -> float:
    dx = to_x - from_x
    dy = to_y - from_y
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def distance_m(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.hypot(x2 - x1, y2 - y1))


def make_adapter(name: str):
    if name == "safe":
        return SafeGuidanceAdapter()
    if name == "simple":
        return SimplePIDGuidanceAdapter()
    raise ValueError(f"Unknown adapter: {name}")


def run_episode(
    adapter_name: str = "simple",
    max_steps: int = 800,
    sim_steps_per_env_step: int = 1,
) -> dict:
    adapter = make_adapter(adapter_name)
    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=adapter,
        init_altitude_ft=3000.0,
        init_speed_kts=100.0,
        init_heading_deg=0.0,
        max_steps=max_steps,
        sim_steps_per_env_step=sim_steps_per_env_step,
    )

    for wp in WAYPOINTS:
        wp.captured = False

    rows: list[dict] = []
    trajectory_x: list[float] = []
    trajectory_y: list[float] = []
    distances: list[float] = []
    rewards: list[float] = []

    active_index = 0
    captured_count = 0
    zero_action = np.zeros(3, dtype=np.float32)

    try:
        _, info = env.reset()
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])

        for step_idx in range(1, env.max_steps + 1):
            wp = WAYPOINTS[active_index]
            local_x = info["local_x_m"]
            local_y = info["local_y_m"]
            dist = distance_m(local_x, local_y, wp.x_m, wp.y_m)
            target_heading = bearing_deg(local_x, local_y, wp.x_m, wp.y_m)

            env.set_targets(TARGET_ALTITUDE_FT, TARGET_SPEED_KTS, target_heading)
            _, reward, terminated, truncated, info = env.step(zero_action)

            captured = dist < CAPTURE_RADIUS_M
            if captured and not wp.captured:
                wp.captured = True
                captured_count += 1
                if active_index < len(WAYPOINTS) - 1:
                    active_index += 1

            rows.append(
                {
                    "step": step_idx,
                    "active_waypoint_index": active_index,
                    "local_x_m": local_x,
                    "local_y_m": local_y,
                    "waypoint_x_m": wp.x_m,
                    "waypoint_y_m": wp.y_m,
                    "distance_to_waypoint_m": dist,
                    "target_heading_deg": target_heading,
                    "current_heading_deg": info["current_heading_deg"],
                    "heading_error_deg": info["heading_error_deg"],
                    "altitude_ft": info["current_altitude_ft"],
                    "speed_kts": info["current_speed_kts"],
                    "reward": reward,
                    "captured": int(captured),
                }
            )

            trajectory_x.append(info["local_x_m"])
            trajectory_y.append(info["local_y_m"])
            distances.append(dist)
            rewards.append(reward)

            if captured_count >= len(WAYPOINTS):
                terminated = True
                break
            if terminated or truncated:
                break

        final_wp = WAYPOINTS[min(active_index, len(WAYPOINTS) - 1)]
        final_distance = distance_m(
            info["local_x_m"], info["local_y_m"], final_wp.x_m, final_wp.y_m
        )

        return {
            "rows": rows,
            "trajectory_x": trajectory_x,
            "trajectory_y": trajectory_y,
            "distances": distances,
            "rewards": rewards,
            "captured_count": captured_count,
            "final_distance": final_distance,
            "start_x": trajectory_x[0],
            "start_y": trajectory_y[0],
            "end_x": trajectory_x[-1],
            "end_y": trajectory_y[-1],
            "adapter_name": adapter_name,
        }
    finally:
        env.close()


def write_csv(rows: list[dict], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectory(result: dict, traj_plot_path: Path) -> None:
    traj_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(
        result["trajectory_x"],
        result["trajectory_y"],
        "-b",
        linewidth=2,
        label="Aircraft trajectory",
    )
    ax.scatter(
        [result["start_x"]],
        [result["start_y"]],
        c="green",
        s=120,
        marker="o",
        label="Start",
        zorder=5,
    )
    ax.scatter(
        [result["end_x"]],
        [result["end_y"]],
        c="red",
        s=120,
        marker="X",
        label="End",
        zorder=5,
    )

    for wp in WAYPOINTS:
        marker = "s" if wp.captured else "^"
        color = "gold" if wp.captured else "orange"
        ax.scatter([wp.x_m], [wp.y_m], c=color, s=140, marker=marker, zorder=5)
        circle = plt.Circle(
            (wp.x_m, wp.y_m),
            CAPTURE_RADIUS_M,
            fill=False,
            linestyle="--",
            color="gray",
            alpha=0.7,
        )
        ax.add_patch(circle)
        ax.annotate(
            wp.name,
            (wp.x_m, wp.y_m),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=10,
            fontweight="bold",
        )

    mean_reward = float(np.mean(result["rewards"])) if result["rewards"] else 0.0
    adapter_label = result.get("adapter_name", "simple")
    ax.set_title(
        f"Random Waypoint Trajectory ({adapter_label} guidance)\n"
        f"Captured: {result['captured_count']}/{len(WAYPOINTS)} | "
        f"Final distance: {result['final_distance']:.1f} m | "
        f"Mean reward: {mean_reward:.3f}"
    )
    ax.set_xlabel("Local X (m) — East")
    ax.set_ylabel("Local Y (m) — North")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(traj_plot_path, dpi=150)
    plt.close(fig)


def plot_distance(result: dict, dist_plot_path: Path) -> None:
    if not result["distances"]:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    steps = range(1, len(result["distances"]) + 1)
    ax.plot(steps, result["distances"], "-b", linewidth=2)
    ax.axhline(
        CAPTURE_RADIUS_M,
        color="gray",
        linestyle="--",
        label=f"Capture radius ({CAPTURE_RADIUS_M:.0f} m)",
    )
    ax.set_title("Distance to Active Waypoint")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(dist_plot_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Waypoint trajectory visualization")
    parser.add_argument(
        "--adapter",
        choices=["simple", "safe"],
        default="simple",
        help="Guidance adapter to use",
    )
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--sim-steps-per-env-step", type=int, default=1)
    parser.add_argument("--log-path", type=Path, default=LOG_PATH)
    parser.add_argument("--traj-plot", type=Path, default=TRAJ_PLOT_PATH)
    parser.add_argument("--dist-plot", type=Path, default=DIST_PLOT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"=== Task-02A: Random Waypoint Visualization ({args.adapter}) ===")
    result = run_episode(
        adapter_name=args.adapter,
        max_steps=args.max_steps,
        sim_steps_per_env_step=args.sim_steps_per_env_step,
    )
    write_csv(result["rows"], args.log_path)
    plot_trajectory(result, args.traj_plot)
    plot_distance(result, args.dist_plot)

    print(f"[output] CSV: {args.log_path}")
    print(f"[output] Trajectory plot: {args.traj_plot}")
    print(f"[output] Distance plot: {args.dist_plot}")
    print(f"[summary] captured={result['captured_count']}/{len(WAYPOINTS)}")
    print(f"[summary] final_distance_m={result['final_distance']:.2f}")
    print(
        f"[summary] trajectory_length="
        f"{len(result['trajectory_x'])} points, steps={len(result['rows'])}"
    )
    print("Random waypoint visualization smoke test completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
