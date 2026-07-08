"""Visualization helpers for TASK-DEMO-FINAL (trajectory, annotated PNG, GIF replay)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def _wp_switch_steps(trace_rows: list[dict[str, Any]]) -> list[int]:
    if not trace_rows:
        return []
    switches: list[int] = []
    prev = int(trace_rows[0].get("active_waypoint_index", 0))
    for row in trace_rows[1:]:
        cur = int(row.get("active_waypoint_index", prev))
        if cur != prev:
            switches.append(int(row.get("step", 0)))
            prev = cur
    return switches


def plot_demo_distance(
    result: dict[str, Any],
    out_path: Path,
    *,
    title: str,
) -> None:
    distances = result.get("distances", [])
    if not distances:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    radius = float(result.get("capture_radius_m", 200.0))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(distances, "-b", linewidth=1.5)
    ax.axhline(radius, linestyle="--", color="gray", label=f"Capture radius ({radius:.0f} m)")
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance to active WP (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_demo_trajectory(
    result: dict[str, Any],
    out_path: Path,
    *,
    title: str,
    trace_rows: list[dict[str, Any]] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture_radius = float(result.get("capture_radius_m", 200.0))
    captured = int(result["captured_count"])
    events = result.get("capture_events", [])
    trace_rows = trace_rows or result.get("trace_rows", [])

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Path")
    ax.scatter(
        [result["trajectory_x"][0]],
        [result["trajectory_y"][0]],
        c="green",
        s=140,
        zorder=5,
        label="Start",
    )
    ax.scatter(
        [result["end_x"]],
        [result["end_y"]],
        c="red",
        s=140,
        marker="X",
        zorder=5,
        label="End",
    )

    for idx, (x, y) in enumerate(result["waypoints"], start=1):
        ax.scatter([x], [y], c="orange", s=120, marker="s", zorder=4)
        ax.add_patch(
            plt.Circle(
                (x, y),
                capture_radius,
                fill=False,
                linestyle="--",
                color="gray",
                alpha=0.7,
            )
        )
        ax.annotate(f"WP{idx}", (x, y), xytext=(8, 8), textcoords="offset points")

    for switch_step in _wp_switch_steps(trace_rows):
        if 0 <= switch_step < len(result["trajectory_x"]):
            ax.axvline(
                result["trajectory_x"][switch_step],
                color="darkorange",
                linestyle=":",
                alpha=0.35,
                linewidth=1.0,
            )

    for event in events:
        wp_idx = int(event["waypoint_index"]) + 1
        ex = float(event["aircraft_local_x_m"])
        ey = float(event["aircraft_local_y_m"])
        dist = float(event["distance_to_waypoint_m"])
        step = int(event["step"])
        ax.scatter([ex], [ey], c="magenta", s=160, marker="*", zorder=6)
        ax.annotate(
            f"WP{wp_idx} captured @ step {step}, dist {dist:.0f} m",
            (ex, ey),
            xytext=(10, -14),
            textcoords="offset points",
            fontsize=8,
            color="purple",
        )

    ax.set_title(
        f"{title}\n"
        f"Captured {captured}/{result['total_waypoints']} | "
        f"capture_radius={capture_radius:.0f} m | "
        f"FinalDist {result['final_distance']:.1f} m"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_demo_annotated(
    result: dict[str, Any],
    out_path: Path,
    *,
    title: str = "Demo 3-Waypoint Success",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture_radius = float(result.get("capture_radius_m", 200.0))
    events = result.get("capture_events", [])

    fig, ax = plt.subplots(figsize=(13, 9))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2.5, label="Flight path")
    ax.scatter(
        [result["trajectory_x"][0]],
        [result["trajectory_y"][0]],
        c="green",
        s=180,
        zorder=5,
        label="Start",
    )
    ax.scatter(
        [result["end_x"]],
        [result["end_y"]],
        c="red",
        s=180,
        marker="X",
        zorder=5,
        label="End",
    )

    for idx, (x, y) in enumerate(result["waypoints"], start=1):
        ax.scatter([x], [y], c="gold", s=150, marker="s", edgecolors="black", zorder=4)
        ax.add_patch(
            plt.Circle((x, y), capture_radius, fill=False, linestyle="--", color="gray", alpha=0.6)
        )
        ax.annotate(f"WP{idx}", (x, y), xytext=(10, 10), textcoords="offset points", fontsize=11)

    for event in events:
        wp_idx = int(event["waypoint_index"]) + 1
        ex = float(event["aircraft_local_x_m"])
        ey = float(event["aircraft_local_y_m"])
        ax.scatter([ex], [ey], c="magenta", s=220, marker="*", zorder=6)
        ax.annotate(
            f"Captured WP{wp_idx}",
            (ex, ey),
            xytext=(14, 14),
            textcoords="offset points",
            fontsize=13,
            fontweight="bold",
            color="purple",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
        )

    ax.set_title(
        f"{title}\n"
        f"{int(result['captured_count'])}/3 waypoints | "
        f"radius={capture_radius:.0f} m | "
        f"reward={result.get('total_reward', 0):.0f}"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_replay_gif(
    result: dict[str, Any],
    trace_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    fps: int = 10,
    max_frames: int = 300,
    min_frames: int = 100,
) -> None:
    if not trace_rows:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture_radius = float(result.get("capture_radius_m", 200.0))
    waypoints = result["waypoints"]
    n = len(trace_rows)
    if n > max_frames:
        indices = np.linspace(0, n - 1, max_frames, dtype=int)
    elif n < min_frames and n > 1:
        indices = np.linspace(0, n - 1, min_frames, dtype=int)
        indices = np.clip(indices, 0, n - 1)
    else:
        indices = np.arange(n)

    xs = [float(r["local_x_m"]) for r in trace_rows]
    ys = [float(r["local_y_m"]) for r in trace_rows]

    fig, ax = plt.subplots(figsize=(10, 8))

    def _frame_limits() -> tuple[float, float, float, float]:
        all_x = xs + [wp[0] for wp in waypoints]
        all_y = ys + [wp[1] for wp in waypoints]
        pad = capture_radius * 1.5
        return (
            min(all_x) - pad,
            max(all_x) + pad,
            min(all_y) - pad,
            max(all_y) + pad,
        )

    x0, x1, y0, y1 = _frame_limits()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)

    path_line, = ax.plot([], [], "-b", linewidth=2, label="Trail")
    aircraft_marker, = ax.plot([], [], "^", color="cyan", markersize=12, label="Aircraft")
    wp_artists: list[Any] = []
    circle_artists: list[Any] = []

    for idx, (wx, wy) in enumerate(waypoints, start=1):
        circ = plt.Circle((wx, wy), capture_radius, fill=False, linestyle="--", color="gray", alpha=0.5)
        ax.add_patch(circ)
        circle_artists.append(circ)
        pt, = ax.plot([wx], [wy], "s", color="orange", markersize=8)
        wp_artists.append(pt)
        ax.annotate(f"WP{idx}", (wx, wy), xytext=(6, 6), textcoords="offset points", fontsize=9)

    title_text = ax.set_title("")

    def update(frame_i: int) -> list[Any]:
        i = int(indices[frame_i])
        row = trace_rows[i]
        path_line.set_data(xs[: i + 1], ys[: i + 1])
        aircraft_marker.set_data([xs[i]], [ys[i]])
        active = int(row.get("active_waypoint_index", 0))
        captured = int(row.get("captured_count", 0))
        dist = float(row.get("distance_to_waypoint_m", 0.0))
        step = int(row.get("step", i + 1))

        for j, (circ, pt) in enumerate(zip(circle_artists, wp_artists)):
            if j == active:
                circ.set_edgecolor("red")
                circ.set_linewidth(2.5)
                circ.set_alpha(0.9)
                pt.set_color("red")
                pt.set_markersize(12)
            else:
                circ.set_edgecolor("gray")
                circ.set_linewidth(1.0)
                circ.set_alpha(0.4)
                pt.set_color("orange")
                pt.set_markersize(8)

        title_text.set_text(
            f"step={step} | active WP{active + 1} | captured {captured}/3 | dist {dist:.0f} m"
        )
        return [path_line, aircraft_marker, title_text, *wp_artists]

    anim = FuncAnimation(fig, update, frames=len(indices), interval=1000 // fps, blit=False)
    writer = PillowWriter(fps=fps)
    anim.save(str(out_path), writer=writer)
    plt.close(fig)


def plot_training_curve(eval_rows: list[dict[str, Any]], out_path: Path, *, title: str) -> None:
    if not eval_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    timesteps = [int(r["timesteps"]) for r in eval_rows if "timesteps" in r]
    captured = [float(r.get("mean_captured_waypoints", r.get("mean_captured", 0.0))) for r in eval_rows]
    if not timesteps:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(timesteps, captured, "-o", linewidth=2, label="Mean captured")
    ax.axhline(2.0, linestyle="--", color="gray", alpha=0.7, label="PASS threshold (2.0)")
    ax.set_title(title)
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean captured waypoints")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_policy_comparison(
    ppo: dict[str, float],
    random: dict[str, float],
    teacher: dict[str, float],
    out_path: Path,
    *,
    title: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Captured", "Final Dist", "Reward"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(3)
    w = 0.25
    ax.bar(
        x - w,
        [ppo.get("mean_captured", 0.0), ppo.get("mean_final_distance_m", 0.0), ppo.get("mean_reward", 0.0)],
        w,
        label="PPO",
    )
    ax.bar(
        x,
        [random.get("mean_captured", 0.0), random.get("mean_final_distance_m", 0.0), random.get("mean_reward", 0.0)],
        w,
        label="Random",
    )
    ax.bar(
        x + w,
        [teacher.get("mean_captured", 0.0), teacher.get("mean_final_distance_m", 0.0), teacher.get("mean_reward", 0.0)],
        w,
        label="Teacher",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
