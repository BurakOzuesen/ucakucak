"""Shared capture audit helpers for TASK-RL-03 visual verification."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from rl_benchmark_env import JSBSimWaypointDemoEnv
from rl_benchmark_env.learnability_config import curriculum_from_dict, learnability_from_dict

CAPTURE_EVENT_FIELDS = [
    "episode",
    "waypoint_index",
    "step",
    "sim_time_sec",
    "aircraft_local_x_m",
    "aircraft_local_y_m",
    "waypoint_x_m",
    "waypoint_y_m",
    "distance_to_waypoint_m",
    "capture_radius_m",
    "distance_ratio",
    "strict_valid",
    "captured_bool",
]


def make_env_from_cfg(
    cfg: dict[str, Any],
    mode: str,
    *,
    capture_radius_m: float | None = None,
    max_steps: int | None = None,
) -> JSBSimWaypointDemoEnv:
    curriculum = curriculum_from_dict(cfg["curriculum"])
    if capture_radius_m is not None:
        curriculum.capture_radius_m = capture_radius_m
    if max_steps is not None:
        curriculum.max_steps = max_steps
    learnability = learnability_from_dict(cfg["learnability"])
    return JSBSimWaypointDemoEnv(
        curriculum_mode="random_3wp_easy",
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode=mode,  # type: ignore[arg-type]
        learnability_params=learnability,
    )


def run_episode_with_capture_log(
    env: JSBSimWaypointDemoEnv,
    model: PPO | None,
    seed: int,
    *,
    episode_index: int = 0,
    deterministic: bool = True,
    trace_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    waypoints = list(info["waypoints"])
    total_wp = int(info["total_waypoints"])
    trajectory_x = [float(info["local_x_m"])]
    trajectory_y = [float(info["local_y_m"])]
    distances: list[float] = []
    rewards: list[float] = []
    capture_events: list[dict[str, Any]] = []

    terminated = truncated = False
    unsafe = False
    step_idx = 0
    while not (terminated or truncated):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        step_idx += 1
        trajectory_x.append(float(info["local_x_m"]))
        trajectory_y.append(float(info["local_y_m"]))
        distances.append(float(info["distance_to_waypoint_m"]))
        rewards.append(float(reward))
        unsafe = unsafe or bool(info.get("unsafe_termination", False))

        if trace_rows is not None:
            trace_rows.append(
                {
                    "episode": episode_index,
                    "step": step_idx,
                    "sim_time_sec": float(info.get("sim_time_sec", 0.0)),
                    "local_x_m": float(info["local_x_m"]),
                    "local_y_m": float(info["local_y_m"]),
                    "distance_to_waypoint_m": float(info["distance_to_waypoint_m"]),
                    "active_waypoint_index": int(info["active_waypoint_index"]),
                    "captured_count": int(info["captured_count"]),
                    "capture_event": int(bool(info.get("capture_event", False))),
                }
            )

        if info.get("capture_event") and info.get("capture_event_details"):
            event = dict(info["capture_event_details"])
            event["episode"] = episode_index
            capture_events.append(event)

    final_wp_idx = min(int(info["active_waypoint_index"]), len(waypoints) - 1)
    final_wp = waypoints[final_wp_idx]
    final_distance = float(
        np.hypot(float(info["local_x_m"]) - final_wp[0], float(info["local_y_m"]) - final_wp[1])
    )
    capture_radius = float(env.capture_radius_m)
    strict_all_valid = all(bool(e.get("strict_valid", False)) for e in capture_events)
    strict_count_valid = sum(1 for e in capture_events if e.get("strict_valid"))
    return {
        "seed": seed,
        "episode_index": episode_index,
        "captured_count": int(info["captured_count"]),
        "all_captured": int(info["captured_count"]) >= total_wp,
        "total_waypoints": total_wp,
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "unsafe_termination": int(unsafe),
        "timeout_termination": int(info.get("timeout_termination", False)),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "end_x": float(info["local_x_m"]),
        "end_y": float(info["local_y_m"]),
        "capture_events": capture_events,
        "capture_radius_m": capture_radius,
        "strict_all_captures_valid": strict_all_valid,
        "strict_valid_capture_count": strict_count_valid,
    }


def write_capture_events_csv(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CAPTURE_EVENT_FIELDS)
        writer.writeheader()
        for event in events:
            row = {field: event.get(field, "") for field in CAPTURE_EVENT_FIELDS}
            writer.writerow(row)


def write_trace_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_audited_trajectory(
    result: dict[str, Any],
    out_path: Path,
    *,
    title: str,
    plot_capture_radius_m: float | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture_radius = float(
        plot_capture_radius_m if plot_capture_radius_m is not None else result["capture_radius_m"]
    )
    captured = int(result["captured_count"])
    events = result.get("capture_events", [])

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


def summarize_capture_events(events: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for event in events:
        wp = int(event["waypoint_index"]) + 1
        dist = float(event["distance_to_waypoint_m"])
        radius = float(event["capture_radius_m"])
        ratio = float(event.get("distance_ratio", dist / max(radius, 1e-9)))
        valid = bool(event.get("strict_valid", dist <= radius))
        lines.append(
            f"WP{wp}: dist {dist:.1f} m / radius {radius:.1f} m "
            f"(ratio {ratio:.3f}) strict_valid={valid}"
        )
    return lines
