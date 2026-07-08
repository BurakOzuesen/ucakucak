"""Evaluate PPO waypoint demo vs random baseline (Task-DEMO-01)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimWaypointDemoEnv

MODEL_PATH = OUTPUT_DIR / "models" / "ppo_waypoint_demo.zip"
PPO_EVAL_CSV = OUTPUT_DIR / "logs" / "ppo_waypoint_eval.csv"
RANDOM_EVAL_CSV = OUTPUT_DIR / "logs" / "random_waypoint_demo_eval.csv"
TRAJ_PLOT = OUTPUT_DIR / "plots" / "ppo_waypoint_demo_trajectory_ep0.png"
DIST_PLOT = OUTPUT_DIR / "plots" / "ppo_waypoint_demo_distance_ep0.png"
REWARD_PLOT = OUTPUT_DIR / "plots" / "ppo_waypoint_demo_training_curve.png"
CAPTURE_RADIUS_M = 200.0


def run_episode(env: JSBSimWaypointDemoEnv, model: PPO | None, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    trajectory_x = [info["local_x_m"]]
    trajectory_y = [info["local_y_m"]]
    distances = []
    rewards = []
    waypoints = list(info["waypoints"])

    terminated = truncated = False
    while not (terminated or truncated):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])
        distances.append(info["distance_to_waypoint_m"])
        rewards.append(reward)

    final_wp_idx = min(info["active_waypoint_index"], len(waypoints) - 1)
    final_wp = waypoints[final_wp_idx]
    final_distance = float(
        np.hypot(info["local_x_m"] - final_wp[0], info["local_y_m"] - final_wp[1])
    )
    return {
        "captured_count": info["captured_count"],
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
        "mission_complete": info.get("mission_complete", False),
    }


def evaluate_policy(
    label: str, model: PPO | None, episodes: int, base_seed: int = 42
) -> tuple[list[dict], dict | None]:
    rows: list[dict] = []
    first_detail: dict | None = None
    env = JSBSimWaypointDemoEnv()
    try:
        for ep in range(episodes):
            result = run_episode(env, model, seed=base_seed + ep)
            if ep == 0:
                first_detail = result
            rows.append(
                {
                    "policy": label,
                    "episode": ep,
                    "captured_count": result["captured_count"],
                    "final_distance_m": result["final_distance"],
                    "total_reward": result["total_reward"],
                    "episode_length": result["episode_length"],
                    "mission_complete": int(result["mission_complete"]),
                }
            )
            print(
                f"[{label}] ep={ep} captured={result['captured_count']}/3 "
                f"final_dist={result['final_distance']:.1f}m reward={result['total_reward']:.2f}"
            )
    finally:
        env.close()
    return rows, first_detail


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectory(result: dict, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Path")
    ax.scatter(
        [result["trajectory_x"][0]],
        [result["trajectory_y"][0]],
        c="green",
        s=120,
        label="Start",
        zorder=5,
    )
    ax.scatter(
        [result["end_x"]], [result["end_y"]], c="red", s=120, marker="X", label="End", zorder=5
    )
    for idx, (x, y) in enumerate(result["waypoints"], start=1):
        captured = idx <= result["captured_count"]
        ax.scatter(
            [x],
            [y],
            c="gold" if captured else "orange",
            s=140,
            marker="s" if captured else "^",
            zorder=5,
        )
        circle = plt.Circle((x, y), CAPTURE_RADIUS_M, fill=False, linestyle="--", color="gray")
        ax.add_patch(circle)
        ax.annotate(f"WP{idx}", (x, y), xytext=(8, 8), textcoords="offset points")
    ax.set_title(
        f"{title}\nCaptured: {result['captured_count']}/3 | "
        f"Final distance: {result['final_distance']:.1f} m"
    )
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distance(result: dict, path: Path) -> None:
    if not result["distances"]:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(result["distances"]) + 1), result["distances"], "-b")
    ax.axhline(CAPTURE_RADIUS_M, color="gray", linestyle="--", label="Capture radius")
    ax.set_title("Distance to Active Waypoint (PPO Demo ep0)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curve(summary_path: Path, path: Path) -> None:
    if not summary_path.exists():
        return
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    rewards = summary.get("episode_rewards", [])
    if not rewards:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(rewards) + 1), rewards, "-b", alpha=0.6, label="Episode reward")
    if len(rewards) >= 5:
        window = min(10, len(rewards))
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax.plot(
            range(window, len(rewards) + 1),
            smoothed,
            "-r",
            linewidth=2,
            label=f"Moving avg ({window})",
        )
    ax.set_title("PPO Waypoint Demo Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_rows(rows: list[dict]) -> dict:
    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "mean_final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_reward": float(np.mean([r["total_reward"] for r in rows])),
        "mean_episode_length": float(np.mean([r["episode_length"] for r in rows])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PPO waypoint demo")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    print("=== Task-DEMO-01: PPO Waypoint Demo Evaluation ===")
    if not MODEL_PATH.exists():
        print(f"[error] model not found: {MODEL_PATH}")
        return 1

    model = PPO.load(str(MODEL_PATH))
    ppo_rows, ppo_detail = evaluate_policy("ppo", model, args.episodes)
    random_rows, _ = evaluate_policy("random", None, args.episodes, base_seed=142)

    write_csv(PPO_EVAL_CSV, ppo_rows)
    write_csv(RANDOM_EVAL_CSV, random_rows)

    if ppo_detail:
        plot_trajectory(ppo_detail, TRAJ_PLOT, "PPO Waypoint Demo Trajectory (ep0)")
        plot_distance(ppo_detail, DIST_PLOT)
    plot_training_curve(
        OUTPUT_DIR / "logs" / "ppo_waypoint_training_summary.json", REWARD_PLOT
    )

    ppo_summary = summarize_rows(ppo_rows)
    random_summary = summarize_rows(random_rows)

    print("\n=== Comparison ===")
    print(
        f"PPO:    captured={ppo_summary['mean_captured']:.2f} "
        f"final_dist={ppo_summary['mean_final_distance_m']:.1f}m "
        f"mean_reward={ppo_summary['mean_reward']:.2f}"
    )
    print(
        f"Random: captured={random_summary['mean_captured']:.2f} "
        f"final_dist={random_summary['mean_final_distance_m']:.1f}m "
        f"mean_reward={random_summary['mean_reward']:.2f}"
    )
    print(f"[output] {PPO_EVAL_CSV}")
    print(f"[output] {RANDOM_EVAL_CSV}")
    print(f"[output] {TRAJ_PLOT}")
    print(f"[output] {DIST_PLOT}")
    print(f"[output] {REWARD_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
