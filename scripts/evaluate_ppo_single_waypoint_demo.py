"""Evaluate PPO single-waypoint easy demo vs random baseline (Task-DEMO-02)."""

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

MODEL_PATH = OUTPUT_DIR / "models" / "ppo_single_waypoint_demo.zip"
PPO_EVAL_CSV = OUTPUT_DIR / "logs" / "ppo_single_waypoint_eval.csv"
RANDOM_EVAL_CSV = OUTPUT_DIR / "logs" / "random_single_waypoint_eval.csv"
TRAJ_BEST_PLOT = OUTPUT_DIR / "plots" / "ppo_single_waypoint_trajectory_best.png"
TRAJ_WORST_PLOT = OUTPUT_DIR / "plots" / "ppo_single_waypoint_trajectory_worst.png"
DIST_BEST_PLOT = OUTPUT_DIR / "plots" / "ppo_single_waypoint_distance_best.png"
REWARD_PLOT = OUTPUT_DIR / "plots" / "ppo_single_waypoint_training_curve.png"
CAPTURE_RADIUS_M = 250.0


def make_env() -> JSBSimWaypointDemoEnv:
    return JSBSimWaypointDemoEnv(curriculum_mode="single_easy")


def run_episode(env: JSBSimWaypointDemoEnv, model: PPO | None, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    trajectory_x = [info["local_x_m"]]
    trajectory_y = [info["local_y_m"]]
    distances = []
    rewards = []
    waypoints = list(info["waypoints"])
    total_waypoints = info.get("total_waypoints", len(waypoints))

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
    captured = info["captured_count"] >= 1
    return {
        "captured": captured,
        "captured_count": info["captured_count"],
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "total_waypoints": total_waypoints,
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
        "mission_complete": info.get("mission_complete", False),
        "unsafe_termination": info.get("unsafe_termination", False),
    }


def evaluate_policy(
    label: str, model: PPO | None, episodes: int, base_seed: int = 42
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    details: list[dict] = []
    env = make_env()
    try:
        for ep in range(episodes):
            result = run_episode(env, model, seed=base_seed + ep)
            details.append(result)
            rows.append(
                {
                    "policy": label,
                    "episode": ep,
                    "success": int(result["captured"]),
                    "captured_count": result["captured_count"],
                    "final_distance_m": result["final_distance"],
                    "total_reward": result["total_reward"],
                    "episode_length": result["episode_length"],
                    "mission_complete": int(result["mission_complete"]),
                    "unsafe_termination": int(result["unsafe_termination"]),
                }
            )
            total_wp = result["total_waypoints"]
            print(
                f"[{label}] ep={ep} captured={result['captured_count']}/{total_wp} "
                f"success={result['captured']} final_dist={result['final_distance']:.1f}m "
                f"reward={result['total_reward']:.2f}"
            )
    finally:
        env.close()
    return rows, details


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_best_episode(details: list[dict]) -> dict:
    captured = [d for d in details if d["captured"]]
    if captured:
        return min(captured, key=lambda d: d["final_distance"])
    return min(details, key=lambda d: d["final_distance"])


def select_worst_episode(details: list[dict]) -> dict:
    not_captured = [d for d in details if not d["captured"]]
    if not_captured:
        return max(not_captured, key=lambda d: d["final_distance"])
    return max(details, key=lambda d: d["final_distance"])


def plot_trajectory(result: dict, path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_wp = result.get("total_waypoints", len(result["waypoints"]))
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
    success_label = "CAPTURED" if result["captured"] else "NOT CAPTURED"
    ax.set_title(
        f"{title}\n{success_label} | Captured: {result['captured_count']}/{total_wp} | "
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
    success_label = "CAPTURED" if result["captured"] else "NOT CAPTURED"
    ax.set_title(f"Distance to Waypoint ({success_label})")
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
        window = min(20, len(rewards))
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax.plot(
            range(window, len(rewards) + 1),
            smoothed,
            "-r",
            linewidth=2,
            label=f"Moving avg ({window})",
        )
    ax.set_title("PPO Single Waypoint Demo Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_rows(rows: list[dict]) -> dict:
    return {
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "mean_final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_reward": float(np.mean([r["total_reward"] for r in rows])),
        "mean_episode_length": float(np.mean([r["episode_length"] for r in rows])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PPO single-waypoint easy demo")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    print("=== Task-DEMO-02: PPO Single Waypoint Easy Demo Evaluation ===")
    if not MODEL_PATH.exists():
        print(f"[error] model not found: {MODEL_PATH}")
        return 1

    model = PPO.load(str(MODEL_PATH))
    ppo_rows, ppo_details = evaluate_policy("ppo", model, args.episodes)
    random_rows, _ = evaluate_policy("random", None, args.episodes, base_seed=242)

    write_csv(PPO_EVAL_CSV, ppo_rows)
    write_csv(RANDOM_EVAL_CSV, random_rows)

    best = select_best_episode(ppo_details)
    worst = select_worst_episode(ppo_details)
    plot_trajectory(best, TRAJ_BEST_PLOT, "PPO Single Waypoint — Best Episode")
    plot_trajectory(worst, TRAJ_WORST_PLOT, "PPO Single Waypoint — Worst Episode")
    plot_distance(best, DIST_BEST_PLOT)
    plot_training_curve(
        OUTPUT_DIR / "logs" / "ppo_single_waypoint_training_summary.json", REWARD_PLOT
    )

    ppo_summary = summarize_rows(ppo_rows)
    random_summary = summarize_rows(random_rows)

    print("\n=== Comparison ===")
    print(
        f"PPO:    success_rate={ppo_summary['success_rate']:.1%} "
        f"final_dist={ppo_summary['mean_final_distance_m']:.1f}m "
        f"mean_reward={ppo_summary['mean_reward']:.2f}"
    )
    print(
        f"Random: success_rate={random_summary['success_rate']:.1%} "
        f"final_dist={random_summary['mean_final_distance_m']:.1f}m "
        f"mean_reward={random_summary['mean_reward']:.2f}"
    )
    print(f"[best episode] captured={best['captured']} final_dist={best['final_distance']:.1f}m")
    print(f"[output] {PPO_EVAL_CSV}")
    print(f"[output] {RANDOM_EVAL_CSV}")
    print(f"[output] {TRAJ_BEST_PLOT}")
    print(f"[output] {TRAJ_WORST_PLOT}")
    print(f"[output] {DIST_BEST_PLOT}")
    print(f"[output] {REWARD_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
