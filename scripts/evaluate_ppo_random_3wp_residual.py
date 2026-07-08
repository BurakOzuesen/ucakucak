"""Evaluate PPO residual vs random vs teacher on random 3WP (TASK-RL-02)."""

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

from rl_benchmark_env import JSBSimWaypointDemoEnv  # noqa: E402
from rl_benchmark_env.learnability_config import curriculum_from_dict, learnability_from_dict  # noqa: E402

CONFIG_JSON = OUTPUT_DIR / "logs" / "teacher_random_3wp_learnable_config.json"
PPO_MODEL = OUTPUT_DIR / "models" / "ppo_random_3wp_residual_best.zip"
PPO_CSV = OUTPUT_DIR / "logs" / "ppo_random_3wp_residual_eval.csv"
RANDOM_CSV = OUTPUT_DIR / "logs" / "random_residual_3wp_eval.csv"
TRAJ_PLOT = OUTPUT_DIR / "plots" / "ppo_random_3wp_residual_trajectory_best.png"
DIST_PLOT = OUTPUT_DIR / "plots" / "ppo_random_3wp_residual_distance_best.png"
SUMMARY_PLOT = OUTPUT_DIR / "plots" / "ppo_vs_random_vs_teacher_3wp_summary.png"


def make_env(mode: str):
    with CONFIG_JSON.open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    curriculum = curriculum_from_dict(cfg["curriculum"])
    learnability = learnability_from_dict(cfg["learnability"])
    return JSBSimWaypointDemoEnv(
        curriculum_mode="random_3wp_easy",
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode=mode,  # type: ignore[arg-type]
        learnability_params=learnability,
    ), curriculum.capture_radius_m


def run_episode(env, model, seed: int, stochastic: bool = False) -> dict:
    obs, info = env.reset(seed=seed)
    waypoints = list(info["waypoints"])
    total_wp = info["total_waypoints"]
    trajectory_x = [info["local_x_m"]]
    trajectory_y = [info["local_y_m"]]
    distances: list[float] = []
    rewards: list[float] = []

    terminated = truncated = False
    unsafe = False
    while not (terminated or truncated):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=not stochastic)
        obs, reward, terminated, truncated, info = env.step(action)
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])
        distances.append(info["distance_to_waypoint_m"])
        rewards.append(reward)
        unsafe = unsafe or bool(info.get("unsafe_termination", False))

    final_wp_idx = min(info["active_waypoint_index"], len(waypoints) - 1)
    final_wp = waypoints[final_wp_idx]
    final_distance = float(
        np.hypot(info["local_x_m"] - final_wp[0], info["local_y_m"] - final_wp[1])
    )
    return {
        "captured_count": info["captured_count"],
        "total_waypoints": total_wp,
        "all_captured": info["captured_count"] >= total_wp,
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "unsafe_termination": unsafe,
        "timeout_termination": bool(info.get("timeout_termination", False)),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "captured_flags": [i < info["captured_count"] for i in range(total_wp)],
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
    }


def eval_policy(label: str, mode: str, model, episodes: int, base_seed: int) -> tuple[list[dict], list[dict]]:
    env, _ = make_env(mode)
    rows: list[dict] = []
    details: list[dict] = []
    try:
        for ep in range(episodes):
            d = run_episode(env, model, base_seed + ep)
            details.append(d)
            rows.append(
                {
                    "policy": label,
                    "episode": ep,
                    "captured_count": d["captured_count"],
                    "all_captured": int(d["all_captured"]),
                    "final_distance_m": d["final_distance"],
                    "total_reward": d["total_reward"],
                    "episode_length": d["episode_length"],
                    "unsafe_termination": int(d["unsafe_termination"]),
                    "timeout_termination": int(d["timeout_termination"]),
                }
            )
    finally:
        env.close()
    return rows, details


def summarize(rows: list[dict]) -> dict:
    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "success_rate_all": float(np.mean([r["all_captured"] for r in rows])),
        "mean_final_distance": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_reward": float(np.mean([r["total_reward"] for r in rows])),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout_termination"] for r in rows])),
    }


def plot_summary(ppo: dict, rand: dict, teacher: dict, path: Path) -> None:
    labels = ["Captured", "Final Dist", "Reward"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, [ppo["mean_captured"], ppo["mean_final_distance"], ppo["mean_reward"]], w, label="PPO")
    ax.bar(x, [rand["mean_captured"], rand["mean_final_distance"], rand["mean_reward"]], w, label="Random")
    ax.bar(x + w, [teacher["mean_captured"], teacher["mean_final_distance"], teacher["mean_reward"]], w, label="Teacher")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("PPO vs Random Residual vs Teacher (3WP)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    if not PPO_MODEL.exists():
        print(f"[error] model missing: {PPO_MODEL}")
        return 1

    model = PPO.load(str(PPO_MODEL))
    ppo_rows, ppo_details = eval_policy("ppo", "residual", model, args.episodes, 42)
    rand_rows, _ = eval_policy("random", "residual", None, args.episodes, 142)
    teacher_rows, _ = eval_policy("teacher", "teacher", None, args.episodes, 242)

    for path, rows in [(PPO_CSV, ppo_rows), (RANDOM_CSV, rand_rows)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    ppo_s, rand_s, teacher_s = summarize(ppo_rows), summarize(rand_rows), summarize(teacher_rows)
    plot_summary(ppo_s, rand_s, teacher_s, SUMMARY_PLOT)

    best = max(ppo_details, key=lambda d: (d["captured_count"], -d["final_distance"]))
    _, cap_r = make_env("residual")
    if best["trajectory_x"]:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 9))
        ax.plot(best["trajectory_x"], best["trajectory_y"], "-b")
        ax.scatter([best["trajectory_x"][0]], [best["trajectory_y"][0]], c="green", s=100)
        ax.scatter([best["end_x"]], [best["end_y"]], c="red", s=100, marker="X")
        for i, wp in enumerate(best["waypoints"], 1):
            ax.scatter([wp[0]], [wp[1]], c="gold", s=120)
            ax.add_patch(plt.Circle(wp, cap_r, fill=False, linestyle="--", color="gray"))
        ax.set_title(f"PPO Residual Best — {best['captured_count']}/3")
        ax.set_aspect("equal")
        fig.savefig(TRAJ_PLOT, dpi=150)
        plt.close(fig)
        if best["distances"]:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(best["distances"])
            ax.axhline(cap_r, linestyle="--", color="gray")
            fig.savefig(DIST_PLOT, dpi=150)
            plt.close(fig)

    print("=== PPO vs Random vs Teacher ===")
    for name, s in [("PPO", ppo_s), ("Random", rand_s), ("Teacher", teacher_s)]:
        print(f"{name}: cap={s['mean_captured']:.2f} dist={s['mean_final_distance']:.0f}m crash={s['crash_rate']:.1%}")
    print(f"[output] {SUMMARY_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
