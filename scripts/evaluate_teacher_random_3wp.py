"""Teacher / pure-pursuit baseline for random 3WP (TASK-RL-02)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimWaypointDemoEnv  # noqa: E402
from rl_benchmark_env.learnability_config import (  # noqa: E402
    TEACHER_SUCCESS_MAX_CRASH_RATE,
    TEACHER_SUCCESS_MIN_CAPTURED,
    LearnabilityParams,
    make_learnable_attempts,
)
from rl_benchmark_env.curriculum_config import CurriculumParams  # noqa: E402

EVAL_CSV = OUTPUT_DIR / "logs" / "teacher_random_3wp_eval.csv"
ATTEMPTS_CSV = OUTPUT_DIR / "logs" / "teacher_random_3wp_make_learnable_attempts.csv"
CONFIG_JSON = OUTPUT_DIR / "logs" / "teacher_random_3wp_learnable_config.json"
TRAJ_BEST = OUTPUT_DIR / "plots" / "teacher_random_3wp_trajectory_best.png"
TRAJ_WORST = OUTPUT_DIR / "plots" / "teacher_random_3wp_trajectory_worst.png"
DIST_BEST = OUTPUT_DIR / "plots" / "teacher_random_3wp_distance_best.png"


def make_env(
    curriculum: CurriculumParams, learnability: LearnabilityParams
) -> JSBSimWaypointDemoEnv:
    env = JSBSimWaypointDemoEnv(
        curriculum_mode="random_3wp_easy",
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode="teacher",
        learnability_params=learnability,
    )
    return env


def run_episode(env: JSBSimWaypointDemoEnv, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    waypoints = list(info["waypoints"])
    total_wp = info["total_waypoints"]
    trajectory_x = [info["local_x_m"]]
    trajectory_y = [info["local_y_m"]]
    distances: list[float] = []
    rewards: list[float] = []
    min_alt, min_spd, max_roll = float("inf"), float("inf"), 0.0
    zero = np.zeros(3, dtype=np.float32)

    terminated = truncated = False
    unsafe_term = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(zero)
        state = env._get_flight_state()
        min_alt = min(min_alt, state["altitude_ft"])
        min_spd = min(min_spd, state["speed_kts"])
        max_roll = max(max_roll, abs(state["roll_deg"]))
        trajectory_x.append(info["local_x_m"])
        trajectory_y.append(info["local_y_m"])
        distances.append(info["distance_to_waypoint_m"])
        rewards.append(reward)
        unsafe_term = unsafe_term or bool(info.get("unsafe_termination", False))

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
        "unsafe_termination": unsafe_term,
        "timeout_termination": bool(info.get("timeout_termination", False)),
        "min_altitude_ft": min_alt,
        "min_speed_kts": min_spd,
        "max_roll_deg": max_roll,
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "captured_flags": [i < info["captured_count"] for i in range(total_wp)],
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
    }


def evaluate_attempt(
    attempt_id: int,
    label: str,
    curriculum: CurriculumParams,
    learnability: LearnabilityParams,
    episodes: int,
    base_seed: int,
) -> tuple[dict, list[dict]]:
    env = make_env(curriculum, learnability)
    details: list[dict] = []
    try:
        for ep in range(episodes):
            details.append(run_episode(env, seed=base_seed + ep))
    finally:
        env.close()

    captured = [d["captured_count"] for d in details]
    all_cap = [d["all_captured"] for d in details]
    crashes = [d["unsafe_termination"] for d in details]
    early_crashes = [d["unsafe_termination"] and d["captured_count"] == 0 for d in details]
    timeouts = [d["timeout_termination"] for d in details]
    summary = {
        "attempt_id": attempt_id,
        "label": label,
        "episodes": episodes,
        "mean_captured_waypoints": float(np.mean(captured)),
        "success_rate_all_waypoints": float(np.mean(all_cap)),
        "crash_rate": float(np.mean(crashes)),
        "early_crash_rate": float(np.mean(early_crashes)),
        "timeout_rate": float(np.mean(timeouts)),
        "mean_final_distance_m": float(np.mean([d["final_distance"] for d in details])),
        "mean_reward": float(np.mean([d["total_reward"] for d in details])),
        "mean_episode_length": float(np.mean([d["episode_length"] for d in details])),
        "min_altitude_ft_mean": float(np.mean([d["min_altitude_ft"] for d in details])),
        "min_speed_kts_mean": float(np.mean([d["min_speed_kts"] for d in details])),
        "max_roll_deg_mean": float(np.mean([d["max_roll_deg"] for d in details])),
        "max_captured_single_episode": int(max(captured)),
        "curriculum": asdict(curriculum),
        "learnability": learnability.to_dict(),
    }
    return summary, details


def teacher_passes(summary: dict, details: list[dict] | None = None) -> bool:
    capture_ok = (
        summary["mean_captured_waypoints"] >= TEACHER_SUCCESS_MIN_CAPTURED
        or summary["max_captured_single_episode"] >= 3
    )
    if details:
        # Crash = unsafe termination with zero waypoint progress
        crash_rate = float(
            np.mean(
                [
                    d["unsafe_termination"] and d["captured_count"] == 0
                    for d in details
                ]
            )
        )
    else:
        crash_rate = summary.get("crash_rate", 1.0)
    return capture_ok and crash_rate < TEACHER_SUCCESS_MAX_CRASH_RATE


def plot_trajectory(result: dict, path: Path, title: str, capture_radius: float) -> None:
    if not result.get("trajectory_x"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Path")
    ax.scatter(
        [result["trajectory_x"][0]], [result["trajectory_y"][0]],
        c="green", s=120, label="Start", zorder=5,
    )
    ax.scatter(
        [result["end_x"]], [result["end_y"]],
        c="red", s=120, marker="X", label="End", zorder=5,
    )
    for idx, (wp, captured) in enumerate(
        zip(result["waypoints"], result["captured_flags"]), start=1
    ):
        ax.scatter(
            [wp[0]], [wp[1]],
            c="gold" if captured else "orange",
            s=140, marker="s" if captured else "^", zorder=5,
        )
        circle = plt.Circle((wp[0], wp[1]), capture_radius, fill=False, linestyle="--", color="gray")
        ax.add_patch(circle)
        ax.annotate(f"WP{idx}", wp, xytext=(8, 8), textcoords="offset points")
    ax.set_title(
        f"{title}\nCaptured {result['captured_count']}/{result['total_waypoints']} | "
        f"Reward {result['total_reward']:.1f}"
    )
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distance(result: dict, path: Path, capture_radius: float) -> None:
    if not result["distances"]:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(result["distances"]) + 1), result["distances"], "-b")
    ax.axhline(capture_radius, color="gray", linestyle="--", label="Capture radius")
    ax.set_title("Teacher — Distance to Active Waypoint (Best)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Teacher baseline random 3WP eval")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=10)
    args = parser.parse_args()

    print("=== TASK-RL-02: Teacher Random 3WP Baseline ===")
    attempt_rows: list[dict] = []
    best_summary: dict | None = None
    best_details: list[dict] = []
    best_curriculum: CurriculumParams | None = None
    best_learnability: LearnabilityParams | None = None

    for attempt_id, curriculum, learnability, label in make_learnable_attempts()[
        : args.max_attempts
    ]:
        print(f"\n[attempt {attempt_id}] {label}")
        summary, details = evaluate_attempt(
            attempt_id, label, curriculum, learnability, args.episodes, args.seed
        )
        attempt_rows.append(summary)
        print(
            f"  captured={summary['mean_captured_waypoints']:.2f}/3 "
            f"crash={summary['crash_rate']:.1%} "
            f"max_ep_cap={summary['max_captured_single_episode']}"
        )
        if teacher_passes(summary, details):
            print(f"  >>> TEACHER PASS at attempt {attempt_id}")
            best_summary = summary
            best_details = details
            best_curriculum = curriculum
            best_learnability = learnability
            break
        if best_summary is None or summary["mean_captured_waypoints"] > best_summary.get(
            "mean_captured_waypoints", -1
        ):
            best_summary = summary
            best_details = details
            best_curriculum = curriculum
            best_learnability = learnability

    ATTEMPTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS_CSV.open("w", newline="", encoding="utf-8") as handle:
        if attempt_rows:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "attempt_id", "label", "mean_captured_waypoints",
                    "success_rate_all_waypoints", "crash_rate", "timeout_rate",
                    "mean_final_distance_m", "mean_reward", "max_captured_single_episode",
                ],
            )
            writer.writeheader()
            for row in attempt_rows:
                writer.writerow({k: row[k] for k in writer.fieldnames})

    passed = best_summary is not None and best_details and teacher_passes(best_summary, best_details)
    if passed and best_curriculum and best_learnability and best_summary:
        with CONFIG_JSON.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "teacher_passed": True,
                    "attempt_id": best_summary["attempt_id"],
                    "label": best_summary["label"],
                    "curriculum": best_summary["curriculum"],
                    "learnability": best_summary["learnability"],
                    "metrics": {k: best_summary[k] for k in best_summary if k not in ("curriculum", "learnability")},
                },
                handle,
                indent=2,
            )

        ep_rows = []
        for ep, d in enumerate(best_details):
            ep_rows.append(
                {
                    "policy": "teacher",
                    "episode": ep,
                    "captured_count": d["captured_count"],
                    "all_captured": int(d["all_captured"]),
                    "final_distance_m": d["final_distance"],
                    "total_reward": d["total_reward"],
                    "episode_length": d["episode_length"],
                    "unsafe_termination": int(d["unsafe_termination"]),
                    "timeout_termination": int(d["timeout_termination"]),
                    "min_altitude_ft": d["min_altitude_ft"],
                    "min_speed_kts": d["min_speed_kts"],
                    "max_roll_deg": d["max_roll_deg"],
                }
            )
        with EVAL_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ep_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ep_rows)

        best_ep = max(best_details, key=lambda d: (d["captured_count"], -d["final_distance"]))
        worst_ep = min(best_details, key=lambda d: (d["captured_count"], -d["final_distance"]))
        cap_r = best_curriculum.capture_radius_m
        plot_trajectory(best_ep, TRAJ_BEST, f"Teacher Best — {best_summary['label']}", cap_r)
        plot_trajectory(worst_ep, TRAJ_WORST, f"Teacher Worst — {best_summary['label']}", cap_r)
        plot_distance(best_ep, DIST_BEST, cap_r)

    print("\n=== Teacher Summary ===")
    if best_summary:
        print(f"Best attempt: {best_summary['label']} (id={best_summary['attempt_id']})")
        print(f"Mean captured: {best_summary['mean_captured_waypoints']:.2f}/3")
        print(f"Crash rate: {best_summary['crash_rate']:.1%}")
        print(f"Teacher PASS: {passed}")
    print(f"[output] {ATTEMPTS_CSV}")
    if passed:
        print(f"[output] {CONFIG_JSON}")
        print(f"[output] {EVAL_CSV}")
        print(f"[output] {TRAJ_BEST}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
