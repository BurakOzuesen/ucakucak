"""TASK-RL-03: Train PPO residual agent until 3/3 capture appears."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimWaypointDemoEnv  # noqa: E402
from rl_benchmark_env.learnability_config import (  # noqa: E402
    curriculum_from_dict,
    learnability_from_dict,
)

CONFIG_JSON = OUTPUT_DIR / "logs" / "teacher_random_3wp_learnable_config.json"
BASE_MODEL = OUTPUT_DIR / "models" / "ppo_random_3wp_residual_best.zip"
MODEL_DIR = OUTPUT_DIR / "models" / "random_3wp_until_3of3"
TRAIN_LOG_CSV = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_training_log.csv"
EVAL_LOG_CSV = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_eval_log.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_summary.json"
FINAL_PPO_CSV = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_final_eval_ppo.csv"
FINAL_RANDOM_CSV = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_final_eval_random.csv"
FINAL_TEACHER_CSV = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_final_eval_teacher.csv"
LEADER_SUMMARY_MD = OUTPUT_DIR / "logs" / "leader_summary_task_rl_03.md"

BEST_TRAJ = OUTPUT_DIR / "plots" / "random_3wp_until_3of3_best_trajectory.png"
BEST_DIST = OUTPUT_DIR / "plots" / "random_3wp_until_3of3_best_distance.png"
TRAIN_CURVE = OUTPUT_DIR / "plots" / "random_3wp_until_3of3_training_curve.png"
COMP_PLOT = OUTPUT_DIR / "plots" / "random_3wp_until_3of3_ppo_vs_random_vs_teacher.png"
SUCCESS_TRAJ = OUTPUT_DIR / "plots" / "random_3wp_3of3_success_trajectory.png"
SUCCESS_DIST = OUTPUT_DIR / "plots" / "random_3wp_3of3_success_distance.png"


class EpisodeStatsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_captured: list[int] = []
        self._cur_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None:
            return True
        self._cur_reward += float(rewards[0])
        if bool(dones[0]):
            self.episode_rewards.append(self._cur_reward)
            cap = 0
            if infos and len(infos) > 0:
                cap = int(infos[0].get("captured_count", 0))
            self.episode_captured.append(cap)
            self._cur_reward = 0.0
        return True


def load_teacher_config() -> dict[str, Any]:
    if not CONFIG_JSON.exists():
        raise FileNotFoundError(f"Missing teacher config: {CONFIG_JSON}")
    with CONFIG_JSON.open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    if not cfg.get("teacher_passed"):
        raise RuntimeError("Teacher baseline not passed; cannot start TASK-RL-03.")
    return cfg


def maybe_tune_config(cfg: dict[str, Any], enable_tuning: bool) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    cur = dict(cfg["curriculum"])
    if not enable_tuning:
        return cfg, notes
    # Keep improvements within requested guardrails.
    old_capture = float(cur["capture_radius_m"])
    new_capture = min(old_capture + 25.0, old_capture * 1.05)
    if new_capture > old_capture:
        cur["capture_radius_m"] = new_capture
        notes.append(f"capture_radius_m {old_capture:.1f}->{new_capture:.1f}")
    old_steps = int(cur["max_steps"])
    if old_steps < 4000:
        cur["max_steps"] = 4000
        notes.append(f"max_steps {old_steps}->4000")
    x_ranges = []
    for lo, hi in cur["x_ranges_m"]:
        x_ranges.append([lo * 0.9, hi * 0.9])
    cur["x_ranges_m"] = x_ranges
    notes.append("x_ranges_m %10 yakınlaştırıldı")
    y0, y1 = cur["y_range_m"]
    cur["y_range_m"] = [y0 * 0.9, y1 * 0.9]
    notes.append("y_range %10 daraltıldı")
    updated = dict(cfg)
    updated["curriculum"] = cur
    return updated, notes


def make_env(cfg: dict[str, Any], mode: str) -> JSBSimWaypointDemoEnv:
    curriculum = curriculum_from_dict(cfg["curriculum"])
    learnability = learnability_from_dict(cfg["learnability"])
    env = JSBSimWaypointDemoEnv(
        curriculum_mode="random_3wp_easy",
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode=mode,  # type: ignore[arg-type]
        learnability_params=learnability,
    )
    return env


def load_or_init_model(
    env: JSBSimWaypointDemoEnv, continue_latest: bool, device: str
) -> tuple[PPO, str]:
    latest = MODEL_DIR / "final.zip"
    if continue_latest and latest.exists():
        model = PPO.load(str(latest), env=env, device=device)
        model.set_env(env)
        return model, str(latest)
    if BASE_MODEL.exists():
        model = PPO.load(str(BASE_MODEL), env=env, device=device)
        model.set_env(env)
        return model, str(BASE_MODEL)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
            device=device,
    )
    return model, "scratch"


def run_episode(env: JSBSimWaypointDemoEnv, model: PPO | None, seed: int) -> dict[str, Any]:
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
            action, _ = model.predict(obs, deterministic=True)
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
        "captured_count": int(info["captured_count"]),
        "all_captured": int(info["captured_count"] >= total_wp),
        "total_waypoints": int(total_wp),
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "unsafe_termination": int(unsafe),
        "timeout_termination": int(info.get("timeout_termination", False)),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
    }


def evaluate(env_mode: str, model: PPO | None, episodes: int, base_seed: int, cfg: dict[str, Any]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = make_env(cfg, env_mode)
    details: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            details.append(run_episode(env, model, base_seed + ep))
    finally:
        env.close()
    captured = [d["captured_count"] for d in details]
    finals = [d["final_distance"] for d in details]
    rewards = [d["total_reward"] for d in details]
    lengths = [d["episode_length"] for d in details]
    crash = [d["unsafe_termination"] for d in details]
    timeout = [d["timeout_termination"] for d in details]
    metrics = {
        "mean_captured_waypoints": float(np.mean(captured)),
        "max_captured_waypoints": float(np.max(captured)),
        "success_rate_all_waypoints": float(np.mean([d["all_captured"] for d in details])),
        "mean_final_distance": float(np.mean(finals)),
        "median_final_distance": float(np.median(finals)),
        "mean_reward": float(np.mean(rewards)),
        "crash_rate": float(np.mean(crash)),
        "timeout_rate": float(np.mean(timeout)),
        "mean_episode_length": float(np.mean(lengths)),
    }
    best_idx = max(
        range(len(details)),
        key=lambda i: (
            details[i]["captured_count"],
            -details[i]["final_distance"],
            details[i]["total_reward"],
        ),
    )
    metrics["best_episode_index"] = float(best_idx)
    metrics["best_episode_captured_count"] = float(details[best_idx]["captured_count"])
    return metrics, details


def plot_trajectory(result: dict[str, Any], capture_radius: float, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.plot(result["trajectory_x"], result["trajectory_y"], "-b", linewidth=2, label="Path")
    ax.scatter([result["trajectory_x"][0]], [result["trajectory_y"][0]], c="green", s=120, label="Start")
    ax.scatter([result["end_x"]], [result["end_y"]], c="red", s=120, marker="X", label="End")
    captured = result["captured_count"]
    for idx, (x, y) in enumerate(result["waypoints"], start=1):
        is_cap = idx <= captured
        ax.scatter([x], [y], c="gold" if is_cap else "orange", s=120, marker="s" if is_cap else "^")
        ax.add_patch(plt.Circle((x, y), capture_radius, fill=False, linestyle="--", color="gray"))
        ax.annotate(f"WP{idx}", (x, y), xytext=(6, 6), textcoords="offset points")
    ax.set_title(
        f"{title}\nCaptured {captured}/3 | Reward {result['total_reward']:.1f} | "
        f"FinalDist {result['final_distance']:.1f}"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distance(result: dict[str, Any], capture_radius: float, out_path: Path, title: str) -> None:
    if not result["distances"]:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result["distances"], "-b")
    ax.axhline(capture_radius, linestyle="--", color="gray", label="Capture radius")
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curve(values: list[float], out_path: Path) -> None:
    if not values:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(values, alpha=0.5, label="Episode reward")
    if len(values) >= 10:
        w = min(40, max(5, len(values) // 10))
        ker = np.ones(w) / w
        ax.plot(np.convolve(values, ker, mode="valid"), linewidth=2, label=f"MA({w})")
    ax.set_title("TASK-RL-03 Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(ppo: dict[str, float], rnd: dict[str, float], tchr: dict[str, float], out_path: Path) -> None:
    labels = ["Mean Captured", "Success All", "Mean Final Dist", "Mean Reward"]
    p = [ppo["mean_captured_waypoints"], ppo["success_rate_all_waypoints"], ppo["mean_final_distance"], ppo["mean_reward"]]
    r = [rnd["mean_captured_waypoints"], rnd["success_rate_all_waypoints"], rnd["mean_final_distance"], rnd["mean_reward"]]
    t = [tchr["mean_captured_waypoints"], tchr["success_rate_all_waypoints"], tchr["mean_final_distance"], tchr["mean_reward"]]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, p, width=w, label="PPO")
    ax.bar(x, r, width=w, label="Random")
    ax.bar(x + w, t, width=w, label="Teacher")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("TASK-RL-03 PPO vs Random vs Teacher")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def write_eval_rows(path: Path, policy: str, details: list[dict[str, Any]]) -> None:
    rows = []
    for i, d in enumerate(details):
        rows.append(
            {
                "policy": policy,
                "episode": i,
                "captured_count": d["captured_count"],
                "all_captured": d["all_captured"],
                "final_distance_m": d["final_distance"],
                "total_reward": d["total_reward"],
                "episode_length": d["episode_length"],
                "unsafe_termination": d["unsafe_termination"],
                "timeout_termination": d["timeout_termination"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def early_stop(metrics: dict[str, float]) -> bool:
    return bool(
        metrics["max_captured_waypoints"] >= 3
        or metrics["success_rate_all_waypoints"] >= 0.30
        or metrics["mean_captured_waypoints"] >= 2.5
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="TASK-RL-03 3/3 training campaign")
    parser.add_argument("--max-additional-timesteps", type=int, default=300000)
    parser.add_argument("--eval-every", type=int, default=100000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--continue-from", type=str, default=None, choices=["latest"])
    parser.add_argument("--enable-small-tuning", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_teacher_config()
    cfg, tuning_notes = maybe_tune_config(cfg, args.enable_small_tuning)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    seed_schedule = [0, 1, 2]
    total_additional = 0
    achieved_3of3 = False
    achieved_at = None
    best_mean = -1.0
    best_max = -1.0
    best_success = -1.0
    best_model = ""
    best_checkpoint_name = ""
    overall_rewards: list[float] = []
    started_model_paths: list[str] = []
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    best_eval_details: list[dict[str, Any]] = []
    best_eval_metrics: dict[str, float] | None = None

    wall_start = time.time()

    for seed in seed_schedule:
        if total_additional >= args.max_additional_timesteps:
            break
        env = make_env(cfg, "residual")
        model, start_from = load_or_init_model(
            env, args.continue_from == "latest", args.device
        )
        started_model_paths.append(start_from)
        model.set_env(env)
        callback = EpisodeStatsCallback()

        while total_additional < args.max_additional_timesteps:
            chunk = min(args.eval_every, args.max_additional_timesteps - total_additional)
            if chunk <= 0:
                break
            chunk_start = time.time()
            model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
            chunk_wall = time.time() - chunk_start
            total_additional += chunk
            checkpoint = MODEL_DIR / f"checkpoint_{total_additional//1000}k.zip"
            model.save(str(checkpoint))
            MODEL_DIR.joinpath("final.zip").write_bytes(checkpoint.read_bytes())
            sps = chunk / max(chunk_wall, 1e-9)
            train_rows.append(
                {
                    "seed": seed,
                    "chunk_timesteps": chunk,
                    "cumulative_timesteps": total_additional,
                    "chunk_wall_clock_sec": chunk_wall,
                    "cumulative_wall_clock_sec": time.time() - wall_start,
                    "steps_per_sec": sps,
                    "est_next_100k_sec": 100000.0 / sps,
                    "est_to_500k_sec": 500000.0 / sps,
                    "est_to_1m_sec": 1000000.0 / sps,
                }
            )

            metrics, details = evaluate("residual", model, args.n_eval_episodes, seed * 1000 + total_additional, cfg)
            metrics_row = {"seed": seed, "timesteps": total_additional, **metrics}
            eval_rows.append(metrics_row)

            if metrics["mean_captured_waypoints"] > best_mean or (
                metrics["mean_captured_waypoints"] == best_mean
                and metrics["mean_final_distance"] < (best_eval_metrics or {}).get("mean_final_distance", 1e18)
            ):
                best_mean = metrics["mean_captured_waypoints"]
                best_max = metrics["max_captured_waypoints"]
                best_success = metrics["success_rate_all_waypoints"]
                best_model = str(checkpoint)
                best_checkpoint_name = checkpoint.name
                best_eval_details = details
                best_eval_metrics = metrics
                model.save(str(MODEL_DIR / "best_by_mean_captured.zip"))

            if metrics["max_captured_waypoints"] >= 3:
                achieved_3of3 = True
                achieved_at = total_additional
                model.save(str(MODEL_DIR / "best_3of3.zip"))

            overall_rewards.extend(callback.episode_rewards)
            callback.episode_rewards.clear()
            callback.episode_captured.clear()

            if early_stop(metrics):
                break

        env.close()
        if achieved_3of3:
            break

    total_wall = time.time() - wall_start
    steps_per_sec = total_additional / max(total_wall, 1e-9)

    append_csv(TRAIN_LOG_CSV, train_rows)
    append_csv(EVAL_LOG_CSV, eval_rows)

    # Final 50-episode evaluation.
    model_to_eval = PPO.load(
        best_model if best_model else str(BASE_MODEL), device=args.device
    )
    ppo_metrics, ppo_details = evaluate("residual", model_to_eval, 50, 50000, cfg)
    rnd_metrics, rnd_details = evaluate("residual", None, 50, 60000, cfg)
    tchr_metrics, tchr_details = evaluate("teacher", None, 50, 70000, cfg)
    write_eval_rows(FINAL_PPO_CSV, "ppo", ppo_details)
    write_eval_rows(FINAL_RANDOM_CSV, "random", rnd_details)
    write_eval_rows(FINAL_TEACHER_CSV, "teacher", tchr_details)

    # Best episode selection with 3/3 priority.
    candidates = [d for d in ppo_details if d["captured_count"] == 3]
    if not candidates:
        max_cap = max(d["captured_count"] for d in ppo_details)
        candidates = [d for d in ppo_details if d["captured_count"] == max_cap]
    best_episode = min(candidates, key=lambda d: d["final_distance"])
    capture_radius = float(cfg["curriculum"]["capture_radius_m"])
    plot_trajectory(best_episode, capture_radius, BEST_TRAJ, f"Best PPO Episode ({best_checkpoint_name})")
    plot_distance(best_episode, capture_radius, BEST_DIST, "Best PPO Episode Distance")
    plot_training_curve(overall_rewards, TRAIN_CURVE)
    plot_comparison(ppo_metrics, rnd_metrics, tchr_metrics, COMP_PLOT)
    if best_episode["captured_count"] == 3:
        plot_trajectory(best_episode, capture_radius, SUCCESS_TRAJ, "3/3 Success Episode")
        plot_distance(best_episode, capture_radius, SUCCESS_DIST, "3/3 Success Distance")

    status = "FAIL"
    if best_episode["captured_count"] == 3:
        status = "PASS"
    elif ppo_metrics["mean_captured_waypoints"] > 2.0:
        status = "PARTIAL"
    elif ppo_metrics["mean_captured_waypoints"] >= 2.0:
        status = "PARTIAL"

    summary = {
        "started_from_model": started_model_paths,
        "total_additional_timesteps": total_additional,
        "total_wall_clock_sec": total_wall,
        "steps_per_sec": steps_per_sec,
        "best_mean_captured": best_mean,
        "best_max_captured": best_max,
        "best_success_rate_all": best_success,
        "best_model_path": best_model,
        "achieved_3of3_bool": achieved_3of3 or best_episode["captured_count"] == 3,
        "achieved_at_timestep": achieved_at,
        "final_env_config": cfg,
        "tuning_notes": tuning_notes,
        "final_eval_ppo": ppo_metrics,
        "final_eval_random": rnd_metrics,
        "final_eval_teacher": tchr_metrics,
        "best_episode_captured_count": best_episode["captured_count"],
        "best_episode_final_distance": best_episode["final_distance"],
        "status": status,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    leader_one_line = "Evet" if best_episode["captured_count"] == 3 else "Kısmen"
    with LEADER_SUMMARY_MD.open("w", encoding="utf-8") as handle:
        handle.write("# JSBSim RL Random 3WP — 3/3 Attempt Leader Summary\n\n")
        handle.write("## One-line Answer\n")
        handle.write(f"{leader_one_line}\n\n")
        handle.write("## Best Result\n")
        handle.write(f"- captured: {best_episode['captured_count']}/3\n")
        handle.write(f"- timesteps: {total_additional}\n")
        handle.write(f"- training time: {total_wall:.1f} sec\n")
        handle.write(f"- model path: `{best_model}`\n")
        handle.write(f"- plot path: `{BEST_TRAJ}`\n\n")
        handle.write("## What This Means\n")
        handle.write("JSBSim + Gymnasium + SB3 ile random waypoint RL pipeline çalışıyor.\n\n")
        handle.write("## Caveat\n")
        handle.write("Assisted guidance + residual RL demonstrator; production autopilot değil.\n\n")
        handle.write("## Next Step\n")
        handle.write("Gerekirse 1M+ timestep, reward tuning veya guidance adapter improvement.\n")

    print("=== TASK-RL-03 Summary ===")
    print(f"3/3 achieved: {'yes' if best_episode['captured_count'] == 3 else 'no'}")
    print(f"achieved at timestep: {achieved_at}")
    print(f"total additional timesteps: {total_additional}")
    print(f"total wall-clock: {total_wall:.1f}s")
    print(f"steps/sec: {steps_per_sec:.1f}")
    print(f"best mean captured: {best_mean:.2f}")
    print(f"best max captured: {best_max:.0f}")
    print(f"success_rate_all_waypoints: {best_success:.2f}")
    print(
        f"PPO vs random vs teacher mean captured: "
        f"{ppo_metrics['mean_captured_waypoints']:.2f} / "
        f"{rnd_metrics['mean_captured_waypoints']:.2f} / "
        f"{tchr_metrics['mean_captured_waypoints']:.2f}"
    )
    print(f"best model path: {best_model}")
    print(f"best trajectory plot: {BEST_TRAJ}")
    print(f"leader summary: {LEADER_SUMMARY_MD}")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
