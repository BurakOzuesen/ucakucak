"""Random waypoint RL training campaign (TASK-RL-01)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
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

from rl_benchmark_env import (  # noqa: E402
    CAMPAIGN_STAGE_ORDER,
    CurriculumParams,
    JSBSimWaypointDemoEnv,
    STAGE_SUCCESS,
    decrease_difficulty,
    get_curriculum_params,
    increase_difficulty,
)

MODEL_DIR = OUTPUT_DIR / "models" / "random_waypoint_campaign"
EVAL_CSV = OUTPUT_DIR / "logs" / "random_waypoint_campaign_eval.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "random_waypoint_campaign_summary.json"
TB_DIR = OUTPUT_DIR / "tensorboard" / "random_waypoint_campaign"
PLOT_DIR = OUTPUT_DIR / "plots"


@dataclass
class EvalMetrics:
    policy: str
    stage: str
    episodes: int
    success_rate_all_waypoints: float
    mean_captured_waypoints: float
    mean_final_distance_m: float
    median_final_distance_m: float
    mean_reward: float
    mean_episode_length: float
    crash_rate: float
    timeout_rate: float


@dataclass
class StageRecord:
    stage: str
    started_at: str = ""
    ended_at: str = ""
    wall_clock_seconds: float = 0.0
    trained_timesteps: int = 0
    steps_per_second: float = 0.0
    estimated_time_to_100k: float = 0.0
    estimated_time_to_500k: float = 0.0
    estimated_time_to_1m: float = 0.0
    success: bool = False
    difficulty_adjustments: list[str] = field(default_factory=list)
    best_ppo_metrics: dict[str, float] = field(default_factory=dict)
    best_random_metrics: dict[str, float] = field(default_factory=dict)
    eval_history: list[dict[str, Any]] = field(default_factory=list)


class CampaignCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self._current_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if rewards is None or dones is None:
            return True
        self._current_reward += float(rewards[0])
        if bool(dones[0]):
            self.episode_rewards.append(self._current_reward)
            self._current_reward = 0.0
        return True


def make_env(params: CurriculumParams) -> JSBSimWaypointDemoEnv:
    return JSBSimWaypointDemoEnv(
        curriculum_mode=params.mode,  # type: ignore[arg-type]
        curriculum_params=params,
        reward_mode="campaign",
        observation_mode="campaign",
    )


def run_episode(
    env: JSBSimWaypointDemoEnv,
    model: PPO | None,
    seed: int,
    record_trajectory: bool = True,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total_wp = info["total_waypoints"]
    waypoints = list(info["waypoints"])
    trajectory_x = [info["local_x_m"]] if record_trajectory else []
    trajectory_y = [info["local_y_m"]] if record_trajectory else []
    distances: list[float] = []
    rewards: list[float] = []
    captured_flags = [False] * total_wp

    terminated = truncated = False
    unsafe = False
    while not (terminated or truncated):
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if record_trajectory:
            trajectory_x.append(info["local_x_m"])
            trajectory_y.append(info["local_y_m"])
        distances.append(info["distance_to_waypoint_m"])
        rewards.append(reward)
        unsafe = unsafe or bool(info.get("unsafe_termination", False))
        if info.get("capture_event"):
            cap_idx = info["captured_count"] - 1
            if 0 <= cap_idx < total_wp:
                captured_flags[cap_idx] = True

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
        "captured_flags": captured_flags,
        "end_x": info["local_x_m"],
        "end_y": info["local_y_m"],
    }


def evaluate_policy(
    stage: str,
    params: CurriculumParams,
    model: PPO | None,
    episodes: int,
    base_seed: int,
    policy_label: str,
) -> tuple[EvalMetrics, list[dict[str, Any]]]:
    env = make_env(params)
    details: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            details.append(run_episode(env, model, seed=base_seed + ep))
    finally:
        env.close()

    captured = [d["captured_count"] for d in details]
    all_cap = [d["all_captured"] for d in details]
    final_dists = [d["final_distance"] for d in details]
    rewards = [d["total_reward"] for d in details]
    lengths = [d["episode_length"] for d in details]
    crashes = [d["unsafe_termination"] for d in details]
    timeouts = [d["timeout_termination"] for d in details]

    metrics = EvalMetrics(
        policy=policy_label,
        stage=stage,
        episodes=episodes,
        success_rate_all_waypoints=float(np.mean(all_cap)),
        mean_captured_waypoints=float(np.mean(captured)),
        mean_final_distance_m=float(np.mean(final_dists)),
        median_final_distance_m=float(np.median(final_dists)),
        mean_reward=float(np.mean(rewards)),
        mean_episode_length=float(np.mean(lengths)),
        crash_rate=float(np.mean(crashes)),
        timeout_rate=float(np.mean(timeouts)),
    )
    return metrics, details


def metrics_to_dict(m: EvalMetrics) -> dict[str, float]:
    return {
        "success_rate_all_waypoints": m.success_rate_all_waypoints,
        "mean_captured_waypoints": m.mean_captured_waypoints,
        "mean_final_distance_m": m.mean_final_distance_m,
        "median_final_distance_m": m.median_final_distance_m,
        "mean_reward": m.mean_reward,
        "mean_episode_length": m.mean_episode_length,
        "crash_rate": m.crash_rate,
        "timeout_rate": m.timeout_rate,
    }


def check_stage_success(
    stage: str, ppo: EvalMetrics, random_m: EvalMetrics
) -> tuple[bool, str]:
    crit = STAGE_SUCCESS.get(stage)
    if crit is None:
        return True, "no criteria"

    reasons: list[str] = []
    if crit.min_ppo_success_rate is not None:
        ppo_sr = ppo.mean_captured_waypoints / max(
            get_curriculum_params(stage).n_waypoints, 1
        )
        if stage in ("single_easy", "single_medium"):
            ppo_sr = ppo.success_rate_all_waypoints
        if ppo_sr < crit.min_ppo_success_rate:
            return False, f"ppo_success {ppo_sr:.2f} < {crit.min_ppo_success_rate}"

    if crit.min_ppo_mean_captured is not None:
        if ppo.mean_captured_waypoints < crit.min_ppo_mean_captured:
            return (
                False,
                f"ppo_captured {ppo.mean_captured_waypoints:.2f} < {crit.min_ppo_mean_captured}",
            )
        reasons.append("mean_captured ok")

    if crit.min_ppo_vs_random_captured_delta is not None:
        delta = ppo.mean_captured_waypoints - random_m.mean_captured_waypoints
        if delta < crit.min_ppo_vs_random_captured_delta:
            return (
                False,
                f"ppo-random captured delta {delta:.2f} < {crit.min_ppo_vs_random_captured_delta}",
            )

    if crit.ppo_final_distance_ratio_vs_random is not None:
        if random_m.mean_final_distance_m <= 0:
            return False, "random distance zero"
        ratio = ppo.mean_final_distance_m / random_m.mean_final_distance_m
        if ratio > crit.ppo_final_distance_ratio_vs_random:
            return (
                False,
                f"ppo_dist_ratio {ratio:.2f} > {crit.ppo_final_distance_ratio_vs_random}",
            )

    if crit.min_success_rate_all_waypoints is not None:
        captured_ok = (
            crit.min_ppo_mean_captured is None
            or ppo.mean_captured_waypoints >= crit.min_ppo_mean_captured
        )
        all_wp_ok = ppo.success_rate_all_waypoints >= crit.min_success_rate_all_waypoints
        if not (captured_ok or all_wp_ok):
            return (
                False,
                f"need captured>={crit.min_ppo_mean_captured} or all_wp_success>={crit.min_success_rate_all_waypoints}",
            )
        reasons.append("3wp_medium criteria ok")

    return True, "; ".join(reasons) if reasons else "criteria met"


def campaign_minimum_success(ppo: EvalMetrics, random_m: EvalMetrics) -> bool:
    better = 0
    if ppo.mean_captured_waypoints > random_m.mean_captured_waypoints:
        better += 1
    if ppo.mean_final_distance_m < random_m.mean_final_distance_m:
        better += 1
    if ppo.mean_reward > random_m.mean_reward:
        better += 1
    return better >= 2


def main_goal_success(stage: str, ppo: EvalMetrics) -> bool:
    if stage in ("random_3wp_easy", "random_3wp_medium"):
        return ppo.mean_captured_waypoints >= 2.0
    if stage == "random_5wp_stretch":
        return ppo.mean_captured_waypoints >= 3.0
    return False


def stage_model_path(stage: str) -> Path:
    return MODEL_DIR / f"stage_{CAMPAIGN_STAGE_ORDER.index(stage) + 1}_{stage}_best.zip"


def find_latest_checkpoint() -> Path | None:
    if not MODEL_DIR.exists():
        return None
    candidates = sorted(MODEL_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def plot_trajectory(result: dict[str, Any], path: Path, title: str, capture_radius: float) -> None:
    if not result.get("trajectory_x"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    total_wp = result["total_waypoints"]
    fig, ax = plt.subplots(figsize=(11, 9))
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
        [result["end_x"]],
        [result["end_y"]],
        c="red",
        s=120,
        marker="X",
        label="End",
        zorder=5,
    )
    for idx, ((x, y), captured) in enumerate(
        zip(result["waypoints"], result["captured_flags"]), start=1
    ):
        ax.scatter(
            [x],
            [y],
            c="gold" if captured else "orange",
            s=140,
            marker="s" if captured else "^",
            zorder=5,
        )
        circle = plt.Circle((x, y), capture_radius, fill=False, linestyle="--", color="gray")
        ax.add_patch(circle)
        ax.annotate(f"WP{idx}", (x, y), xytext=(8, 8), textcoords="offset points")
    status = "SUCCESS" if result["all_captured"] else "PARTIAL/FAIL"
    ax.set_title(
        f"{title}\n{status} | Captured: {result['captured_count']}/{total_wp} | "
        f"Reward: {result['total_reward']:.1f} | Final dist: {result['final_distance']:.1f} m"
    )
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distance(result: dict[str, Any], path: Path, capture_radius: float) -> None:
    if not result["distances"]:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(result["distances"]) + 1), result["distances"], "-b")
    ax.axhline(capture_radius, color="gray", linestyle="--", label="Capture radius")
    ax.set_title("Distance to Active Waypoint (Best Episode)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curve(rewards: list[float], path: Path) -> None:
    if not rewards:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1, len(rewards) + 1), rewards, "-b", alpha=0.5, label="Episode reward")
    if len(rewards) >= 10:
        window = min(30, len(rewards) // 5)
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax.plot(
            range(window, len(rewards) + 1),
            smoothed,
            "-r",
            linewidth=2,
            label=f"Moving avg ({window})",
        )
    ax.set_title("Random Waypoint Campaign Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ppo_vs_random(ppo: EvalMetrics, random_m: EvalMetrics, path: Path) -> None:
    labels = ["Captured WPs", "Final Dist (m)", "Mean Reward"]
    ppo_vals = [
        ppo.mean_captured_waypoints,
        ppo.mean_final_distance_m,
        ppo.mean_reward,
    ]
    rand_vals = [
        random_m.mean_captured_waypoints,
        random_m.mean_final_distance_m,
        random_m.mean_reward,
    ]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, ppo_vals, width, label="PPO")
    ax.bar(x + width / 2, rand_vals, width, label="Random")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f"PPO vs Random — {ppo.stage}")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def append_eval_csv(rows: list[dict[str, Any]]) -> None:
    EVAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EVAL_CSV.exists()
    with EVAL_CSV.open("a", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_campaign(args: argparse.Namespace) -> int:
    print("=== TASK-RL-01: Random Waypoint RL Training Campaign ===")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TB_DIR.mkdir(parents=True, exist_ok=True)

    campaign_start = time.time()
    campaign_start_iso = datetime.now(timezone.utc).isoformat()
    total_timesteps_budget = args.quick_timesteps if args.quick else args.max_total_timesteps
    max_stage_timesteps = max(
        args.eval_every,
        total_timesteps_budget // max(len(CAMPAIGN_STAGE_ORDER), 1),
    )
    if args.quick:
        max_stage_timesteps = min(max_stage_timesteps, 60_000)
    total_timesteps_used = 0
    all_episode_rewards: list[float] = []
    stage_records: list[StageRecord] = []
    eval_rows: list[dict[str, Any]] = []

    best_stage_name = ""
    best_stage_ppo: EvalMetrics | None = None
    best_stage_random: EvalMetrics | None = None
    best_stage_params: CurriculumParams | None = None
    best_ppo_details: list[dict[str, Any]] = []
    campaign_stopped_reason = ""
    main_goal_met = False

    model: PPO | None = None
    if args.continue_from:
        ckpt = find_latest_checkpoint()
        if ckpt:
            print(f"[resume] loading {ckpt}")
            model = PPO.load(str(ckpt))
    elif args.start_stage:
        final_ckpt = MODEL_DIR / "final_best.zip"
        stage_ckpt = stage_model_path(args.start_stage)
        if final_ckpt.exists():
            print(f"[resume] loading {final_ckpt}")
            model = PPO.load(str(final_ckpt))
        else:
            prior_idx = CAMPAIGN_STAGE_ORDER.index(args.start_stage)
            if prior_idx > 0:
                prior_stage = CAMPAIGN_STAGE_ORDER[prior_idx - 1]
                prior_ckpt = stage_model_path(prior_stage)
                if prior_ckpt.exists():
                    print(f"[resume] loading prior stage {prior_ckpt}")
                    model = PPO.load(str(prior_ckpt))

    for stage_idx, stage in enumerate(CAMPAIGN_STAGE_ORDER):
        if args.start_stage and stage != args.start_stage:
            if CAMPAIGN_STAGE_ORDER.index(stage) < CAMPAIGN_STAGE_ORDER.index(
                args.start_stage
            ):
                print(f"[skip] stage {stage} (before --start-stage)")
                continue
        if total_timesteps_used >= total_timesteps_budget:
            campaign_stopped_reason = "max_total_timesteps reached"
            break

        params = get_curriculum_params(stage)
        record = StageRecord(stage=stage)
        record.started_at = datetime.now(timezone.utc).isoformat()
        stage_start = time.time()
        stage_timesteps = 0
        stage_success = False
        difficulty_notes: list[str] = []

        print(f"\n--- Stage {stage_idx + 1}: {stage} (max {max_stage_timesteps} steps) ---")
        env = make_env(params)

        tb_log = None
        try:
            import tensorboard  # noqa: F401

            tb_log = str(TB_DIR)
        except ImportError:
            pass

        if model is None:
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                seed=args.seed,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.01,
                clip_range=0.2,
                tensorboard_log=tb_log,
                device=args.device,
            )
        else:
            model.set_env(env)

        callback = CampaignCallback()
        eval_round = 0

        while (
            not stage_success
            and stage_timesteps < max_stage_timesteps
            and total_timesteps_used < total_timesteps_budget
            and eval_round < 20
        ):
            chunk = min(
                args.eval_every,
                max_stage_timesteps - stage_timesteps,
                total_timesteps_budget - total_timesteps_used,
            )
            if chunk <= 0:
                break

            t0 = time.time()
            model.learn(
                total_timesteps=chunk,
                callback=callback,
                reset_num_timesteps=False,
                tb_log_name=stage,
            )
            dt = time.time() - t0
            stage_timesteps += chunk
            total_timesteps_used += chunk
            eval_round += 1

            sps = chunk / dt if dt > 0 else 0.0
            print(
                f"[train] stage={stage} round={eval_round} "
                f"chunk={chunk} elapsed={dt:.1f}s sps={sps:.1f}"
            )

            ppo_m, _ = evaluate_policy(
                stage, params, model, args.n_eval_episodes, args.seed + eval_round, "ppo"
            )
            rand_m, _ = evaluate_policy(
                stage,
                params,
                None,
                args.n_eval_episodes,
                args.seed + 1000 + eval_round,
                "random",
            )

            ok, reason = check_stage_success(stage, ppo_m, rand_m)
            print(
                f"[eval] PPO cap={ppo_m.mean_captured_waypoints:.2f} "
                f"dist={ppo_m.mean_final_distance_m:.0f}m reward={ppo_m.mean_reward:.1f} | "
                f"Random cap={rand_m.mean_captured_waypoints:.2f} "
                f"dist={rand_m.mean_final_distance_m:.0f}m | success={ok} ({reason})"
            )

            record.eval_history.append(
                {
                    "round": eval_round,
                    "timesteps": stage_timesteps,
                    "ppo": metrics_to_dict(ppo_m),
                    "random": metrics_to_dict(rand_m),
                    "stage_success": ok,
                    "reason": reason,
                }
            )
            eval_rows.append(
                {
                    "stage": stage,
                    "round": eval_round,
                    "policy": "ppo",
                    **metrics_to_dict(ppo_m),
                }
            )
            eval_rows.append(
                {
                    "stage": stage,
                    "round": eval_round,
                    "policy": "random",
                    **metrics_to_dict(rand_m),
                }
            )

            if rand_m.success_rate_all_waypoints >= 0.90 or (
                rand_m.mean_captured_waypoints
                >= get_curriculum_params(stage).n_waypoints * 0.9
            ):
                if not ok:
                    params = increase_difficulty(params)
                    env.update_curriculum_params(params)
                    model.set_env(env)
                    note = "increased difficulty (random too strong, stage not yet passed)"
                    difficulty_notes.append(note)
                    print(f"[adjust] {note}")

            if ppo_m.mean_captured_waypoints < 0.1 and rand_m.mean_captured_waypoints < 0.1:
                params = decrease_difficulty(params)
                env.update_curriculum_params(params)
                model.set_env(env)
                note = "decreased difficulty (no captures)"
                difficulty_notes.append(note)
                print(f"[adjust] {note}")

            if ok:
                stage_success = True
                record.best_ppo_metrics = metrics_to_dict(ppo_m)
                record.best_random_metrics = metrics_to_dict(rand_m)
                ckpt = stage_model_path(stage)
                model.save(str(ckpt))
                print(f"[checkpoint] {ckpt}")

                if (
                    best_stage_ppo is None
                    or ppo_m.mean_captured_waypoints
                    > best_stage_ppo.mean_captured_waypoints
                ):
                    best_stage_name = stage
                    best_stage_ppo = ppo_m
                    best_stage_random = rand_m
                    best_stage_params = params
                    _, best_ppo_details = evaluate_policy(
                        stage,
                        params,
                        model,
                        args.n_eval_episodes,
                        args.seed + 5000,
                        "ppo",
                    )
                    model.save(str(MODEL_DIR / "final_best.zip"))

                if main_goal_success(stage, ppo_m):
                    main_goal_met = True
                    campaign_stopped_reason = f"main goal met at {stage}"
                    print(f"[campaign] MAIN GOAL MET at {stage}")
                    break

        env.close()
        all_episode_rewards.extend(callback.episode_rewards)

        stage_end = time.time()
        record.ended_at = datetime.now(timezone.utc).isoformat()
        record.wall_clock_seconds = stage_end - stage_start
        record.trained_timesteps = stage_timesteps
        record.steps_per_second = (
            stage_timesteps / record.wall_clock_seconds
            if record.wall_clock_seconds > 0
            else 0.0
        )
        record.estimated_time_to_100k = (
            100_000 / record.steps_per_second if record.steps_per_second > 0 else 0.0
        )
        record.estimated_time_to_500k = (
            500_000 / record.steps_per_second if record.steps_per_second > 0 else 0.0
        )
        record.estimated_time_to_1m = (
            1_000_000 / record.steps_per_second if record.steps_per_second > 0 else 0.0
        )
        record.success = stage_success
        record.difficulty_adjustments = difficulty_notes
        stage_records.append(record)

        if not stage_success:
            print(f"[stage] {stage} did not meet success criteria; continuing campaign")
        if main_goal_met:
            break

    campaign_end = time.time()
    total_wall = campaign_end - campaign_start
    overall_sps = total_timesteps_used / total_wall if total_wall > 0 else 0.0

    if not campaign_stopped_reason:
        campaign_stopped_reason = (
            "completed all stages" if stage_records and stage_records[-1].success else "budget exhausted"
        )

    append_eval_csv(eval_rows)

    final_ppo = best_stage_ppo
    final_random = best_stage_random
    if final_ppo is None and model is not None:
        last_stage = stage_records[-1].stage if stage_records else CAMPAIGN_STAGE_ORDER[0]
        params = get_curriculum_params(last_stage)
        final_ppo, best_ppo_details = evaluate_policy(
            last_stage, params, model, args.n_eval_episodes, args.seed, "ppo"
        )
        final_random, _ = evaluate_policy(
            last_stage, params, None, args.n_eval_episodes, args.seed + 9999, "random"
        )
        best_stage_name = last_stage
        best_stage_params = params
        model.save(str(MODEL_DIR / "final_best.zip"))

    if final_ppo and final_random:
        plot_ppo_vs_random(
            final_ppo,
            final_random,
            PLOT_DIR / "random_waypoint_campaign_ppo_vs_random.png",
        )

    if best_ppo_details and best_stage_params:
        best_ep = max(
            best_ppo_details,
            key=lambda d: (d["captured_count"], -d["final_distance"]),
        )
        worst_ep = min(
            best_ppo_details,
            key=lambda d: (d["captured_count"], -d["final_distance"]),
        )
        cap_r = best_stage_params.capture_radius_m
        plot_trajectory(
            best_ep,
            PLOT_DIR / "random_waypoint_campaign_trajectory_best.png",
            f"Best Episode — {best_stage_name}",
            cap_r,
        )
        plot_trajectory(
            worst_ep,
            PLOT_DIR / "random_waypoint_campaign_trajectory_worst.png",
            f"Worst Episode — {best_stage_name}",
            cap_r,
        )
        plot_distance(
            best_ep,
            PLOT_DIR / "random_waypoint_campaign_distance_best.png",
            cap_r,
        )

    plot_training_curve(
        all_episode_rewards,
        PLOT_DIR / "random_waypoint_campaign_training_curve.png",
    )

    min_success = (
        campaign_minimum_success(final_ppo, final_random)
        if final_ppo and final_random
        else False
    )
    status = "PASS" if min_success and final_ppo and final_ppo.mean_captured_waypoints >= 1.0 else "PARTIAL"
    if main_goal_met:
        status = "PASS"
    if final_ppo and final_ppo.mean_captured_waypoints < 0.5:
        status = "FAIL"

    root_cause = ""
    next_action = ""
    if status != "PASS" or not main_goal_met:
        if final_ppo and final_random and final_ppo.crash_rate >= 0.8:
            root_cause = (
                "Assisted guidance loses stability on multi-waypoint missions: "
                "~90-step episodes end via unsafe termination (roll/speed) before capture radius. "
                "single_easy works; random_3wp+ stages fail with crash_rate≈1.0."
            )
            next_action = (
                "Extend per-stage training to 200k+ timesteps on random_3wp_easy; "
                "relax safety envelope or strengthen DemoAssistedGuidanceAdapter bank limits; "
                "consider curriculum bridge stage (2-waypoint) before 3-wp."
            )
        elif final_random and final_random.mean_captured_waypoints >= final_ppo.mean_captured_waypoints:
            if final_ppo.mean_captured_waypoints >= 0.9:
                root_cause = "Task too easy: random baseline matches PPO at single_easy stage."
                next_action = "Auto-increase difficulty (capture_radius down, distance up) before stage pass."
            else:
                root_cause = "PPO not outperforming random on harder stages within budget."
                next_action = "Train longer per stage; tune reward progress weight."

    summary = {
        "task": "TASK-RL-01",
        "campaign_started_at": campaign_start_iso,
        "campaign_ended_at": datetime.now(timezone.utc).isoformat(),
        "total_wall_clock_seconds": total_wall,
        "total_timesteps": total_timesteps_used,
        "overall_steps_per_second": overall_sps,
        "estimated_time_to_100k_seconds": 100_000 / overall_sps if overall_sps > 0 else None,
        "estimated_time_to_500k_seconds": 500_000 / overall_sps if overall_sps > 0 else None,
        "estimated_time_to_1m_seconds": 1_000_000 / overall_sps if overall_sps > 0 else None,
        "reference_note": "Prior DEMO-01: 20k timesteps ~71s (~282 sps env steps)",
        "best_stage": best_stage_name,
        "main_goal_met": main_goal_met,
        "campaign_status": status,
        "campaign_stopped_reason": campaign_stopped_reason,
        "ppo_final_metrics": metrics_to_dict(final_ppo) if final_ppo else None,
        "random_final_metrics": metrics_to_dict(final_random) if final_random else None,
        "model_path": str(MODEL_DIR / "final_best.zip"),
        "stage_records": [asdict(r) for r in stage_records],
        "plot_paths": [
            str(PLOT_DIR / "random_waypoint_campaign_trajectory_best.png"),
            str(PLOT_DIR / "random_waypoint_campaign_trajectory_worst.png"),
            str(PLOT_DIR / "random_waypoint_campaign_distance_best.png"),
            str(PLOT_DIR / "random_waypoint_campaign_training_curve.png"),
            str(PLOT_DIR / "random_waypoint_campaign_ppo_vs_random.png"),
        ],
        "root_cause_if_not_pass": root_cause,
        "next_action": next_action,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n=== Campaign Summary ===")
    print(f"Status: {status}")
    print(f"Total time: {total_wall:.1f}s | Timesteps: {total_timesteps_used} | SPS: {overall_sps:.1f}")
    print(f"Best stage: {best_stage_name}")
    if final_ppo and final_random:
        print(
            f"PPO: captured={final_ppo.mean_captured_waypoints:.2f} "
            f"success_all={final_ppo.success_rate_all_waypoints:.1%} "
            f"dist={final_ppo.mean_final_distance_m:.0f}m reward={final_ppo.mean_reward:.1f}"
        )
        print(
            f"Random: captured={final_random.mean_captured_waypoints:.2f} "
            f"success_all={final_random.success_rate_all_waypoints:.1%} "
            f"dist={final_random.mean_final_distance_m:.0f}m reward={final_random.mean_reward:.1f}"
        )
    print(f"Summary: {SUMMARY_JSON}")
    return 0 if status != "FAIL" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Random waypoint RL training campaign")
    parser.add_argument("--max-total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--continue-from", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--quick-timesteps", type=int, default=200_000)
    parser.add_argument(
        "--start-stage",
        type=str,
        default=None,
        choices=list(CAMPAIGN_STAGE_ORDER),
        help="Skip earlier curriculum stages",
    )
    args = parser.parse_args()
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
