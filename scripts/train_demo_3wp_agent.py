"""PPO residual training for demo_3wp (TASK-DEMO-FINAL)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    get_demo_reset_options,
    get_fixed_waypoints,
    load_demo_config,
    make_demo_env,
    run_demo_episode,
    wrap_demo_env_for_training,
)

CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"
MODEL_PATH = OUTPUT_DIR / "models" / "demo_3wp_agent.zip"
MODEL_DIR = OUTPUT_DIR / "models" / "demo_3wp_agent"
TRAIN_LOG = OUTPUT_DIR / "logs" / "demo_3wp_training_log.csv"
EVAL_LOG = OUTPUT_DIR / "logs" / "demo_3wp_eval_log.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "demo_3wp_training_summary.json"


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


def evaluate(
    curriculum,
    learnability,
    model: PPO | None,
    episodes: int,
    base_seed: int,
    fixed_waypoints: list[tuple[float, float]] | None = None,
    reset_options: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = make_demo_env(curriculum, learnability, mode="residual")
    details: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            details.append(
                run_demo_episode(
                    env,
                    base_seed + ep,
                    model=model,
                    policy="residual",
                    episode_index=ep,
                    fixed_waypoints=fixed_waypoints,
                    reset_options=reset_options,
                )
            )
    finally:
        env.close()

    captured = [d["captured_count"] for d in details]
    finals = [d["final_distance"] for d in details]
    rewards = [d["total_reward"] for d in details]
    metrics = {
        "mean_captured_waypoints": float(np.mean(captured)),
        "max_captured_waypoints": float(np.max(captured)),
        "success_rate_3of3": float(np.mean([d["all_captured"] for d in details])),
        "mean_final_distance": float(np.mean(finals)),
        "mean_reward": float(np.mean(rewards)),
        "crash_rate": float(np.mean([d["unsafe_termination"] for d in details])),
        "timeout_rate": float(np.mean([d["timeout_termination"] for d in details])),
    }
    return metrics, details


def should_early_stop(metrics: dict[str, float]) -> bool:
    return (
        metrics["max_captured_waypoints"] >= 3.0
        or metrics["success_rate_3of3"] >= 0.30
        or metrics["mean_captured_waypoints"] >= 2.5
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO demo_3wp agent")
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--quick", action="store_true", help="Use 50000 timesteps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-from", choices=["latest", "none"], default="none")
    parser.add_argument("--eval-every", type=int, default=25000)
    parser.add_argument("--n-eval-episodes", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not CONFIG_JSON.exists():
        raise FileNotFoundError(
            f"Missing {CONFIG_JSON}. Run find_demo_3wp_teacher_success.py first."
        )

    total_timesteps = 50000 if args.quick else args.timesteps
    curriculum, learnability, cfg_meta = load_demo_config(CONFIG_JSON)
    fixed_waypoints = get_fixed_waypoints(cfg_meta)
    reset_options = get_demo_reset_options(cfg_meta)
    eval_base_seed = int(cfg_meta.get("demo_seed", 42))

    env = make_demo_env(curriculum, learnability, mode="residual")
    env = wrap_demo_env_for_training(env, cfg_meta)
    latest = MODEL_DIR / "final.zip"
    if args.continue_from == "latest" and latest.exists():
        model = PPO.load(str(latest), env=env, device=args.device)
        model.set_env(env)
        started_from = str(latest)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.0,
            clip_range=0.2,
            max_grad_norm=0.5,
            policy_kwargs={"log_std_init": -4.0},
            device=args.device,
            seed=args.seed,
        )
        started_from = "scratch"
    env.close()

    callback = EpisodeStatsCallback()
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    wall_start = time.time()
    trained = 0
    best_metrics: dict[str, float] | None = None
    early_stopped = False

    while trained < total_timesteps:
        chunk = min(args.eval_every, total_timesteps - trained)
        chunk_start = time.time()
        try:
            model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
        except ValueError as exc:
            if "nan" not in str(exc).lower():
                raise
            print(f"WARNING: training stopped early due to NaN at {trained} timesteps: {exc}")
            break
        chunk_wall = time.time() - chunk_start
        trained += chunk

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint = MODEL_DIR / f"checkpoint_{trained}.zip"
        model.save(str(checkpoint))
        model.save(str(MODEL_PATH))
        latest.write_bytes(checkpoint.read_bytes())

        train_rows.append(
            {
                "timesteps": trained,
                "chunk_wall_sec": chunk_wall,
                "cumulative_wall_sec": time.time() - wall_start,
                "steps_per_sec": chunk / max(chunk_wall, 1e-9),
            }
        )

        metrics, _ = evaluate(
            curriculum,
            learnability,
            model,
            1,
            eval_base_seed,
            fixed_waypoints=fixed_waypoints,
            reset_options=reset_options,
        )
        eval_rows.append({"timesteps": trained, **metrics})
        if best_metrics is None or metrics["mean_captured_waypoints"] > best_metrics["mean_captured_waypoints"]:
            best_metrics = metrics

        if should_early_stop(metrics):
            early_stopped = True
            break

    total_wall = time.time() - wall_start
    append_csv(TRAIN_LOG, train_rows)
    append_csv(EVAL_LOG, eval_rows)

    summary = {
        "started_from": started_from,
        "total_timesteps": trained,
        "total_wall_clock_sec": total_wall,
        "steps_per_sec": trained / max(total_wall, 1e-9),
        "early_stopped": early_stopped,
        "best_eval": best_metrics,
        "final_eval": eval_rows[-1] if eval_rows else None,
        "model_path": str(MODEL_PATH),
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Demo 3WP PPO Training ===")
    print(f"Timesteps: {trained}")
    print(f"Wall-clock: {total_wall:.1f} s")
    print(f"Early stopped: {early_stopped}")
    if best_metrics:
        print(f"Best mean captured: {best_metrics['mean_captured_waypoints']:.2f}")
        print(f"Best max captured: {best_metrics['max_captured_waypoints']:.0f}")
        print(f"Best success_rate_3of3: {best_metrics['success_rate_3of3']:.2f}")
    print(f"Model: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
