"""PPO training for a randomized 3WP stage (TASK-RL-RANDOMIZED-STRATEGY)."""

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
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import load_stage_strategy_config, make_randomized_stage_env, run_demo_episode  # noqa: E402
from demo_nan_guard import NaNSafeDemoWrapper  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    WARM_START_FIXED,
    eval_log_path,
    model_dir,
    model_path,
    strategy_config_path,
    train_log_path,
    training_summary_path,
)


class EpisodeStatsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.nan_aborts = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        if infos and len(infos) > 0 and infos[0].get("nan_abort"):
            self.nan_aborts += 1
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


def resolve_warm_start(stage: str, warm_start: str | None) -> Path | None:
    if warm_start == "none":
        return None
    if warm_start and warm_start not in ("auto", "latest"):
        p = Path(warm_start)
        return p if p.exists() else None
    prev = {"medium": "easy", "full": "medium"}
    if stage in prev:
        prev_model = model_path(prev[stage])
        if prev_model.exists():
            return prev_model
    latest = model_dir(stage) / "final.zip"
    if latest.exists():
        return latest
    if WARM_START_FIXED.exists():
        return WARM_START_FIXED
    return None


def build_scratch_model(env: DummyVecEnv, lr: float, seed: int, device: str, airspeed_first: bool = False) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=lr,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0 if airspeed_first else 0.001,
        clip_range=0.1 if airspeed_first else 0.15,
        max_grad_norm=0.5,
        policy_kwargs={"log_std_init": -3.0},
        device=device,
        seed=seed,
    )


def evaluate_stage(model: PPO, stage: str, curriculum, learnability, reward, action, episodes: int, base_seed: int):
    env = make_randomized_stage_env(
        stage,
        mode="residual",
        curriculum=curriculum,
        learnability=learnability,
        reward_strategy=reward,
        action_strategy=action,
    )
    details = []
    try:
        for ep in range(episodes):
            details.append(
                run_demo_episode(env, base_seed + ep, model=model, policy="residual", episode_index=ep)
            )
    finally:
        env.close()
    captured = [d["captured_count"] for d in details]
    return {
        "mean_captured_waypoints": float(np.mean(captured)),
        "max_captured_waypoints": float(np.max(captured)),
        "success_rate_3of3": float(np.mean([d["all_captured"] for d in details])),
        "crash_rate": float(np.mean([d["unsafe_termination"] for d in details])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO on randomized 3WP stage")
    parser.add_argument("--stage", required=True, choices=["easy", "easy_northbound", "medium", "full"])
    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-start", default="auto")
    parser.add_argument("--eval-every", type=int, default=25000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--force", action="store_true", help="Train even if teacher gate not passed")
    parser.add_argument("--energy-aware", action="store_true", help="Use energy-aware guidance adapter")
    parser.add_argument("--airspeed-first", action="store_true", help="Use AirspeedFirst guidance adapter")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg_path = strategy_config_path(args.stage)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}. Run teacher search first.")
    curriculum, learnability, reward, action, meta = load_stage_strategy_config(cfg_path)
    if args.airspeed_first:
        learnability = learnability.with_overrides(
            airspeed_first_guidance=True,
            residual_heading_deg=8.0,
            residual_altitude_ft=50.0,
            residual_speed_kts=5.0,
        )
        reward = reward.with_overrides(
            speed_safety_enabled=True,
            speed_critical_penalty=8.0,
            speed_safe_bonus=0.08,
            unsafe_penalty=300.0,
        )
    elif args.energy_aware:
        learnability = learnability.with_overrides(energy_aware_guidance=True)
    if not meta.get("teacher_passed") and not args.force:
        raise RuntimeError(f"Teacher gate not passed for stage {args.stage}. Use --force to override.")

    total_timesteps = 100000 if args.quick else args.timesteps
    lr = 5e-5 if args.airspeed_first else (1e-4 if args.stage == "easy" else 5e-5)

    def _init():
        env = make_randomized_stage_env(
            args.stage,
            mode="residual",
            curriculum=curriculum,
            learnability=learnability,
            reward_strategy=reward,
            action_strategy=action,
            energy_aware=learnability.energy_aware_guidance,
            airspeed_first=learnability.airspeed_first_guidance,
        )
        return NaNSafeDemoWrapper(env)

    vec_env = DummyVecEnv([_init])
    warm = resolve_warm_start(args.stage, args.warm_start)
    if warm:
        model = PPO.load(str(warm), env=vec_env, device=args.device)
        model.set_env(vec_env)
        model.learning_rate = lr
        started_from = str(warm)
    else:
        model = build_scratch_model(vec_env, lr, args.seed, args.device, airspeed_first=args.airspeed_first)
        started_from = "scratch"
    vec_env.close()

    callback = EpisodeStatsCallback()
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    trained = 0
    wall_start = time.time()
    best_metrics: dict[str, float] | None = None
    latest = model_dir(args.stage) / "final.zip"
    nan_retries = 0

    while trained < total_timesteps:
        chunk = min(args.eval_every, total_timesteps - trained)
        chunk_start = time.time()
        try:
            model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
        except ValueError as exc:
            if "nan" not in str(exc).lower() or nan_retries >= 5:
                raise
            nan_retries += 1
            if latest.exists():
                recovery = DummyVecEnv([_init])
                model = PPO.load(str(latest), env=recovery, device=args.device)
                model.set_env(recovery)
            continue
        trained += chunk
        model_dir(args.stage).mkdir(parents=True, exist_ok=True)
        ckpt = model_dir(args.stage) / f"checkpoint_{trained}.zip"
        model.save(str(ckpt))
        model.save(str(model_path(args.stage)))
        latest.write_bytes(ckpt.read_bytes())
        train_rows.append(
            {
                "timesteps": trained,
                "chunk_wall_sec": time.time() - chunk_start,
                "nan_aborts": callback.nan_aborts,
            }
        )
        metrics = evaluate_stage(
            model, args.stage, curriculum, learnability, reward, action, args.n_eval_episodes, 2000
        )
        eval_rows.append({"timesteps": trained, **metrics})
        if best_metrics is None or metrics["mean_captured_waypoints"] > best_metrics["mean_captured_waypoints"]:
            best_metrics = metrics
        if metrics["mean_captured_waypoints"] >= 2.5 and metrics["success_rate_3of3"] >= 0.3:
            break

    append_csv(train_log_path(args.stage), train_rows)
    append_csv(eval_log_path(args.stage), eval_rows)
    summary = {
        "stage": args.stage,
        "started_from": started_from,
        "total_timesteps": trained,
        "total_wall_clock_sec": time.time() - wall_start,
        "best_eval": best_metrics,
        "model_path": str(model_path(args.stage)),
    }
    with training_summary_path(args.stage).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"=== Train {args.stage} ===")
    print(f"Timesteps: {trained}")
    if best_metrics:
        print(f"Best mean captured: {best_metrics['mean_captured_waypoints']:.2f}")
    print(f"Model: {model_path(args.stage)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
