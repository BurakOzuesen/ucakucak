"""PPO fine-tune for demo_3wp_randomized (TASK-DEMO-FINAL-2)."""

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
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    get_demo_randomized_curriculum,
    get_demo_randomized_learnability,
    make_randomized_demo_env,
)
from demo_nan_guard import NaNSafeDemoWrapper  # noqa: E402

WARM_START = OUTPUT_DIR / "models" / "demo_3wp_agent.zip"
MODEL_PATH = OUTPUT_DIR / "models" / "demo_3wp_randomized_agent.zip"
MODEL_DIR = OUTPUT_DIR / "models" / "demo_3wp_randomized_agent"
TRAIN_LOG = OUTPUT_DIR / "logs" / "demo_3wp_randomized_training_log.csv"
EVAL_LOG = OUTPUT_DIR / "logs" / "demo_3wp_randomized_eval_log.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "demo_3wp_randomized_training_summary.json"


class EpisodeStatsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_captured: list[int] = []
        self.nan_aborts = 0
        self._cur_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is None or dones is None:
            return True
        self._cur_reward += float(rewards[0])
        if infos and len(infos) > 0 and infos[0].get("nan_abort"):
            self.nan_aborts += 1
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


def make_training_env(seed: int) -> DummyVecEnv:
    def _init():
        env = make_randomized_demo_env(mode="residual")
        env = NaNSafeDemoWrapper(env)
        env.reset(seed=seed)
        return env

    return DummyVecEnv([_init])


def build_scratch_model(env: DummyVecEnv, seed: int, device: str) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.001,
        clip_range=0.15,
        max_grad_norm=0.5,
        policy_kwargs={"log_std_init": -3.0},
        device=device,
        seed=seed,
    )


def load_warm_start_model(env: DummyVecEnv, device: str) -> PPO:
    model = PPO.load(str(WARM_START), env=env, device=device)
    model.set_env(env)
    model.learning_rate = 1e-4
    model.ent_coef = 0.001
    return model


def safe_predict(model: PPO, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
    try:
        action, _ = model.predict(obs, deterministic=deterministic)
        action = np.asarray(action, dtype=np.float32)
        if not np.all(np.isfinite(action)):
            raise ValueError("non-finite action from policy")
        return action
    except (ValueError, RuntimeError):
        return np.zeros(3, dtype=np.float32)


def evaluate(
    model: PPO | None,
    episodes: int,
    base_seed: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = make_randomized_demo_env(mode="residual")
    details: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            obs, info = env.reset(seed=base_seed + ep)
            heading_offset_deg = float(env._init_heading_offset_deg)
            waypoints = list(info["waypoints"])
            wp_fields = {
                f"wp{i}_x_m": float(waypoints[i - 1][0])
                for i in range(1, min(4, len(waypoints) + 1))
            }
            wp_fields.update(
                {
                    f"wp{i}_y_m": float(waypoints[i - 1][1])
                    for i in range(1, min(4, len(waypoints) + 1))
                }
            )
            total_wp = int(info["total_waypoints"])
            trajectory_x = [float(info["local_x_m"])]
            trajectory_y = [float(info["local_y_m"])]
            distances: list[float] = []
            rewards: list[float] = []
            terminated = truncated = False
            unsafe = False
            while not (terminated or truncated):
                if model is None:
                    action = env.action_space.sample()
                else:
                    action = safe_predict(model, obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                trajectory_x.append(float(info["local_x_m"]))
                trajectory_y.append(float(info["local_y_m"]))
                distances.append(float(info["distance_to_waypoint_m"]))
                rewards.append(float(reward))
                unsafe = unsafe or bool(info.get("unsafe_termination", False))

            final_wp_idx = min(int(info["active_waypoint_index"]), len(waypoints) - 1)
            final_wp = waypoints[final_wp_idx]
            final_distance = float(
                np.hypot(float(info["local_x_m"]) - final_wp[0], float(info["local_y_m"]) - final_wp[1])
            )
            details.append(
                {
                    "seed": base_seed + ep,
                    "captured_count": int(info["captured_count"]),
                    "all_captured": int(info["captured_count"]) >= total_wp,
                    "final_distance": final_distance,
                    "total_reward": float(sum(rewards)),
                    "unsafe_termination": int(unsafe),
                    "timeout_termination": int(info.get("timeout_termination", False)),
                    "heading_offset_deg": heading_offset_deg,
                    **wp_fields,
                }
            )
    finally:
        env.close()

    finite = [d for d in details if np.isfinite(d["total_reward"])]
    if not finite:
        finite = details
    captured = [d["captured_count"] for d in finite]
    finals = [d["final_distance"] for d in finite]
    rewards = [d["total_reward"] for d in finite]
    metrics = {
        "mean_captured_waypoints": float(np.mean(captured)),
        "max_captured_waypoints": float(np.max(captured)),
        "success_rate_3of3": float(np.mean([d["all_captured"] for d in finite])),
        "mean_final_distance": float(np.mean(finals)),
        "mean_reward": float(np.mean(rewards)),
        "crash_rate": float(np.mean([d["unsafe_termination"] for d in finite])),
        "timeout_rate": float(np.mean([d["timeout_termination"] for d in finite])),
        "n_finite_episodes": float(len(finite)),
    }
    return metrics, details


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO demo_3wp_randomized agent")
    parser.add_argument("--timesteps", type=int, default=300000)
    parser.add_argument("--quick", action="store_true", help="Use 100000 timesteps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-from", choices=["latest", "none"], default="none")
    parser.add_argument("--eval-every", type=int, default=25000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    total_timesteps = 100000 if args.quick else args.timesteps
    curriculum = get_demo_randomized_curriculum()
    learnability = get_demo_randomized_learnability()
    eval_base_seed = 1000

    env = make_training_env(args.seed)
    latest = MODEL_DIR / "final.zip"
    started_from = "scratch"
    if args.continue_from == "latest" and latest.exists():
        model = PPO.load(str(latest), env=env, device=args.device)
        model.set_env(env)
        started_from = str(latest)
    elif WARM_START.exists():
        try:
            model = load_warm_start_model(env, args.device)
            started_from = str(WARM_START)
        except Exception as exc:
            print(f"WARNING: warm-start load failed ({exc}), using scratch")
            model = build_scratch_model(env, args.seed, args.device)
    else:
        print(f"WARNING: warm-start model not found at {WARM_START}, training from scratch")
        model = build_scratch_model(env, args.seed, args.device)
    env.close()

    callback = EpisodeStatsCallback()
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    wall_start = time.time()
    trained = 0
    best_metrics: dict[str, float] | None = None
    nan_chunks_skipped = 0
    nan_retries = 0
    max_nan_retries = 5

    while trained < total_timesteps:
        chunk = min(args.eval_every, total_timesteps - trained)
        chunk_start = time.time()
        chunk_ok = True
        try:
            model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
        except ValueError as exc:
            if "nan" not in str(exc).lower():
                raise
            nan_chunks_skipped += 1
            nan_retries += 1
            chunk_ok = False
            print(f"WARNING: NaN at {trained} timesteps, recovering: {exc}")
            if nan_retries > max_nan_retries:
                print("ERROR: too many NaN retries, stopping training")
                break
            if latest.exists():
                recovery_env = make_training_env(args.seed)
                model = PPO.load(str(latest), env=recovery_env, device=args.device)
                model.set_env(recovery_env)
            elif WARM_START.exists() and started_from != "scratch" and started_from != "scratch_after_nan":
                print("WARNING: falling back to scratch model after warm-start NaN")
                recovery_env = make_training_env(args.seed)
                model = build_scratch_model(recovery_env, args.seed, args.device)
                started_from = "scratch_after_nan"
            else:
                recovery_env = make_training_env(args.seed)
                model = build_scratch_model(recovery_env, args.seed, args.device)
                started_from = "scratch_after_nan"
            continue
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
                "nan_aborts": callback.nan_aborts,
                "chunk_ok": int(chunk_ok),
            }
        )

        if chunk_ok:
            metrics, _ = evaluate(model, args.n_eval_episodes, eval_base_seed)
            eval_rows.append({"timesteps": trained, **metrics})
            if best_metrics is None or metrics["mean_captured_waypoints"] > best_metrics["mean_captured_waypoints"]:
                best_metrics = metrics

    total_wall = time.time() - wall_start
    append_csv(TRAIN_LOG, train_rows)
    append_csv(EVAL_LOG, eval_rows)

    summary = {
        "started_from": started_from,
        "curriculum_mode": "demo_3wp_randomized",
        "capture_radius_m": curriculum.capture_radius_m,
        "learnability": learnability.to_dict(),
        "total_timesteps": trained,
        "total_wall_clock_sec": total_wall,
        "steps_per_sec": trained / max(total_wall, 1e-9),
        "nan_chunks_skipped": nan_chunks_skipped,
        "nan_aborts": callback.nan_aborts,
        "best_eval": best_metrics,
        "final_eval": eval_rows[-1] if eval_rows else None,
        "model_path": str(MODEL_PATH),
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Demo 3WP Randomized PPO Training ===")
    print(f"Started from: {started_from}")
    print(f"Timesteps: {trained}")
    print(f"Wall-clock: {total_wall:.1f} s")
    if best_metrics:
        print(f"Best mean captured: {best_metrics['mean_captured_waypoints']:.2f}")
        print(f"Best success_rate_3of3: {best_metrics['success_rate_3of3']:.2f}")
    print(f"Model: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
