"""Evaluate PPO vs random vs teacher on demo_3wp_randomized (TASK-DEMO-FINAL-2)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import make_randomized_demo_env, run_demo_episode  # noqa: E402

MODEL_PATH = OUTPUT_DIR / "models" / "demo_3wp_randomized_agent.zip"
PPO_CSV = OUTPUT_DIR / "logs" / "demo_3wp_randomized_eval_ppo.csv"
RANDOM_CSV = OUTPUT_DIR / "logs" / "demo_3wp_randomized_eval_random.csv"
TEACHER_CSV = OUTPUT_DIR / "logs" / "demo_3wp_randomized_eval_teacher.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "demo_3wp_randomized_eval_summary.json"


def episode_row(d: dict[str, Any], policy: str) -> dict[str, Any]:
    return {
        "policy": policy,
        "seed": d["seed"],
        "captured_count": d["captured_count"],
        "all_captured": int(d["all_captured"]),
        "final_distance_m": d["final_distance"],
        "total_reward": d["total_reward"],
        "episode_length": d["episode_length"],
        "unsafe_termination": d["unsafe_termination"],
        "timeout_termination": d["timeout_termination"],
        "heading_offset_deg": d.get("heading_offset_deg", 0.0),
        "wp1_x_m": d.get("wp1_x_m", d["waypoints"][0][0] if d["waypoints"] else 0.0),
        "wp1_y_m": d.get("wp1_y_m", d["waypoints"][0][1] if d["waypoints"] else 0.0),
        "wp2_x_m": d.get("wp2_x_m", d["waypoints"][1][0] if len(d["waypoints"]) > 1 else 0.0),
        "wp2_y_m": d.get("wp2_y_m", d["waypoints"][1][1] if len(d["waypoints"]) > 1 else 0.0),
        "wp3_x_m": d.get("wp3_x_m", d["waypoints"][2][0] if len(d["waypoints"]) > 2 else 0.0),
        "wp3_y_m": d.get("wp3_y_m", d["waypoints"][2][1] if len(d["waypoints"]) > 2 else 0.0),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    def _finite_mean(key: str) -> float:
        vals = [r[key] for r in rows if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "mean_captured": float(np.mean([r["captured_count"] for r in rows])),
        "success_rate_3of3": float(np.mean([r["all_captured"] for r in rows])),
        "mean_final_distance_m": _finite_mean("final_distance_m"),
        "mean_reward": _finite_mean("total_reward"),
        "crash_rate": float(np.mean([r["unsafe_termination"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout_termination"] for r in rows])),
    }


def acceptance_verdict(ppo_summary: dict[str, float], n_3of3_replays: int = 0) -> str:
    mean_cap = ppo_summary["mean_captured"]
    sr = ppo_summary["success_rate_3of3"]
    if sr >= 0.50 and n_3of3_replays >= 5:
        return "STRONG PASS"
    if mean_cap >= 2.5 and n_3of3_replays >= 3:
        return "PASS"
    if mean_cap >= 2.0 and n_3of3_replays >= 1:
        return "PARTIAL"
    return "FAIL"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def eval_policy(
    policy: str,
    episodes: int,
    base_seed: int,
    model: PPO | None = None,
) -> list[dict[str, Any]]:
    mode = "teacher" if policy == "teacher" else "residual"
    env = make_randomized_demo_env(mode=mode)  # type: ignore[arg-type]
    rows: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            d = run_demo_episode(
                env,
                base_seed + ep,
                model=model,
                policy=policy,  # type: ignore[arg-type]
                episode_index=ep,
            )
            rows.append(episode_row(d, policy))
    finally:
        env.close()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate demo_3wp_randomized policies")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run train_demo_3wp_randomized_agent.py first.")

    model = PPO.load(str(MODEL_PATH), device=args.device)

    ppo_rows = eval_policy("residual", args.episodes, args.base_seed, model=model)
    random_rows = eval_policy("random", args.episodes, args.base_seed + 10000)
    teacher_rows = eval_policy("teacher", args.episodes, args.base_seed + 20000)

    write_csv(PPO_CSV, ppo_rows)
    write_csv(RANDOM_CSV, random_rows)
    write_csv(TEACHER_CSV, teacher_rows)

    ppo_summary = summarize(ppo_rows)
    random_summary = summarize(random_rows)
    teacher_summary = summarize(teacher_rows)
    verdict = acceptance_verdict(ppo_summary)

    summary = {
        "episodes_per_policy": args.episodes,
        "ppo": ppo_summary,
        "random": random_summary,
        "teacher": teacher_summary,
        "verdict": verdict,
        "model_path": str(MODEL_PATH),
        "csv_paths": {
            "ppo": str(PPO_CSV),
            "random": str(RANDOM_CSV),
            "teacher": str(TEACHER_CSV),
        },
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Demo 3WP Randomized Evaluation ===")
    print(f"PPO mean captured: {ppo_summary['mean_captured']:.2f}")
    print(f"PPO success_rate_3of3: {ppo_summary['success_rate_3of3']:.2f}")
    print(f"Teacher mean captured: {teacher_summary['mean_captured']:.2f}")
    print(f"Random mean captured: {random_summary['mean_captured']:.2f}")
    print(f"Verdict (pre-replay): {verdict}")
    print(f"Summary: {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
