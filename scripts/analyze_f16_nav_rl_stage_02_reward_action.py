"""Reward/action diagnosis for Stage02 selected model with Stage01 comparison."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402

from f16_nav_rl_config import DEFAULT_STAGE02_CONFIG, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

SELECTED_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_selected_agent.zip"
SELECTION_SUMMARY = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_selected_model_summary.json"
STAGE01_DIAG = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_reward_action_analysis.json"
ACTION_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_02_action_distribution.png"
REWARD_PLOT = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_02_reward_terms.png"
EPISODES = 20


def probe_model(model_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    model = PPO.load(str(model_path))
    env = F16NavRLEnv(config_dict=cfg)
    actions: list[list[float]] = []
    saturated = 0
    total_steps = 0
    bank_deltas: list[float] = []
    unsafe_penalty_steps = 0
    reward_term_sums: dict[str, list[float]] = defaultdict(list)
    progress_terms: list[float] = []

    try:
        for ep in range(EPISODES):
            obs, _ = env.reset(seed=ep)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32).reshape(3)
                actions.append(action.tolist())
                if np.any(np.abs(action) > 0.95):
                    saturated += 1
                total_steps += 1

                obs, _, terminated, truncated, info = env.step(action)
                teacher_bank = float(info.get("teacher_target_bank_deg") or 0)
                applied_bank = float(info.get("applied_target_bank_deg") or 0)
                bank_deltas.append(applied_bank - teacher_bank)

                terms = info.get("reward_terms") or {}
                for k, v in terms.items():
                    reward_term_sums[k].append(float(v))
                progress_terms.append(float(terms.get("progress", 0)))
                if float(terms.get("unsafe_penalty", 0)) != 0:
                    unsafe_penalty_steps += 1

                if terminated or truncated:
                    break
    finally:
        env.close()

    actions_arr = np.array(actions) if actions else np.zeros((0, 3))
    term_stats = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in reward_term_sums.items()}

    return {
        "total_steps": total_steps,
        "action_mean": actions_arr.mean(axis=0).tolist() if len(actions_arr) else [0, 0, 0],
        "action_std": actions_arr.std(axis=0).tolist() if len(actions_arr) else [0, 0, 0],
        "saturation_rate": saturated / total_steps if total_steps else 0.0,
        "bank_delta_mean": float(np.mean(bank_deltas)) if bank_deltas else 0.0,
        "bank_delta_std": float(np.std(bank_deltas)) if bank_deltas else 0.0,
        "unsafe_penalty_frequency": unsafe_penalty_steps / total_steps if total_steps else 0.0,
        "progress_reward_mean": float(np.mean(progress_terms)) if progress_terms else 0.0,
        "reward_terms": term_stats,
    }


def main() -> int:
    model_path = SELECTED_MODEL
    if SELECTION_SUMMARY.exists():
        with SELECTION_SUMMARY.open(encoding="utf-8") as handle:
            sel = json.load(handle)
        model_path = Path(sel.get("selected_model_path", SELECTED_MODEL))

    if not model_path.exists():
        print(f"Missing selected model: {model_path}")
        return 1

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE02_CONFIG)
    stage02 = probe_model(model_path, cfg)

    stage01: dict[str, Any] = {}
    if STAGE01_DIAG.exists():
        with STAGE01_DIAG.open(encoding="utf-8") as handle:
            stage01 = json.load(handle)

    stage01_vs_stage02 = {
        "saturation_rate_delta": stage02["saturation_rate"] - float(stage01.get("saturation_rate", 0)),
        "bank_delta_mean_delta": stage02["bank_delta_mean"] - float(stage01.get("bank_delta_mean", 0)),
        "unsafe_penalty_freq_delta": stage02["unsafe_penalty_frequency"]
        - float(stage01.get("unsafe_penalty_frequency", 0)),
        "action_mean_delta": [
            stage02["action_mean"][i] - float(stage01.get("action_mean", [0, 0, 0])[i])
            for i in range(3)
        ],
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "episodes": EPISODES,
        **stage02,
        "stage01_reference": {
            "saturation_rate": stage01.get("saturation_rate"),
            "bank_delta_mean": stage01.get("bank_delta_mean"),
            "unsafe_penalty_frequency": stage01.get("unsafe_penalty_frequency"),
            "action_mean": stage01.get("action_mean"),
        },
        "stage01_vs_stage02": stage01_vs_stage02,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    actions_arr = np.array([summary["action_mean"]])
    ACTION_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = ["bank", "pitch", "speed"]
    for i, ax in enumerate(axes):
        s01 = stage01.get("action_mean", [0, 0, 0])[i] if stage01 else 0
        s02 = summary["action_mean"][i]
        ax.bar(["stage01", "stage02"], [s01, s02])
        ax.set_title(labels[i])
    fig.suptitle("F-16 Nav RL Stage02 Action Mean (vs Stage01)")
    fig.tight_layout()
    fig.savefig(ACTION_PLOT, dpi=120)
    plt.close(fig)

    if stage02.get("reward_terms"):
        keys = list(stage02["reward_terms"].keys())
        means = [stage02["reward_terms"][k]["mean"] for k in keys]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(keys, means)
        ax.set_title("F-16 Nav RL Stage02 Reward Terms (mean)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(REWARD_PLOT, dpi=120)
        plt.close(fig)

    print("=== F-16 Nav RL Stage02 Reward/Action Diagnosis ===")
    print(f"Saturation: {stage02['saturation_rate']:.3f} (delta vs s01: {stage01_vs_stage02['saturation_rate_delta']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
