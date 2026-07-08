"""Select best Stage01 PPO model from robust eval results."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402

from f16_nav_rl_config import DEFAULT_STAGE01_CONFIG, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

ROBUST_SUMMARY = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json"
REWARD_ACTION_BEST = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json"
BEST_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"
FINAL_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_final_agent.zip"
SELECTED_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_selected_agent.zip"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_selected_model_summary.json"

UNSAFE_THRESHOLD = 0.05
SATURATION_PROBE_EPISODES = 20


def probe_saturation(model_path: Path, cfg: dict[str, Any]) -> float:
    model = PPO.load(str(model_path))
    env = F16NavRLEnv(config_dict=cfg)
    saturated = 0
    total_steps = 0
    try:
        for ep in range(SATURATION_PROBE_EPISODES):
            obs, _ = env.reset(seed=ep + 9000)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32).reshape(3)
                if np.any(np.abs(action) > 0.95):
                    saturated += 1
                total_steps += 1
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
    finally:
        env.close()
    return saturated / total_steps if total_steps else 0.0


def select_candidate(
    policies: dict[str, Any],
    per_scenario: dict[str, Any],
    saturation: dict[str, float],
) -> tuple[str, list[str]]:
    candidates = ["ppo_best", "ppo_final"]
    eligible = [
        c
        for c in candidates
        if c in policies and policies[c].get("crash_rate", 1.0) == 0.0
    ]
    if not eligible:
        raise RuntimeError("No crash-free PPO candidate")

    unsafe_ok = [c for c in eligible if policies[c].get("unsafe_rate", 1.0) <= UNSAFE_THRESHOLD]
    pool = unsafe_ok if unsafe_ok else eligible
    tie_breakers: list[str] = []

    def sort_key(name: str) -> tuple:
        m = policies[name]
        north = per_scenario.get("three_wp_north", {}).get(name, {})
        return (
            -m.get("mean_captured_count", 0),
            -north.get("mean_captured_count", 0),
            m.get("mean_final_distance_to_active_wp_m", 1e9),
            saturation.get(name, 1.0),
        )

    pool_sorted = sorted(pool, key=sort_key)
    winner = pool_sorted[0]

    best_cap = policies.get("ppo_best", {}).get("mean_captured_count", 0)
    final_cap = policies.get("ppo_final", {}).get("mean_captured_count", 0)
    if len(pool_sorted) > 1 and sort_key(pool_sorted[0]) == sort_key(pool_sorted[1]):
        tie_breakers.append("full_tie_on_metrics_used_saturation")
    if winner == "ppo_final" and final_cap > best_cap:
        tie_breakers.append("final_higher_mean_captured_than_best")

    north_best = per_scenario.get("three_wp_north", {}).get("ppo_best", {}).get("mean_captured_count", 0)
    north_final = per_scenario.get("three_wp_north", {}).get("ppo_final", {}).get("mean_captured_count", 0)
    if winner == "ppo_final" and north_final >= north_best:
        tie_breakers.append("three_wp_north_favored_final")

    return winner, tie_breakers


def main() -> int:
    if not ROBUST_SUMMARY.exists():
        print(f"Missing robust eval summary: {ROBUST_SUMMARY}")
        return 1

    with ROBUST_SUMMARY.open(encoding="utf-8") as handle:
        robust = json.load(handle)

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE01_CONFIG)
    policies = robust.get("policies", {})
    per_scenario = robust.get("per_scenario", {})

    saturation: dict[str, float] = {}
    if REWARD_ACTION_BEST.exists():
        with REWARD_ACTION_BEST.open(encoding="utf-8") as handle:
            diag = json.load(handle)
        saturation["ppo_best"] = float(diag.get("saturation_rate", 0.0))
    else:
        saturation["ppo_best"] = probe_saturation(BEST_MODEL, cfg)

    saturation["ppo_final"] = probe_saturation(FINAL_MODEL, cfg)

    selected, tie_breakers = select_candidate(policies, per_scenario, saturation)
    source = BEST_MODEL if selected == "ppo_best" else FINAL_MODEL
    SELECTED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, SELECTED_MODEL)

    callback_note = selected == "ppo_final" and policies.get("ppo_final", {}).get(
        "mean_captured_count", 0
    ) > policies.get("ppo_best", {}).get("mean_captured_count", 0)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selected": selected,
        "source_path": str(source),
        "selected_model_path": str(SELECTED_MODEL),
        "selection_reason": (
            "Highest mean_captured among crash-free candidates; "
            "tie-breakers: three_wp_north, final_distance, saturation"
        ),
        "tie_breakers_used": tie_breakers,
        "callback_best_was_not_posthoc_best": callback_note,
        "saturation_rate": {k: saturation[k] for k in ["ppo_best", "ppo_final"]},
        "candidates": {
            "ppo_best": policies.get("ppo_best", {}),
            "ppo_final": policies.get("ppo_final", {}),
        },
        "per_scenario_three_wp_north": {
            "ppo_best": per_scenario.get("three_wp_north", {}).get("ppo_best", {}),
            "ppo_final": per_scenario.get("three_wp_north", {}).get("ppo_final", {}),
        },
    }

    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== F-16 Nav RL Stage01 Model Selection ===")
    print(f"Selected: {selected}")
    print(f"Output: {SELECTED_MODEL}")
    if callback_note:
        print("Note: callback best model was not post-hoc best; selected model = final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
