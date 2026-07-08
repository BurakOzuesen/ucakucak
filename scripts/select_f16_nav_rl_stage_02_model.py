"""Select Stage02 model from stage01 selected, stage02 best, stage02 final."""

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

from f16_nav_rl_config import DEFAULT_STAGE02_CONFIG, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

EVAL_SUMMARY = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_eval_summary.json"
STAGE01_SELECTED = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_selected_agent.zip"
STAGE02_BEST = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_best_agent.zip"
STAGE02_FINAL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_final_agent.zip"
SELECTED_OUT = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_selected_agent.zip"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_selected_model_summary.json"

UNSAFE_THRESHOLD = 0.05
MODEL_PATHS = {
    "stage01_selected": STAGE01_SELECTED,
    "stage02_best": STAGE02_BEST,
    "stage02_final": STAGE02_FINAL,
}


def probe_saturation(model_path: Path, cfg: dict[str, Any]) -> float:
    model = PPO.load(str(model_path))
    env = F16NavRLEnv(config_dict=cfg)
    saturated = 0
    total_steps = 0
    try:
        for ep in range(20):
            obs, _ = env.reset(seed=ep + 8000)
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
    baseline: dict[str, Any],
) -> tuple[str, list[str], bool]:
    candidates = ["stage01_selected", "stage02_best", "stage02_final"]
    eligible = [c for c in candidates if c in policies and policies[c].get("crash_rate", 1.0) == 0.0]
    if not eligible:
        raise RuntimeError("No crash-free candidate")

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

    winner = sorted(pool, key=sort_key)[0]
    baseline_cap = baseline.get("mean_captured_count", 1.5)
    winner_cap = policies[winner].get("mean_captured_count", 0)

    stage02_pool = [c for c in ["stage02_best", "stage02_final"] if c in pool]
    best_stage02 = max(
        stage02_pool,
        key=lambda c: policies[c].get("mean_captured_count", 0),
        default=None,
    )
    improved = best_stage02 is not None and policies[best_stage02].get("mean_captured_count", 0) > baseline_cap

    if winner == "stage01_selected" and not improved:
        tie_breakers.append("no_stage02_improvement_keep_stage01")
    if winner in ("stage02_best", "stage02_final") and improved:
        tie_breakers.append("stage02_improved_over_stage01")

    return winner, tie_breakers, improved


def main() -> int:
    if not EVAL_SUMMARY.exists():
        print(f"Missing eval summary: {EVAL_SUMMARY}")
        return 1

    with EVAL_SUMMARY.open(encoding="utf-8") as handle:
        eval_data = json.load(handle)

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE02_CONFIG)
    policies = eval_data.get("policies", {})
    per_scenario = eval_data.get("per_scenario", {})
    baseline = eval_data.get("stage01_baseline", {})

    saturation = {name: probe_saturation(path, cfg) for name, path in MODEL_PATHS.items() if path.exists()}

    winner, tie_breakers, improved = select_candidate(policies, per_scenario, saturation, baseline)
    source = MODEL_PATHS[winner]
    SELECTED_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, SELECTED_OUT)

    s01_cap = policies.get("stage01_selected", {}).get("mean_captured_count", 0)
    winner_cap = policies.get(winner, {}).get("mean_captured_count", 0)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selected": winner,
        "source_path": str(source),
        "selected_model_path": str(SELECTED_OUT),
        "selection_reason": "crash-free max mean_captured; tie-break: three_wp_north, distance, saturation",
        "tie_breakers_used": tie_breakers,
        "improved_over_stage01": improved and winner != "stage01_selected",
        "kept_stage01_no_improvement": winner == "stage01_selected" and not improved,
        "verdict_hint": "NO_IMPROVEMENT_KEEP_STAGE01" if winner == "stage01_selected" and not improved else None,
        "stage01_baseline": baseline,
        "saturation_rate": saturation,
        "candidates": {k: policies.get(k, {}) for k in MODEL_PATHS},
        "stage01_vs_winner": {
            "stage01_mean_captured": s01_cap,
            "winner_mean_captured": winner_cap,
            "delta": winner_cap - s01_cap,
        },
    }

    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== F-16 Nav RL Stage02 Model Selection ===")
    print(f"Selected: {winner}")
    print(f"Improved over stage01: {summary['improved_over_stage01']}")
    if summary["kept_stage01_no_improvement"]:
        print("Note: stage02 did not beat stage01; keeping stage01 selected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
