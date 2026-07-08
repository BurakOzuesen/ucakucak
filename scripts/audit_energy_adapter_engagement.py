"""Adapter engagement audit for energy-aware teacher (TASK-RL-ENERGY-AWARE-HARD-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import get_randomized_stage_curriculum, make_randomized_stage_env  # noqa: E402
from rl_benchmark_env.learnability_config import get_randomized_stage_learnability  # noqa: E402

AUDIT_CSV = OUTPUT_DIR / "logs" / "energy_adapter_engagement_audit.csv"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "energy_adapter_engagement_audit_summary.json"
PLOTS_DIR = OUTPUT_DIR / "plots"

SENTINEL_OVERRIDES = {
    "energy_aware_guidance": True,
    "hard_recovery_speed_kts": 200.0,
    "soft_recovery_speed_kts": 210.0,
    "recovery_exit_speed_kts": 220.0,
    "recovery_throttle": 1.0,
    "recovery_pitch_deg": -5.0,
    "max_bank_recovery_deg": 2.0,
    "max_bank_slow_deg": 2.0,
    "max_bank_normal_deg": 2.0,
    "altitude_hold_enabled_below_speed_kts": 999.0,
    "altitude_error_pitch_gain_slow_multiplier": 0.0,
    "heading_error_gain_slow_multiplier": 0.0,
}


def run_condition(
    condition: str,
    *,
    energy_aware: bool,
    learn_overrides: dict[str, Any] | None = None,
    seed: int = 0,
    max_steps: int = 1000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    curriculum = get_randomized_stage_curriculum("easy").with_overrides(
        n_waypoints=1,
        max_steps=max_steps,
        capture_radius_m=220.0,
        x_ranges_m=((1199.0, 1201.0),),
        y_ranges_m=((-1.0, 1.0),),
    )
    learn = get_randomized_stage_learnability("easy")
    if learn_overrides:
        learn = learn.with_overrides(**learn_overrides)
    env = make_randomized_stage_env(
        "easy",
        mode="teacher",
        curriculum=curriculum,
        learnability=learn,
        energy_aware=energy_aware and not (learn_overrides or {}).get("energy_aware_guidance"),
        diagnostic_mode=True,
    )
    zero = np.zeros(3, dtype=np.float32)
    trace: list[dict[str, Any]] = []
    reset_info: dict[str, Any] = {}
    try:
        obs, reset_info = env.reset(
            seed=seed,
            options={"fixed_waypoints": [(1200.0, 0.0)]},
        )
        step_idx = 0
        while step_idx < max_steps:
            obs, reward, terminated, truncated, info = env.step(zero)
            step_idx += 1
            row = {
                "condition": condition,
                "step": step_idx,
                "adapter_class": info.get("adapter_class"),
                "energy_aware_enabled": int(bool(info.get("energy_aware_enabled"))),
                "recovery_active": int(bool(info.get("recovery_active"))),
                "recovery_mode": info.get("recovery_mode"),
                "throttle_cmd": float(info.get("final_throttle_cmd", 0.0)),
                "elevator_cmd": float(info.get("final_elevator_cmd", 0.0)),
                "aileron_cmd": float(info.get("final_aileron_cmd", 0.0)),
                "target_pitch_deg": float(info.get("target_pitch_deg", 0.0)),
                "dynamic_max_bank_deg": float(info.get("dynamic_max_bank_deg", 0.0)),
                "pitch_deg": float(info.get("pitch_deg", 0.0)),
                "roll_deg": float(info.get("roll_deg", 0.0)),
                "speed_kts": float(info.get("speed_kts", 0.0)),
                "altitude_ft": float(info.get("altitude_ft", 0.0)),
            }
            trace.append(row)
            if terminated or truncated:
                break
    finally:
        env.close()
    return trace, reset_info


def summarize_trace(trace: list[dict[str, Any]]) -> dict[str, Any]:
    if not trace:
        return {}
    return {
        "steps": len(trace),
        "adapter_class": trace[0].get("adapter_class"),
        "recovery_active_rate": float(np.mean([r["recovery_active"] for r in trace])),
        "hard_mode_rate": float(np.mean([1 if r.get("recovery_mode") == "hard" else 0 for r in trace])),
        "mean_throttle": float(np.mean([r["throttle_cmd"] for r in trace])),
        "mean_elevator": float(np.mean([r["elevator_cmd"] for r in trace])),
        "mean_target_pitch": float(np.mean([r["target_pitch_deg"] for r in trace])),
        "mean_dynamic_bank": float(np.mean([r["dynamic_max_bank_deg"] for r in trace])),
        "mean_pitch": float(np.mean([r["pitch_deg"] for r in trace])),
        "mean_roll": float(np.mean([r["roll_deg"] for r in trace])),
        "final_speed": float(trace[-1]["speed_kts"]),
    }


def plot_results(traces: dict[str, list[dict[str, Any]]]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for cond, trace in traces.items():
        steps = [r["step"] for r in trace]
        axes[0].plot(steps, [r["throttle_cmd"] for r in trace], label=cond)
        axes[1].plot(steps, [r["elevator_cmd"] for r in trace], label=cond)
        axes[2].plot(steps, [r["target_pitch_deg"] for r in trace], label=cond)
    axes[0].set_ylabel("Throttle")
    axes[1].set_ylabel("Elevator")
    axes[2].set_ylabel("Target pitch (deg)")
    axes[2].set_xlabel("Step")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    fig.suptitle("Energy adapter engagement commands")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "energy_adapter_engagement_commands.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for cond, trace in traces.items():
        steps = [r["step"] for r in trace]
        axes[0].plot(steps, [r["speed_kts"] for r in trace], label=cond)
        axes[1].plot(steps, [r["pitch_deg"] for r in trace], label=cond)
    axes[0].set_ylabel("Speed (kts)")
    axes[1].set_ylabel("Pitch (deg)")
    axes[1].set_xlabel("Step")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    fig.suptitle("Energy adapter engagement pitch/speed")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "energy_adapter_engagement_pitch_speed.png", dpi=150)
    plt.close(fig)


def determine_verdict(
    baseline: dict[str, Any],
    normal: dict[str, Any],
    sentinel: dict[str, Any],
    reset_infos: dict[str, dict[str, Any]],
) -> str:
    if sentinel.get("adapter_class") != "EnergyAwareDemoGuidanceAdapter":
        return "NOT_ENGAGED"
    if baseline.get("adapter_class") == sentinel.get("adapter_class") and abs(
        baseline.get("mean_elevator", 0) - sentinel.get("mean_elevator", 0)
    ) < 0.01 and abs(baseline.get("mean_throttle", 0) - sentinel.get("mean_throttle", 0)) < 0.01:
        return "NOT_ENGAGED"
    sentinel_effect = (
        sentinel.get("recovery_active_rate", 0) > 0.8
        and sentinel.get("hard_mode_rate", 0) > 0.5
        and sentinel.get("mean_throttle", 0) > 0.95
        and sentinel.get("mean_dynamic_bank", 99) <= 2.5
        and sentinel.get("mean_target_pitch", 0) <= 0.0
        and abs(baseline.get("mean_elevator", 0) - sentinel.get("mean_elevator", 0)) > 0.02
    )
    if not sentinel_effect:
        if abs(baseline.get("mean_elevator", 0) - sentinel.get("mean_elevator", 0)) < 0.005:
            return "COMMANDS_OVERWRITTEN"
        return "NOT_ENGAGED"
    if not reset_infos.get("energy_aware_sentinel", {}).get("energy_aware_enabled"):
        return "NOT_ENGAGED"
    return "ENGAGED"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit energy adapter engagement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()

    traces: dict[str, list[dict[str, Any]]] = {}
    reset_infos: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for cond, energy, overrides in (
        ("baseline_demo_assisted", False, None),
        ("energy_aware_normal", True, {"energy_aware_guidance": True}),
        ("energy_aware_sentinel", False, SENTINEL_OVERRIDES),
    ):
        trace, reset_info = run_condition(
            cond,
            energy_aware=energy,
            learn_overrides=overrides,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        traces[cond] = trace
        reset_infos[cond] = reset_info
        summaries[cond] = summarize_trace(trace)

    plot_results(traces)
    all_rows = [row for trace in traces.values() for row in trace]
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    baseline = summaries["baseline_demo_assisted"]
    normal = summaries["energy_aware_normal"]
    sentinel = summaries["energy_aware_sentinel"]
    verdict = determine_verdict(baseline, normal, sentinel, reset_infos)

    summary = {
        "adapter_class_seen": {
            k: v.get("adapter_class") for k, v in summaries.items()
        },
        "energy_aware_enabled_on_reset": {
            k: bool(reset_infos[k].get("energy_aware_enabled")) for k in reset_infos
        },
        "recovery_mode_in_trace": {
            k: summaries[k].get("hard_mode_rate", 0) for k in summaries
        },
        "throttle_cmd_delta_baseline_vs_sentinel": abs(
            baseline.get("mean_throttle", 0) - sentinel.get("mean_throttle", 0)
        ),
        "elevator_cmd_delta_baseline_vs_sentinel": abs(
            baseline.get("mean_elevator", 0) - sentinel.get("mean_elevator", 0)
        ),
        "pitch_deg_delta_baseline_vs_sentinel": abs(
            baseline.get("mean_pitch", 0) - sentinel.get("mean_pitch", 0)
        ),
        "sentinel_effect_observed": verdict == "ENGAGED",
        "condition_summaries": summaries,
        "verdict": verdict,
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"=== Energy Adapter Engagement Audit ===")
    print(f"Verdict: {verdict}")
    print(f"Sentinel recovery_active_rate: {sentinel.get('recovery_active_rate', 0):.2f}")
    print(f"Elevator delta baseline vs sentinel: {summary['elevator_cmd_delta_baseline_vs_sentinel']:.4f}")
    return 0 if verdict == "ENGAGED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
