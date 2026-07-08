"""Orchestrator for F-16 Nav RL Stage02 50k continue campaign."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = ROOT / "scripts"
REPORT = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_report.md"

STEPS = [
    "train_f16_nav_rl_stage_02_continue_ppo.py",
    "evaluate_f16_nav_rl_stage_02.py",
    "select_f16_nav_rl_stage_02_model.py",
    "replay_f16_nav_rl_stage_02_selected.py",
    "analyze_f16_nav_rl_stage_02_reward_action.py",
]

UNSAFE_THRESHOLD = 0.05


def run_step(script: str) -> int:
    print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
    return subprocess.run([str(PYTHON), str(SCRIPTS / script)], cwd=str(ROOT)).returncode


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError:
        return None


def compute_verdict(
    eval_sum: dict | None,
    selection: dict | None,
    train: dict | None,
) -> list[str]:
    if not eval_sum or not selection:
        return ["F16_NAV_RL_STAGE_02_FAIL"]

    policies = eval_sum.get("policies", {})
    per_scenario = eval_sum.get("per_scenario", {})
    selected_name = selection.get("selected", "stage01_selected")
    selected = policies.get(selected_name, {})
    random_m = policies.get("random", {})
    s01 = policies.get("stage01_selected", {})
    baseline = eval_sum.get("stage01_baseline", {})

    verdicts: list[str] = []

    if train and train.get("nan_aborts", 0) > 0:
        verdicts.append("F16_NAV_RL_STAGE_02_FAIL")
        return verdicts

    if selected.get("crash_rate", 0) > 0 or random_m.get("crash_rate", 0) > 0:
        verdicts.append("F16_NAV_RL_STAGE_02_ACTION_LIMIT_TUNING_NEEDED")
        return verdicts

    if (
        selected.get("mean_captured_count", 0) < random_m.get("mean_captured_count", 0)
        or selected.get("unsafe_rate", 0) > UNSAFE_THRESHOLD
    ):
        verdicts.append("F16_NAV_RL_STAGE_02_REWARD_TUNING_NEEDED")
        return verdicts

    if selection.get("kept_stage01_no_improvement"):
        verdicts.append("F16_NAV_RL_STAGE_02_NO_IMPROVEMENT_KEEP_STAGE01")
        return verdicts

    baseline_cap = baseline.get("mean_captured_count", s01.get("mean_captured_count", 0))
    baseline_north = baseline.get(
        "three_wp_north_mean_captured",
        per_scenario.get("three_wp_north", {}).get("stage01_selected", {}).get("mean_captured_count", 0),
    )
    sel_north = per_scenario.get("three_wp_north", {}).get(selected_name, {}).get("mean_captured_count", 0)

    if (
        selected.get("mean_captured_count", 0) > baseline_cap
        and sel_north >= baseline_north
        and selected.get("crash_rate", 0) == 0
    ):
        verdicts.append("F16_NAV_RL_STAGE_02_STRONG_PASS")
    elif selected.get("mean_captured_count", 0) >= baseline_cap and selected.get("crash_rate", 0) == 0:
        verdicts.append("F16_NAV_RL_STAGE_02_PASS")

    if not verdicts:
        verdicts.append("F16_NAV_RL_STAGE_02_PASS")

    return verdicts


def recommended_next_step(verdicts: list[str]) -> str:
    if "F16_NAV_RL_STAGE_02_NO_IMPROVEMENT_KEEP_STAGE01" in verdicts:
        return "Keep stage01 selected; tune reward or scenario weights before longer training."
    if "F16_NAV_RL_STAGE_02_REWARD_TUNING_NEEDED" in verdicts:
        return "Adjust reward weights; re-evaluate before further training."
    if "F16_NAV_RL_STAGE_02_STRONG_PASS" in verdicts:
        return "Consider 100k+ production pilot from stage02 selected model."
    if "F16_NAV_RL_STAGE_02_PASS" in verdicts:
        return "Optional longer continue or north-focused reward tuning."
    return "Review stage02 report."


def write_report(verdicts: list[str]) -> None:
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_train_summary.json")
    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_eval_summary.json")
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_selected_model_summary.json")
    diag = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_reward_action_analysis.json")

    policies = (eval_sum or {}).get("policies", {})
    per_scenario = (eval_sum or {}).get("per_scenario", {})
    selected_name = (selection or {}).get("selected", "—")
    selected_metrics = policies.get(selected_name, {}) if selected_name != "—" else {}

    def row(name: str) -> str:
        p = policies.get(name, {})
        if not p:
            return f"| {name} | — | — | — | — | — | — |"
        return (
            f"| {name} | {p.get('mean_captured_count', 0):.2f} | "
            f"{p.get('capture_ratio', 0):.2f} | {p.get('full_success_rate', 0):.2f} | "
            f"{p.get('crash_rate', 0):.2f} | {p.get('unsafe_rate', 0):.2f} | "
            f"{p.get('mean_reward', 0):.0f} |"
        )

    lines = [
        "# F-16 Nav RL Stage02 50k Continue",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "",
        "- navigation only",
        "- no BVR",
        "- no weapons/radar/engagement",
        "- no throttle RL action",
        "- continue training from Stage01 selected",
        "",
        "## Inputs",
        "",
        f"- warm-start: `{(train or {}).get('warm_start_model_path', '—')}`",
        f"- Stage01 robust baseline mean captured: {(eval_sum or {}).get('stage01_baseline', {}).get('mean_captured_count', '—')}",
        f"- config: `configs/f16_nav_rl_stage_02_50k_continue.yaml`",
        "",
        "## Training",
        "",
        f"- continue timesteps: {(train or {}).get('continue_timesteps', 50000)}",
        f"- total expected: {(train or {}).get('total_expected_timesteps', 75000)}",
        f"- seed: {(train or {}).get('seed', 7202)}",
        f"- nan_aborts: {(train or {}).get('nan_aborts', 0)}",
        f"- unsafe_episode_rate: {(train or {}).get('unsafe_episode_rate', 0)}",
        f"- best: `outputs/models/f16_nav_rl_stage_02_best_agent.zip`",
        f"- final: `outputs/models/f16_nav_rl_stage_02_final_agent.zip`",
        "",
        "## Evaluation",
        "",
        "| Policy | Mean captured | Capture ratio | Full success | Crash | Unsafe | Mean reward |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row("teacher"),
        row("random"),
        row("stage01_selected"),
        row("stage02_best"),
        row("stage02_final"),
        f"| selected ({selected_name}) | {selected_metrics.get('mean_captured_count', 0):.2f} | "
        f"{selected_metrics.get('capture_ratio', 0):.2f} | "
        f"{selected_metrics.get('full_success_rate', 0):.2f} | "
        f"{selected_metrics.get('crash_rate', 0):.2f} | "
        f"{selected_metrics.get('unsafe_rate', 0):.2f} | "
        f"{selected_metrics.get('mean_reward', 0):.0f} |",
        "",
        "## Per Scenario",
        "",
    ]

    for scene in ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]:
        lines.append(f"### {scene}")
        sc = per_scenario.get(scene, {})
        for pol in ["teacher", "random", "stage01_selected", "stage02_best", "stage02_final"]:
            m = sc.get(pol, {})
            if m:
                lines.append(
                    f"- **{pol}**: mean_cap={m.get('mean_captured_count', 0):.2f}, "
                    f"full_success={m.get('full_success_rate', 0):.2f}"
                )
        lines.append("")

    lines.extend([
        "## Model Selection",
        "",
        f"- selected: **{selected_name}**",
        f"- path: `{(selection or {}).get('selected_model_path', '—')}`",
        f"- improved over stage01: {(selection or {}).get('improved_over_stage01', False)}",
        f"- reason: {(selection or {}).get('selection_reason', '—')}",
        "",
        "## Reward/Action Diagnosis",
        "",
        f"- saturation_rate: {(diag or {}).get('saturation_rate', '—')}",
        f"- stage01 vs stage02 saturation delta: {(diag or {}).get('stage01_vs_stage02', {}).get('saturation_rate_delta', '—')}",
        "",
        "## Caveats",
        "",
        "- navigation only",
        "- throttle remains teacher/fixed",
        "- not production autopilot",
        "",
        "## Verdict",
        "",
    ])
    for v in verdicts:
        lines.append(f"- **{v}**")
    lines.extend(["", "## Next Step", "", recommended_next_step(verdicts), ""])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def print_final_stdout(verdicts: list[str]) -> None:
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_train_summary.json") or {}
    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_eval_summary.json") or {}
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_selected_model_summary.json") or {}
    diag = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_reward_action_analysis.json") or {}
    policies = eval_sum.get("policies", {})
    per_scenario = eval_sum.get("per_scenario", {})
    selected_name = selection.get("selected", "—")
    selected = policies.get(selected_name, {})
    s01 = policies.get("stage01_selected", {})
    north_sel = per_scenario.get("three_wp_north", {}).get(selected_name, {}).get("mean_captured_count", 0)
    delta = selection.get("stage01_vs_winner", {}).get("delta", 0)

    print("\n=== F-16 Nav RL Stage02 Campaign Summary ===")
    print(f"- training timesteps: {train.get('continue_timesteps')}")
    print(f"- warm start model: {train.get('warm_start_model_path')}")
    print(f"- stage01 selected mean captured: {s01.get('mean_captured_count')}")
    print(f"- stage02 best mean captured: {policies.get('stage02_best', {}).get('mean_captured_count')}")
    print(f"- stage02 final mean captured: {policies.get('stage02_final', {}).get('mean_captured_count')}")
    print(f"- selected model: {selected_name}")
    print(f"- selected model path: {selection.get('selected_model_path')}")
    print(f"- selected model crash_rate: {selected.get('crash_rate')}")
    print(f"- selected model unsafe_rate: {selected.get('unsafe_rate')}")
    print(f"- selected model capture_ratio: {selected.get('capture_ratio')}")
    print(f"- selected three_wp_north: {north_sel}")
    print(f"- stage02 improvement over stage01: {delta:+.2f} mean captured")
    print(
        f"- reward/action diagnosis: saturation={diag.get('saturation_rate')}, "
        f"delta_vs_s01={diag.get('stage01_vs_stage02', {}).get('saturation_rate_delta')}"
    )
    print(f"- replay manifest: outputs/logs/f16_nav_rl_stage_02_replay_manifest.json")
    print(f"- report path: {REPORT}")
    print(f"- final verdict: {', '.join(verdicts)}")
    print(f"- recommended next step: {recommended_next_step(verdicts)}")


def main() -> int:
    for step in STEPS:
        rc = run_step(step)
        if rc != 0:
            print(f"Step failed: {step} (exit {rc})")
            return rc

    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_eval_summary.json")
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_selected_model_summary.json")
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_02_train_summary.json")
    verdicts = compute_verdict(eval_sum, selection, train)
    write_report(verdicts)
    print_final_stdout(verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
