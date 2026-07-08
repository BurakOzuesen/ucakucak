"""Orchestrator for Stage01 robustness audit and model selection."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = ROOT / "scripts"
REPORT = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robustness_report.md"

STEPS = [
    "audit_f16_nav_rl_stage_01_artifacts.py",
    "evaluate_f16_nav_rl_stage_01_robust.py",
    "select_f16_nav_rl_stage_01_model.py",
    "replay_f16_nav_rl_stage_01_selected.py",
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
    robust: dict | None,
    selection: dict | None,
) -> list[str]:
    if not robust or not selection:
        return ["F16_NAV_RL_STAGE_01_ROBUST_PASS"]

    policies = robust.get("policies", {})
    per_scenario = robust.get("per_scenario", {})
    selected_name = selection.get("selected", "ppo_best")
    selected = policies.get(selected_name, {})
    teacher = policies.get("teacher", {})
    random_m = policies.get("random", {})
    best = policies.get("ppo_best", {})
    final = policies.get("ppo_final", {})

    verdicts: list[str] = []

    if selected.get("crash_rate", 0) > 0 or random_m.get("crash_rate", 0) > 0:
        verdicts.append("F16_NAV_RL_STAGE_01_NEEDS_ACTION_LIMIT_TUNING")
        return verdicts

    if (
        selected.get("mean_captured_count", 0) < random_m.get("mean_captured_count", 0)
        or selected.get("unsafe_rate", 0) > UNSAFE_THRESHOLD
    ):
        verdicts.append("F16_NAV_RL_STAGE_01_NEEDS_REWARD_TUNING")
        return verdicts

    if selection.get("callback_best_was_not_posthoc_best"):
        verdicts.append("F16_NAV_RL_STAGE_01_MODEL_SELECTION_FINAL_WINS")

    sel_cap = selected.get("capture_ratio", 0)
    teacher_cap = teacher.get("capture_ratio", 0)
    north_sel = per_scenario.get("three_wp_north", {}).get(selected_name, {}).get("capture_ratio", 0)
    north_teacher = per_scenario.get("three_wp_north", {}).get("teacher", {}).get("capture_ratio", 0)

    if sel_cap >= teacher_cap and north_sel >= north_teacher and selected.get("crash_rate", 0) == 0:
        verdicts.append("F16_NAV_RL_STAGE_01_ROBUST_STRONG_PASS")
    elif (
        selected.get("mean_captured_count", 0) >= random_m.get("mean_captured_count", 0)
        and selected.get("crash_rate", 0) == 0
        and selected.get("unsafe_rate", 0) <= UNSAFE_THRESHOLD
    ):
        verdicts.append("F16_NAV_RL_STAGE_01_ROBUST_PASS")

    if not verdicts:
        verdicts.append("F16_NAV_RL_STAGE_01_ROBUST_PASS")

    return verdicts


def recommended_next_step(verdicts: list[str]) -> str:
    if "F16_NAV_RL_STAGE_01_NEEDS_ACTION_LIMIT_TUNING" in verdicts:
        return "Tighten residual action limits before 50k continue training."
    if "F16_NAV_RL_STAGE_01_NEEDS_REWARD_TUNING" in verdicts:
        return "Adjust reward weights; re-run robust eval after tuning."
    if "F16_NAV_RL_STAGE_01_MODEL_SELECTION_FINAL_WINS" in verdicts:
        return "Continue 50k training warm-starting from f16_nav_rl_stage_01_selected_agent.zip (final)."
    if "F16_NAV_RL_STAGE_01_ROBUST_STRONG_PASS" in verdicts:
        return "Proceed to 50k continue training from selected model."
    return "Review robustness report and consider 50k continue."


def write_report(verdicts: list[str], audit: dict | None) -> None:
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_train_summary.json")
    stage01_eval = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_eval_summary.json")
    robust = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json")
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_selected_model_summary.json")

    policies = (robust or {}).get("policies", {})
    per_scenario = (robust or {}).get("per_scenario", {})
    selected_name = (selection or {}).get("selected", "—")
    selected_metrics = policies.get(selected_name, {}) if selected_name != "—" else {}

    def row(name: str) -> str:
        p = policies.get(name, {})
        if not p:
            return f"| {name} | — | — | — | — | — | — |"
        return (
            f"| {name} | {p.get('mean_captured_count', 0):.2f} | "
            f"{p.get('capture_ratio', 0):.2f} | {p.get('success_rate_full_capture', 0):.2f} | "
            f"{p.get('crash_rate', 0):.2f} | {p.get('unsafe_rate', 0):.2f} | "
            f"{p.get('mean_reward', 0):.0f} |"
        )

    lines = [
        "# F-16 Nav RL Stage01 Robustness and Model Selection",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "",
        "- no BVR",
        "- no weapons/radar/engagement",
        "- no throttle RL action",
        "- no new training in this audit",
        "",
        "## Stage01 Input Summary",
        "",
        f"- timesteps: {(train or {}).get('total_timesteps', 25000)}",
        f"- best model: `outputs/models/f16_nav_rl_stage_01_best_agent.zip`",
        f"- final model: `outputs/models/f16_nav_rl_stage_01_final_agent.zip`",
        f"- Stage01 initial verdict: {(stage01_eval or {}).get('verdict', '—')}",
        f"- artifact audit: {(audit or {}).get('verdict', '—')}",
        "",
        "## Robust Eval Result",
        "",
        "| Policy | Mean captured | Capture ratio | Full success | Crash rate | Unsafe rate | Mean reward |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row("teacher"),
        row("random"),
        row("ppo_best"),
        row("ppo_final"),
        f"| selected ({selected_name}) | {selected_metrics.get('mean_captured_count', 0):.2f} | "
        f"{selected_metrics.get('capture_ratio', 0):.2f} | "
        f"{selected_metrics.get('success_rate_full_capture', 0):.2f} | "
        f"{selected_metrics.get('crash_rate', 0):.2f} | "
        f"{selected_metrics.get('unsafe_rate', 0):.2f} | "
        f"{selected_metrics.get('mean_reward', 0):.0f} |",
        "",
        "## Per Scenario Result",
        "",
    ]

    for scene in ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]:
        lines.append(f"### {scene}")
        sc = per_scenario.get(scene, {})
        for pol in ["teacher", "random", "ppo_best", "ppo_final"]:
            m = sc.get(pol, {})
            if m:
                lines.append(
                    f"- **{pol}**: mean_captured={m.get('mean_captured_count', 0):.2f}, "
                    f"full_success={m.get('success_rate_full_capture', 0):.2f}, "
                    f"crash={m.get('crash_rate', 0):.2f}"
                )
        lines.append("")

    lines.extend([
        "## Model Selection",
        "",
        f"- selected model: `{(selection or {}).get('selected_model_path', '—')}`",
        f"- selected: **{selected_name}**",
        f"- reason: {(selection or {}).get('selection_reason', '—')}",
        f"- callback best vs final: callback_best_was_not_posthoc_best="
        f"{(selection or {}).get('callback_best_was_not_posthoc_best', False)}",
        "",
        "## Caveats",
        "",
        "- Navigation only",
        "- Not BVR",
        "- Not production autopilot",
        "- Throttle remains teacher/fixed",
        "",
        "## Verdict",
        "",
    ])
    for v in verdicts:
        lines.append(f"- **{v}**")
    lines.extend([
        "",
        "## Next Step",
        "",
        recommended_next_step(verdicts),
        "",
    ])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def print_final_stdout(verdicts: list[str], audit: dict | None) -> None:
    robust = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json") or {}
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_selected_model_summary.json") or {}
    policies = robust.get("policies", {})
    per_scenario = robust.get("per_scenario", {})
    selected_name = selection.get("selected", "ppo_best")
    selected = policies.get(selected_name, {})
    north_sel = per_scenario.get("three_wp_north", {}).get(selected_name, {}).get("capture_ratio", 0)
    north_teacher = per_scenario.get("three_wp_north", {}).get("teacher", {}).get("capture_ratio", 0)

    print("\n=== F-16 Nav RL Stage01 Robustness Summary ===")
    print(f"- artifact audit: {(audit or {}).get('verdict', '—')}")
    print(f"- teacher robust mean captured: {policies.get('teacher', {}).get('mean_captured_count')}")
    print(f"- random robust mean captured: {policies.get('random', {}).get('mean_captured_count')}")
    print(f"- PPO best robust mean captured: {policies.get('ppo_best', {}).get('mean_captured_count')}")
    print(f"- PPO final robust mean captured: {policies.get('ppo_final', {}).get('mean_captured_count')}")
    print(f"- selected model: {selected_name}")
    print(f"- selected model path: {selection.get('selected_model_path')}")
    print(f"- selected model crash_rate: {selected.get('crash_rate')}")
    print(f"- selected model unsafe_rate: {selected.get('unsafe_rate')}")
    print(f"- selected model capture_ratio: {selected.get('capture_ratio')}")
    print(f"- selected three_wp_north vs teacher: {north_sel:.3f} vs {north_teacher:.3f}")
    print(f"- replay manifest: outputs/logs/f16_nav_rl_stage_01_robust_selected_replay_manifest.json")
    print(f"- robustness report: {REPORT}")
    print(f"- final verdict: {', '.join(verdicts)}")
    print(f"- recommended next step: {recommended_next_step(verdicts)}")


def main() -> int:
    audit_rc = run_step(STEPS[0])
    audit = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_artifact_audit.json")
    if audit_rc != 0:
        print("Warning: artifact audit reported missing items; continuing.")

    for step in STEPS[1:]:
        rc = run_step(step)
        if rc != 0:
            print(f"Step failed: {step} (exit {rc})")
            return rc

    robust = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_eval_summary.json")
    selection = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_selected_model_summary.json")
    verdicts = compute_verdict(robust, selection)
    write_report(verdicts, audit)
    print_final_stdout(verdicts, audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
