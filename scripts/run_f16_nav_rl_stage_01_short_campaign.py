"""Orchestrator for F-16 Nav RL Stage01 short PPO campaign."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = ROOT / "scripts"
REPORT = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_report.md"

STEPS = [
    "train_f16_nav_rl_stage_01_ppo.py",
    "evaluate_f16_nav_rl_stage_01.py",
    "replay_f16_nav_rl_stage_01.py",
    "analyze_f16_nav_rl_stage_01_reward_action.py",
]


def run_step(script: str, extra_args: list[str] | None = None) -> int:
    cmd = [str(PYTHON), str(SCRIPTS / script)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError:
        return None


def recommended_next_step(verdict: str) -> str:
    mapping = {
        "F16_NAV_RL_STAGE_01_STRONG_PASS": "Extend training budget (50k+) and add medium-difficulty scenarios.",
        "F16_NAV_RL_STAGE_01_PASS": "Tune reward weights for three_wp_north; optional 50k continue.",
        "F16_NAV_RL_STAGE_01_REWARD_TUNING_NEEDED": "Adjust progress/distance penalty balance; inspect reward_terms plot.",
        "F16_NAV_RL_STAGE_01_ACTION_LIMIT_TUNING_NEEDED": "Tighten residual action limits or increase unsafe_penalty.",
        "F16_NAV_RL_STAGE_01_FAIL": "Fix NaN/crash root cause before longer training.",
    }
    return mapping.get(verdict, "Review stage01 report and re-run with --timesteps 50000.")


def write_report(verdict: str) -> None:
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_train_summary.json")
    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_eval_summary.json")
    diag = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json")
    replay = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_replay_manifest.json")

    policies = (eval_sum or {}).get("policies", {})
    per_scenario = (eval_sum or {}).get("per_scenario", {})

    def row(name: str) -> str:
        p = policies.get(name, {})
        return (
            f"| {name} | {p.get('mean_captured_count', '—'):.2f} | "
            f"{p.get('capture_ratio', 0):.2f} | {p.get('success_rate_full_capture', 0):.2f} | "
            f"{p.get('crash_rate', 0):.2f} | {p.get('unsafe_rate', 0):.2f} | "
            f"{p.get('mean_reward', 0):.0f} |"
            if p
            else f"| {name} | — | — | — | — | — | — |"
        )

    lines = [
        "# F-16 Nav RL Stage01 Short PPO Campaign",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "",
        "- no BVR",
        "- no weapons/radar/engagement logic",
        "- no throttle RL action",
        "- short PPO campaign only",
        "",
        "## Inputs",
        "",
        "- Stage00 env spike result (`F16_NAV_RL_SMOKE_PPO_PASS`)",
        "- V2 north recovery config (`configs/f16_nav_rl_stage_01_short_ppo.yaml`)",
        "- throttle caveat: thrust unreadable — throttle teacher-only",
        "",
        "## Training",
        "",
        f"- timesteps: {(train or {}).get('total_timesteps', '—')}",
        f"- seed: {(train or {}).get('seed', '—')}",
        f"- eval_freq: {(train or {}).get('eval_freq', '—')}",
        f"- nan_aborts: {(train or {}).get('nan_aborts', '—')}",
        f"- best model: `{(train or {}).get('best_model_path', 'outputs/models/f16_nav_rl_stage_01_best_agent.zip')}`",
        f"- final model: `{(train or {}).get('final_model_path', 'outputs/models/f16_nav_rl_stage_01_final_agent.zip')}`",
        "",
        "## Evaluation",
        "",
        "| Policy | Mean captured | Capture ratio | Success full | Crash rate | Unsafe rate | Mean reward |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row("teacher"),
        row("random"),
        row("ppo_best"),
        row("ppo_final"),
        "",
        "## Per Scenario Result",
        "",
    ]

    for scene in ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]:
        sc = per_scenario.get(scene, {})
        lines.append(f"### {scene}")
        for pol in ["teacher", "random", "ppo_best", "ppo_final"]:
            m = sc.get(pol, {})
            if m:
                lines.append(
                    f"- **{pol}**: capture_ratio={m.get('capture_ratio', 0):.2f}, "
                    f"crash_rate={m.get('crash_rate', 0):.2f}"
                )
        lines.append("")

    lines.extend([
        "## Reward/Action Diagnosis",
        "",
        f"- saturation_rate: {(diag or {}).get('saturation_rate', '—')}",
        f"- bank_delta_mean: {(diag or {}).get('bank_delta_mean', '—')}",
        f"- unsafe_penalty_frequency: {(diag or {}).get('unsafe_penalty_frequency', '—')}",
        "- analysis: `outputs/logs/f16_nav_rl_stage_01_reward_action_analysis.json`",
        "",
        "## Caveats",
        "",
        "- This is nav RL only.",
        "- Not BVR.",
        "- Not production autopilot.",
        "- Throttle remains teacher/fixed due to thrust unreadable caveat.",
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        "## Next Step",
        "",
        recommended_next_step(verdict),
        "",
    ])

    if replay:
        lines.extend(["## Replay", "", f"Manifest: `outputs/logs/f16_nav_rl_stage_01_replay_manifest.json`", ""])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def print_final_stdout(verdict: str) -> None:
    train = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_train_summary.json") or {}
    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_eval_summary.json") or {}
    diag = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json") or {}
    policies = eval_sum.get("policies", {})
    per_scenario = eval_sum.get("per_scenario", {})
    ppo_best = policies.get("ppo_best", {})
    three_north_ppo = per_scenario.get("three_wp_north", {}).get("ppo_best", {}).get("capture_ratio", 0)
    three_north_teacher = per_scenario.get("three_wp_north", {}).get("teacher", {}).get("capture_ratio", 0)

    print("\n=== F-16 Nav RL Stage01 Campaign Summary ===")
    print(f"- training timesteps: {train.get('total_timesteps')}")
    print(f"- best model path: {train.get('best_model_path')}")
    print(f"- final model path: {train.get('final_model_path')}")
    print(f"- teacher mean captured: {policies.get('teacher', {}).get('mean_captured_count')}")
    print(f"- random residual mean captured: {policies.get('random', {}).get('mean_captured_count')}")
    print(f"- PPO best mean captured: {ppo_best.get('mean_captured_count')}")
    print(f"- PPO final mean captured: {policies.get('ppo_final', {}).get('mean_captured_count')}")
    print(f"- PPO best crash_rate: {ppo_best.get('crash_rate')}")
    print(f"- PPO best unsafe_rate: {ppo_best.get('unsafe_rate')}")
    print(f"- PPO best capture_ratio: {ppo_best.get('capture_ratio')}")
    print(f"- three_wp_north PPO vs teacher: {three_north_ppo:.3f} vs {three_north_teacher:.3f}")
    print(
        f"- reward/action diagnosis: saturation={diag.get('saturation_rate')}, "
        f"unsafe_penalty_freq={diag.get('unsafe_penalty_frequency')}"
    )
    print(f"- replay paths: outputs/logs/f16_nav_rl_stage_01_replay_manifest.json")
    print(f"- report path: {REPORT}")
    print(f"- final verdict: {verdict}")
    print(f"- recommended next step: {recommended_next_step(verdict)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()

    train_args = []
    if args.timesteps:
        train_args = ["--timesteps", str(args.timesteps)]

    for i, step in enumerate(STEPS):
        extra = train_args if i == 0 else None
        rc = run_step(step, extra)
        if rc != 0:
            print(f"Step failed: {step} (exit {rc})")
            return rc

    eval_sum = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_eval_summary.json")
    verdict = (eval_sum or {}).get("verdict", "F16_NAV_RL_STAGE_01_FAIL")
    write_report(verdict)
    print_final_stdout(verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
