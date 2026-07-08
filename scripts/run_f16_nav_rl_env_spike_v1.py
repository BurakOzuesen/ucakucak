"""Orchestrator for F-16 Nav RL Env Spike V1."""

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
REPORT = ROOT / "outputs" / "logs" / "f16_nav_rl_env_spike_report.md"

STEPS = [
    "check_f16_nav_rl_env.py",
    "evaluate_f16_nav_rl_teacher_baseline.py",
    "evaluate_f16_nav_rl_random_residual.py",
]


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


def compute_verdict(env_check: dict | None, teacher: dict | None, random_res: dict | None, ppo: dict | None) -> str:
    if not env_check or env_check.get("verdict") != "PASS":
        return "F16_NAV_RL_ENV_BLOCKED"
    if random_res and random_res.get("needs_action_limit_tuning"):
        return "F16_NAV_RL_NEEDS_ACTION_LIMIT_TUNING"
    if teacher and not teacher.get("pass", teacher.get("crash_rate", 1) == 0):
        return "F16_NAV_RL_ENV_BLOCKED"
    if ppo and ppo.get("verdict") == "F16_NAV_RL_SMOKE_PPO_PASS":
        return "F16_NAV_RL_SMOKE_PPO_PASS"
    if random_res:
        rw = random_res.get("reward_std", 0)
        if rw > 1e6 or not all(map(lambda x: x == x, [random_res.get("reward_mean", 0)])):
            return "F16_NAV_RL_NEEDS_REWARD_TUNING"
    return "F16_NAV_RL_ENV_PASS"


def write_report(verdict: str, ppo_ran: bool) -> None:
    env_check = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_env_check_summary.json")
    teacher = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_teacher_baseline_summary.json")
    random_res = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_random_residual_summary.json")
    ppo_eval = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_ppo_eval_summary.json")

    lines = [
        "# F-16 Nav RL Env Spike V1",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "",
        "- no BVR",
        "- no weapons",
        "- no radar/engagement logic",
        "- no full PPO campaign",
        "- only nav RL environment smoke",
        "",
        "## Inputs",
        "",
        "- V2 north recovery config (`configs/f16_nav_rl_stage_00_env_spike.yaml`)",
        "- throttle caveat: `F16_THROTTLE_PROPERTY_FOUND_BUT_THRUST_UNREADABLE` — throttle RL action excluded",
        "",
        "## Env Design",
        "",
        "- **Observation:** 16-dim normalized (alt, speed, roll, pitch, heading sin/cos, heading error sin/cos, dist, bearing sin/cos, wp index, captured, teacher targets)",
        "- **Action:** 3-dim residual Box[-1,1] → delta bank/pitch/speed",
        "- **Reward:** capture bonus + progress - distance/roll/alt/speed penalties - unsafe penalty",
        "- **Safety:** min alt 3000 ft, min speed 180 kts, max roll 75 deg",
        "- **Termination:** unsafe, captured_all, horizon",
        "",
        "## Results",
        "",
        f"- Env checker: {env_check.get('verdict') if env_check else 'n/a'}",
        f"- Observation shape: {env_check.get('observation_shape') if env_check else 'n/a'}",
        f"- Action shape: {env_check.get('action_shape') if env_check else 'n/a'}",
        "",
        "### Teacher Baseline (zero residual)",
        "",
    ]
    if teacher:
        for scene, stats in teacher.get("scene_means", {}).items():
            lines.append(f"- {scene}: mean captured {stats.get('mean_captured', 0):.2f}, crash rate {stats.get('crash_rate', 0):.2f}")
        lines.append(f"- Overall crash rate: {teacher.get('crash_rate', 'n/a')}")

    lines.extend(["", "### Random Residual", ""])
    if random_res:
        lines.append(f"- Mean captured: {random_res.get('mean_captured_count')}")
        lines.append(f"- Crash rate: {random_res.get('crash_rate')}")
        lines.append(f"- Unsafe rate: {random_res.get('unsafe_rate')}")

    lines.extend(["", "### PPO Smoke", ""])
    if ppo_ran and ppo_eval:
        lines.append(f"- Ran: yes")
        lines.append(f"- Eval verdict: {ppo_eval.get('verdict')}")
        lines.append(f"- Mean captured: {ppo_eval.get('mean_captured')}")
    else:
        lines.append("- Ran: no (use --with-ppo-smoke to enable)")

    lines.extend([
        "",
        "## Verdict",
        "",
        f"`{verdict}`",
        "",
        "## Recommended Next Step",
        "",
    ])
    if verdict == "F16_NAV_RL_SMOKE_PPO_PASS":
        lines.append("- Run stage_01 short PPO campaign with fixed scenarios and reward tuning.")
    elif verdict == "F16_NAV_RL_NEEDS_ACTION_LIMIT_TUNING":
        lines.append("- Reduce delta_bank_deg / delta_pitch_deg in config; re-run random residual.")
    elif verdict == "F16_NAV_RL_ENV_PASS":
        lines.append("- Proceed to stage_01 PPO smoke or reward shaping experiments.")
    else:
        lines.append("- Fix env blocker (checker, NaN, or teacher baseline crash) before RL training.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_final_report(verdict: str, ppo_ran: bool) -> None:
    env_check = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_env_check_summary.json")
    teacher = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_teacher_baseline_summary.json")
    random_res = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_random_residual_summary.json")
    ppo_eval = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_ppo_eval_summary.json")

    print(f"\n{'='*60}")
    print("- env checker:", env_check.get("verdict") if env_check else "n/a")
    print("- observation shape:", env_check.get("observation_shape") if env_check else "n/a")
    print("- action shape:", env_check.get("action_shape") if env_check else "n/a")
    print("- teacher baseline result:", teacher.get("scene_means") if teacher else "n/a")
    print("- random residual result:", {
        "mean_captured": random_res.get("mean_captured_count") if random_res else None,
        "crash_rate": random_res.get("crash_rate") if random_res else None,
    })
    print("- PPO smoke run yes/no:", "yes" if ppo_ran else "no")
    print("- PPO smoke result:", ppo_eval.get("verdict") if ppo_eval else "n/a")
    model = ROOT / "outputs" / "models" / "f16_nav_rl_smoke_ppo_agent.zip"
    print("- model path if any:", str(model) if model.exists() else "none")
    print("- report path:", REPORT)
    print("- final verdict:", verdict)
    if verdict == "F16_NAV_RL_SMOKE_PPO_PASS":
        print("- recommended next step: stage_01 short PPO campaign")
    elif verdict == "F16_NAV_RL_ENV_PASS":
        print("- recommended next step: optional PPO smoke or reward tuning")
    else:
        print("- recommended next step: address blocker per report")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-ppo-smoke", action="store_true")
    args = parser.parse_args()

    rc = 0
    for step in STEPS:
        if run_step(step) != 0:
            rc = 1

    env_check = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_env_check_summary.json")
    teacher = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_teacher_baseline_summary.json")
    random_res = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_random_residual_summary.json")

    ppo_ran = False
    ppo_eval = None
    gates_ok = (
        env_check and env_check.get("verdict") == "PASS"
        and teacher and teacher.get("crash_rate", 1) == 0
        and random_res is not None
    )
    if args.with_ppo_smoke and gates_ok:
        ppo_ran = True
        if run_step("train_f16_nav_rl_smoke_ppo.py") != 0:
            rc = 1
        if run_step("evaluate_f16_nav_rl_smoke_ppo.py") != 0:
            rc = 1
        ppo_eval = _load_json(ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_ppo_eval_summary.json")

    verdict = compute_verdict(env_check, teacher, random_res, ppo_eval)
    write_report(verdict, ppo_ran)
    print_final_report(verdict, ppo_ran)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
