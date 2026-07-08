"""Orchestrate TASK-RL-RANDOMIZED-TEACHER-REPAIR pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import check_ppo_stage_gate, check_teacher_gate  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    eval_summary_path,
    replay_manifest_path,
    strategy_config_path,
    teacher_summary_path,
)

DIAG_SUMMARY = ROOT / "outputs" / "logs" / "teacher_guidance_diagnostic_summary.json"
FINAL_REPORT = ROOT / "outputs" / "logs" / "teacher_repair_final_report.md"


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def pick_tune_stage(diagnostic: dict) -> tuple[str, bool]:
    case = diagnostic.get("decision_case", "")
    if "Case1" in case or "northbound" in case.lower():
        return "easy_northbound", True
    if "Case4" in case:
        return "easy_northbound", True
    return "easy_northbound", "Case2" in case


def write_final_report(
    diagnostic: dict,
    tune_stage: str,
    teacher_summary: dict,
    ppo_ran: bool,
    ppo_results: dict,
) -> None:
    scene_stats = diagnostic.get("scene_stats", {})
    bearing = diagnostic.get("bearing_audit", {})
    teacher_passed = bool(teacher_summary.get("teacher_passed", False))
    teacher_metrics = teacher_summary.get("best_metrics", {})

    lines = [
        "# Teacher Repair Final Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Diagnostic Summary",
        "",
        "| Scene | Mean Captured | Crash % | Pass Rate |",
        "|---|---:|---:|---:|",
    ]
    for sid, stats in scene_stats.items():
        lines.append(
            f"| {sid} | {stats.get('mean_captured', 0):.2f} | "
            f"{100 * stats.get('crash_rate', 0):.1f} | {100 * stats.get('pass_rate', 0):.1f} |"
        )
    lines.extend(
        [
            "",
            f"**Decision case:** {diagnostic.get('decision_case', 'unknown')}",
            "",
            "## 2. Bearing Audit",
            "",
            f"- Current formula: `{bearing.get('current_formula', '')}`",
            f"- Mismatch found: **{bearing.get('mismatch_found', False)}**",
            f"- Fix applied: **{bearing.get('fix_applied', False)}**",
            "",
            "## 3. Best Teacher Stage",
            "",
            f"- Stage: `{tune_stage}`",
            f"- Mean captured: {teacher_metrics.get('mean_captured', 0):.2f}",
            f"- Crash rate: {teacher_metrics.get('crash_rate', 0):.2f}",
            f"- 3/3 rate: {teacher_metrics.get('success_rate_3of3', 0):.2f}",
            f"- Teacher gate: **{'PASS' if teacher_passed else 'FAIL'}**",
            "",
            "## 4. PPO Training",
            "",
        ]
    )
    if ppo_ran:
        lines.append(f"- PPO trained: **yes** (stage `{tune_stage}`)")
        if ppo_results:
            lines.append(f"- PPO mean captured: {ppo_results.get('ppo_mean', 0):.2f}")
            lines.append(f"- Random mean captured: {ppo_results.get('random_mean', 0):.2f}")
            lines.append(f"- Teacher mean captured: {ppo_results.get('teacher_mean', 0):.2f}")
            lines.append(f"- Replay 3/3 count: {ppo_results.get('replay_3of3', 0)}")
    else:
        reason = "teacher gate FAIL" if not teacher_passed else "skipped"
        lines.append(f"- PPO trained: **no** ({reason})")

    if teacher_passed and ppo_ran and ppo_results.get("ppo_pass"):
        verdict = "PPO_PASS"
    elif teacher_passed:
        verdict = "TEACHER_FIXED"
    elif ppo_ran:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    lines.extend(["", f"## 5. Verdict: `{verdict}`", ""])
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Final report: {FINAL_REPORT}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run teacher repair campaign")
    parser.add_argument("--skip-diagnostic", action="store_true")
    parser.add_argument("--diagnostic-seeds", type=int, default=5)
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--quick-ppo", action="store_true", default=True)
    parser.add_argument("--ppo-timesteps", type=int, default=100000)
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_diagnostic:
        rc = run_cmd(
            [
                py,
                "scripts/diagnose_randomized_teacher_guidance.py",
                "--seeds",
                str(args.diagnostic_seeds),
            ]
        )
        if rc != 0:
            return rc

    diagnostic = load_json(DIAG_SUMMARY)
    tune_stage, use_focused = pick_tune_stage(diagnostic)

    if not args.skip_tune:
        tune_cmd = [
            py,
            "scripts/tune_randomized_teacher_guidance.py",
            "--stage",
            tune_stage,
            "--seeds",
            "5",
            "--validate-seeds",
            "20",
        ]
        if use_focused:
            tune_cmd.append("--focused")
        run_cmd(tune_cmd)

    run_cmd(
        [
            py,
            "scripts/find_randomized_3wp_teacher_success.py",
            "--stage",
            tune_stage,
            "--seeds",
            "20",
        ]
    )
    teacher_summary = load_json(teacher_summary_path(tune_stage))
    teacher_passed = bool(teacher_summary.get("teacher_passed", False))

    ppo_ran = False
    ppo_results: dict = {}
    if teacher_passed:
        train_cmd = [
            py,
            "scripts/train_randomized_3wp_stage.py",
            "--stage",
            tune_stage,
            "--timesteps",
            str(args.ppo_timesteps),
        ]
        if args.quick_ppo:
            train_cmd.append("--quick")
        run_cmd(train_cmd)
        run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", tune_stage])
        run_cmd(
            [
                py,
                "scripts/generate_randomized_3wp_replays.py",
                "--stage",
                tune_stage,
                "--num-replays",
                "3",
                "--max-attempts",
                "30",
            ]
        )
        ppo_ran = True
        eval_summary = load_json(eval_summary_path(tune_stage))
        replay_manifest = load_json(replay_manifest_path(tune_stage))
        replays = replay_manifest.get("replays", [])
        n_3of3 = sum(1 for r in replays if r.get("all_captured"))
        ppo_m = eval_summary.get("ppo", {})
        rand_m = eval_summary.get("random", {})
        teach_m = eval_summary.get("teacher", {})
        ppo_results = {
            "ppo_mean": ppo_m.get("mean_captured", 0),
            "random_mean": rand_m.get("mean_captured", 0),
            "teacher_mean": teach_m.get("mean_captured", 0),
            "replay_3of3": n_3of3,
            "ppo_pass": check_ppo_stage_gate(tune_stage, ppo_m, rand_m, n_3of3),
        }
    else:
        print("\nTeacher gate FAIL — PPO training skipped per repair policy.")

    write_final_report(diagnostic, tune_stage, teacher_summary, ppo_ran, ppo_results)
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
