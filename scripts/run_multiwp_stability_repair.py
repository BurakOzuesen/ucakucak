"""Orchestrate TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR pipeline."""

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

from demo_env_utils import check_ppo_stage_gate, check_teacher_gate, load_stage_strategy_config  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    eval_summary_path,
    replay_manifest_path,
    strategy_config_path,
    teacher_summary_path,
)

FORENSIC_JSON = ROOT / "outputs" / "logs" / "multiwp_capture_to_crash_summary.json"
STABILITY_DIAG_JSON = ROOT / "outputs" / "logs" / "teacher_stability_diagnostic_summary.json"
BEST_CONFIG_JSON = ROOT / "outputs" / "logs" / "multiwp_teacher_stability_best_config.json"
FINAL_REPORT = ROOT / "outputs" / "logs" / "multiwp_teacher_stability_repair_report.md"


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_report(
    forensic: dict,
    stability: dict,
    best_config: dict,
    teacher_before: dict,
    teacher_after_nb: dict,
    teacher_after_easy: dict,
    ppo_ran: bool,
    ppo_results: dict,
) -> None:
    stab = forensic.get("wp1_capture_stable_at_capture", {})
    answers = forensic.get("answers", {})
    teacher_passed = bool(
        teacher_after_nb.get("teacher_passed", False) or teacher_after_easy.get("teacher_passed", False)
    )
    best_stage = "easy_northbound" if teacher_after_nb.get("teacher_passed") else (
        "easy" if teacher_after_easy.get("teacher_passed") else "easy_northbound"
    )
    best_metrics = teacher_after_nb.get("best_metrics", {}) if best_stage == "easy_northbound" else teacher_after_easy.get("best_metrics", {})

    if teacher_passed and ppo_ran and ppo_results.get("ppo_pass"):
        verdict = "PPO_PASS"
    elif teacher_passed and ppo_ran:
        verdict = "PPO_READY"
    elif teacher_passed:
        verdict = "TEACHER_STABILITY_FIXED"
    elif ppo_ran:
        verdict = "FAIL"
    else:
        verdict = "TEACHER_STABILITY_FAIL"

    lines = [
        "# Multi-WP Teacher Stability Repair Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Capture-to-crash root cause",
        "",
        f"- Primary crash cause: **{forensic.get('primary_crash_cause', 'unknown')}**",
        f"- Crash rate after WP1: {100 * forensic.get('crash_rate_after_wp1', 0):.1f}%",
        f"- Mean steps capture→crash: {forensic.get('mean_steps_capture_to_crash', -1)}",
        "",
        "## 2. Hidden instability tests",
        "",
    ]
    for sid, stats in stability.get("scene_stats", {}).items():
        lines.append(f"- `{sid}`: pass={stats.get('pass_rate', 0):.2f}, crash={stats.get('crash_rate', 0):.2f}")
    lines.extend(
        [
            "",
            "## 3. Best stability config",
            "",
            f"```json\n{json.dumps(best_config.get('best_overrides', {}), indent=2)}\n```",
            "",
            "## 4. Teacher gate before/after",
            "",
            f"- Before (baseline): mean={teacher_before.get('mean_captured', 'n/a')}, crash={teacher_before.get('crash_rate', 'n/a')}",
            f"- After easy_northbound: {teacher_after_nb.get('best_metrics', {})}",
            f"- After easy: {teacher_after_easy.get('best_metrics', {})}",
            "",
            "## 5. PPO",
            "",
        ]
    )
    if ppo_ran:
        lines.append(f"- Trained: **yes** ({best_stage})")
        lines.append(f"- PPO mean: {ppo_results.get('ppo_mean', 0):.2f}")
        lines.append(f"- 3/3 replays: {ppo_results.get('replay_3of3', 0)}")
    else:
        lines.append(f"- Trained: **no** ({'teacher FAIL' if not teacher_passed else 'skipped'})")
    lines.extend(["", f"## 6. Verdict: `{verdict}`", ""])

    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {FINAL_REPORT}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-WP teacher stability repair")
    parser.add_argument("--skip-forensic", action="store_true")
    parser.add_argument("--skip-stability-diag", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--quick-sweep", action="store_true", help="Smaller grid via reduced seeds only")
    parser.add_argument("--ppo-timesteps", type=int, default=100000)
    args = parser.parse_args()

    py = sys.executable
    teacher_before = {"mean_captured": 1.1, "crash_rate": 1.0}

    if not args.skip_forensic:
        run_cmd([py, "scripts/analyze_multiwp_capture_to_crash.py"])
    if not args.skip_stability_diag:
        run_cmd([py, "scripts/diagnose_teacher_stability.py", "--seeds", "5"])

    if not args.skip_sweep:
        sweep_cmd = [
            py,
            "scripts/tune_multiwp_teacher_stability.py",
            "--phase1-seeds",
            "3" if args.quick_sweep else "10",
            "--phase2-seeds",
            "5" if args.quick_sweep else "10",
            "--top-k",
            "3" if args.quick_sweep else "5",
        ]
        if args.quick_sweep:
            sweep_cmd.extend(["--focused", "--max-configs", "18"])
        run_cmd(sweep_cmd)

    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy_northbound", "--seeds", "20", "--use-stability-config"])
    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy", "--seeds", "20", "--use-stability-config"])

    teacher_after_nb = load_json(teacher_summary_path("easy_northbound"))
    teacher_after_easy = load_json(teacher_summary_path("easy"))
    teacher_passed = bool(teacher_after_nb.get("teacher_passed") or teacher_after_easy.get("teacher_passed"))
    best_stage = "easy_northbound" if teacher_after_nb.get("teacher_passed") else "easy"

    ppo_ran = False
    ppo_results: dict = {}
    if teacher_passed:
        run_cmd([py, "scripts/train_randomized_3wp_stage.py", "--stage", best_stage, "--quick", "--timesteps", str(args.ppo_timesteps)])
        run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", best_stage])
        run_cmd([py, "scripts/generate_randomized_3wp_replays.py", "--stage", best_stage, "--num-replays", "3", "--max-attempts", "30"])
        ppo_ran = True
        eval_summary = load_json(eval_summary_path(best_stage))
        replay_manifest = load_json(replay_manifest_path(best_stage))
        n_3of3 = sum(1 for r in replay_manifest.get("replays", []) if r.get("all_captured"))
        ppo_m = eval_summary.get("ppo", {})
        rand_m = eval_summary.get("random", {})
        ppo_results = {
            "ppo_mean": ppo_m.get("mean_captured", 0),
            "replay_3of3": n_3of3,
            "ppo_pass": check_ppo_stage_gate(best_stage, ppo_m, rand_m, n_3of3),
        }
    else:
        print("Teacher gate FAIL — PPO skipped.")

    write_report(
        load_json(FORENSIC_JSON),
        load_json(STABILITY_DIAG_JSON),
        load_json(BEST_CONFIG_JSON),
        teacher_before,
        teacher_after_nb,
        teacher_after_easy,
        ppo_ran,
        ppo_results,
    )
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
