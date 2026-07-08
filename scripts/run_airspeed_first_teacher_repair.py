"""Orchestrate TASK-RL-ENERGY-AWARE-HARD-REPAIR."""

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

from demo_env_utils import check_ppo_stage_gate  # noqa: E402
from randomized_3wp_utils import eval_summary_path, replay_manifest_path, teacher_summary_path  # noqa: E402

AUDIT_SUMMARY = ROOT / "outputs" / "logs" / "energy_adapter_engagement_audit_summary.json"
AF_TEST = ROOT / "outputs" / "logs" / "airspeed_first_teacher_summary.json"
BEST_JSON = ROOT / "outputs" / "logs" / "airspeed_first_teacher_best_config.json"
FINAL_REPORT = ROOT / "outputs" / "logs" / "airspeed_first_teacher_repair_report.md"


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_report(audit: dict, test: dict, teacher_nb: dict, teacher_easy: dict, ppo_ran: bool, ppo: dict, fallback: bool) -> None:
    teacher_passed = bool(teacher_nb.get("teacher_passed") or teacher_easy.get("teacher_passed"))
    best = load_json(BEST_JSON)
    test_stats = test.get("scene_stats", {})

    if not audit.get("sentinel_effect_observed") and audit.get("verdict") != "ENGAGED":
        verdict = "ADAPTER_NOT_ENGAGED"
    elif teacher_passed and ppo_ran and ppo.get("ppo_pass"):
        verdict = "PPO_PASS"
    elif teacher_passed and ppo_ran:
        verdict = "PPO_READY"
    elif teacher_passed:
        verdict = "AIRSPEED_TEACHER_FIXED"
    elif fallback:
        verdict = "ULTRA_EASY_PARTIAL"
    elif teacher_nb.get("best_metrics", {}).get("max_captured", 0) >= 3 or teacher_easy.get("best_metrics", {}).get("max_captured", 0) >= 3:
        verdict = "AIRSPEED_FIRST_TEACHER_FAIL"
    else:
        verdict = "FAIL"

    lines = [
        "# AirspeedFirst Teacher Repair Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Adapter engagement audit",
        f"- Verdict: **{audit.get('verdict', 'unknown')}**",
        f"- Sentinel effect: {audit.get('sentinel_effect_observed')}",
        f"- Elevator delta baseline vs sentinel: {audit.get('elevator_cmd_delta_baseline_vs_sentinel')}",
        "",
        "## 2. AirspeedFirst test results",
    ]
    for key, stats in sorted(test_stats.items()):
        lines.append(f"- {key}: mean_cap={stats.get('mean_captured', 0):.2f} crash={stats.get('crash_rate', 0):.2f} pass={stats.get('passed')}")
    lines.extend([
        "",
        "## 3. Best config",
        f"```json\n{json.dumps(best.get('best_overrides', {}), indent=2)}\n```",
        "",
        "## 4. Teacher gate",
        f"- easy_northbound: {teacher_nb.get('teacher_passed')} {teacher_nb.get('best_metrics', {})}",
        f"- easy: {teacher_easy.get('teacher_passed')} {teacher_easy.get('best_metrics', {})}",
        "",
        "## 5. PPO",
        f"- Trained: **{'yes' if ppo_ran else 'no'}**",
    ])
    if ppo_ran:
        lines.append(f"- PPO mean: {ppo.get('ppo_mean', 0):.2f}, 3/3 replays: {ppo.get('replay_3of3', 0)}")
    if fallback:
        lines.append("- Fallback ultra_easy used: yes")
    lines.extend(["", f"## Verdict: `{verdict}`"])
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AirspeedFirst teacher hard repair")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--quick-tune", action="store_true")
    parser.add_argument("--ppo-timesteps", type=int, default=100000)
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_audit:
        code = run_cmd([py, "scripts/audit_energy_adapter_engagement.py"])
        audit = load_json(AUDIT_SUMMARY)
        if code != 0 or audit.get("verdict") != "ENGAGED":
            write_report(audit, {}, {}, {}, False, {}, False)
            print("Audit FAIL — stopping pipeline.")
            return 1

    if not args.skip_test:
        run_cmd([py, "scripts/test_airspeed_first_teacher.py", "--seeds", "3"])
    if not args.skip_tune:
        tune_cmd = [py, "scripts/tune_airspeed_first_teacher.py", "--phase1-seeds", "3", "--phase2-seeds", "3", "--phase3-seeds", "3", "--top-k", "3"]
        if args.quick_tune:
            tune_cmd.extend(["--focused", "--max-configs", "8"])
        run_cmd(tune_cmd)

    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy_northbound", "--seeds", "20", "--airspeed-first"])
    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy", "--seeds", "20", "--airspeed-first"])

    teacher_nb = load_json(teacher_summary_path("easy_northbound"))
    teacher_easy = load_json(teacher_summary_path("easy"))
    teacher_passed = bool(teacher_nb.get("teacher_passed") or teacher_easy.get("teacher_passed"))
    best_stage = "easy_northbound" if teacher_nb.get("teacher_passed") else "easy"

    ppo_ran = False
    ppo_results: dict = {}
    fallback = False
    if teacher_passed:
        run_cmd([py, "scripts/train_randomized_3wp_stage.py", "--stage", best_stage, "--quick", "--timesteps", str(args.ppo_timesteps), "--airspeed-first"])
        run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", best_stage, "--airspeed-first"])
        run_cmd([py, "scripts/generate_randomized_3wp_replays.py", "--stage", best_stage, "--num-replays", "3", "--max-attempts", "30", "--airspeed-first"])
        ppo_ran = True
        eval_s = load_json(eval_summary_path(best_stage))
        manifest = load_json(replay_manifest_path(best_stage))
        n_3of3 = sum(1 for r in manifest.get("replays", []) if r.get("captured_count", 0) >= 3)
        ppo_m = eval_s.get("ppo", {})
        rand_m = eval_s.get("random", {})
        ppo_results = {"ppo_mean": ppo_m.get("mean_captured", 0), "replay_3of3": n_3of3,
                       "ppo_pass": check_ppo_stage_gate(best_stage, ppo_m, rand_m, n_3of3)}
    else:
        max_cap = max(
            teacher_nb.get("best_metrics", {}).get("max_captured", 0),
            teacher_easy.get("best_metrics", {}).get("max_captured", 0),
        )
        if max_cap >= 3:
            run_cmd([py, "scripts/generate_randomized_3wp_replays.py", "--stage", best_stage, "--num-replays", "3", "--max-attempts", "30", "--airspeed-first"])
            run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "ultra_easy", "--seeds", "20", "--airspeed-first"])
            ultra = load_json(teacher_summary_path("ultra_easy"))
            if ultra.get("teacher_passed"):
                run_cmd([py, "scripts/train_randomized_3wp_stage.py", "--stage", "ultra_easy", "--quick", "--timesteps", "50000", "--airspeed-first"])
                fallback = True

    write_report(load_json(AUDIT_SUMMARY), load_json(AF_TEST), teacher_nb, teacher_easy, ppo_ran, ppo_results, fallback)
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
