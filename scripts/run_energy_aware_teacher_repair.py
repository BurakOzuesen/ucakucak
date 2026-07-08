"""Orchestrate TASK-RL-ENERGY-AWARE-TEACHER-REPAIR."""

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

ENERGY_DIAG = ROOT / "outputs" / "logs" / "teacher_energy_diagnostic_summary.json"
ENERGY_TEST = ROOT / "outputs" / "logs" / "energy_aware_teacher_summary.json"
BEST_JSON = ROOT / "outputs" / "logs" / "energy_aware_teacher_best_config.json"
FINAL_REPORT = ROOT / "outputs" / "logs" / "energy_aware_teacher_repair_report.md"
STABILITY_SUMMARY = ROOT / "outputs" / "logs" / "teacher_stability_diagnostic_summary.json"


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_report(energy_diag: dict, energy_test: dict, teacher_nb: dict, teacher_easy: dict, ppo_ran: bool, ppo: dict) -> None:
    teacher_passed = bool(teacher_nb.get("teacher_passed") or teacher_easy.get("teacher_passed"))
    best = load_json(BEST_JSON)
    stab = load_json(STABILITY_SUMMARY)
    test_stats = energy_test.get("scene_stats", {})

    if teacher_passed and ppo_ran and ppo.get("ppo_pass"):
        verdict = "PPO_PASS"
    elif teacher_passed and ppo_ran:
        verdict = "PPO_READY"
    elif teacher_passed:
        verdict = "ENERGY_TEACHER_FIXED"
    else:
        verdict = "ENERGY_TEACHER_FAIL"

    lines = [
        "# Energy-Aware Teacher Repair Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Executive Summary",
        f"- Verdict: **`{verdict}`**",
        f"- Primary energy cause: **{energy_diag.get('primary_energy_loss_cause', 'unknown')}**",
        f"- PPO executed: **{'yes' if ppo_ran else 'no'}**",
        "",
        "## 2. Energy Diagnostic",
        f"- Cause distribution: {energy_diag.get('energy_loss_cause_distribution', {})}",
        f"- Throttle max at low speed rate: {energy_diag.get('throttle_max_at_low_speed_rate', 'n/a')}",
        "",
        "## 3. Baseline vs Energy-Aware",
    ]
    for key in sorted(test_stats):
        s = test_stats[key]
        lines.append(f"- {key}: mean_cap={s.get('mean_captured', 0):.2f} crash={s.get('crash_rate', 0):.2f} pass={s.get('passed')}")
    lines.extend([
        "",
        "## 4. Best Energy Config",
        f"```json\n{json.dumps(best.get('best_overrides', {}), indent=2)}\n```",
        f"- Phase2 metrics: {best.get('phase2_metrics', {})}",
        "",
        "## 5. Prior Stability Context",
        f"- Long WP baseline crash (stability diag): {stab.get('scene_stats', {}).get('long_wp_east', {}).get('crash_rate', 'n/a')}",
        "",
        "## 6-7. Scene Results",
        f"- long_wp_east_energy: {test_stats.get('long_wp_east_1200_energy', {})}",
        f"- three_wp_east_energy: {test_stats.get('three_wp_east_energy', {})}",
        f"- randomized_easy_x_energy: {test_stats.get('randomized_easy_x_current_energy', {})}",
        "",
        "## 8. Teacher Gate",
        f"- easy_northbound: passed={teacher_nb.get('teacher_passed')} metrics={teacher_nb.get('best_metrics', {})}",
        f"- easy: passed={teacher_easy.get('teacher_passed')} metrics={teacher_easy.get('best_metrics', {})}",
        "",
        "## 9. PPO",
    ])
    if ppo_ran:
        lines.append(f"- mean_captured={ppo.get('ppo_mean', 0):.2f}, 3/3 replays={ppo.get('replay_3of3', 0)}, gate_pass={ppo.get('ppo_pass')}")
    else:
        lines.append("- Skipped (teacher gate FAIL)")
    lines.extend(["", f"## 10. Verdict: `{verdict}`"])
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run energy-aware teacher repair")
    parser.add_argument("--skip-energy-diag", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--quick-tune", action="store_true")
    parser.add_argument("--ppo-timesteps", type=int, default=100000)
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_energy_diag:
        run_cmd([py, "scripts/diagnose_teacher_energy_management.py", "--seeds", "3"])
    if not args.skip_test:
        run_cmd([py, "scripts/test_energy_aware_teacher.py", "--seeds", "3"])
    if not args.skip_tune:
        tune_cmd = [py, "scripts/tune_energy_aware_teacher.py", "--phase1-seeds", "3", "--phase2-seeds", "3", "--top-k", "3"]
        if args.quick_tune:
            tune_cmd.extend(["--focused", "--max-configs", "12"])
        run_cmd(tune_cmd)

    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy_northbound", "--seeds", "20", "--energy-aware"])
    run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "easy", "--seeds", "20", "--energy-aware"])

    teacher_nb = load_json(teacher_summary_path("easy_northbound"))
    teacher_easy = load_json(teacher_summary_path("easy"))
    teacher_passed = bool(teacher_nb.get("teacher_passed") or teacher_easy.get("teacher_passed"))
    best_stage = "easy_northbound" if teacher_nb.get("teacher_passed") else "easy"

    ppo_ran = False
    ppo_results: dict = {}
    if teacher_passed:
        run_cmd([py, "scripts/train_randomized_3wp_stage.py", "--stage", best_stage, "--quick", "--timesteps", str(args.ppo_timesteps), "--energy-aware"])
        run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", best_stage, "--energy-aware"])
        run_cmd([py, "scripts/generate_randomized_3wp_replays.py", "--stage", best_stage, "--num-replays", "3", "--max-attempts", "30", "--energy-aware"])
        ppo_ran = True
        eval_s = load_json(eval_summary_path(best_stage))
        manifest = load_json(replay_manifest_path(best_stage))
        n_3of3 = sum(1 for r in manifest.get("replays", []) if r.get("all_captured"))
        ppo_m = eval_s.get("ppo", {})
        rand_m = eval_s.get("random", {})
        ppo_results = {"ppo_mean": ppo_m.get("mean_captured", 0), "replay_3of3": n_3of3,
                       "ppo_pass": check_ppo_stage_gate(best_stage, ppo_m, rand_m, n_3of3)}
    else:
        print("Teacher gate FAIL — PPO skipped.")

    write_report(load_json(ENERGY_DIAG), load_json(ENERGY_TEST), teacher_nb, teacher_easy, ppo_ran, ppo_results)
    return 0 if teacher_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
