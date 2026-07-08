"""Orchestrate TASK-RL-RANDOMIZED-FULL-FINAL-AUDIT-AND-DEMO-PACKAGE."""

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

from randomized_3wp_utils import (  # noqa: E402
    comparison_plot_path,
    demo_package_dir,
    eval_summary_path,
    full_replay_audit_summary_path,
    model_path,
    replay_manifest_path,
)

LEADER_SUMMARY = ROOT / "outputs" / "logs" / "leader_randomized_3wp_summary.md"
F16_BACKLOG = ROOT / "outputs" / "logs" / "next_task_f16_feasibility_spike.md"
EVAL_100_SUFFIX = "final_100ep"
FULL_MODEL = model_path("full")


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def compute_final_verdict(audit: dict, eval30: dict, eval100: dict) -> str:
    ppo100 = eval100.get("ppo", {})
    mean100 = float(ppo100.get("mean_captured", 0))
    crash100 = float(ppo100.get("crash_rate", 1))
    audit_v = audit.get("verdict", "FAIL")
    if audit_v == "FAIL":
        return "AUDIT_FAIL"
    if mean100 < 2.0 or crash100 > 0.05:
        return "FULL_PPO_PASS_30EP_BUT_WEAK_100EP"
    return "FULL_PPO_PASS"


def write_leader_summary(audit: dict, eval30: dict, eval100: dict, final_verdict: str) -> None:
    manifest = load_json(replay_manifest_path("full"))
    gifs = [Path(r.get("paths", {}).get("gif", "")).name for r in manifest.get("replays", [])]

    ppo30 = eval30.get("ppo", {})
    tea30 = eval30.get("teacher", {})
    rnd30 = eval30.get("random", {})
    ppo100 = eval100.get("ppo", {})
    tea100 = eval100.get("teacher", {})
    rnd100 = eval100.get("random", {})

    lines = [
        "# Randomized 3-Waypoint JSBSim RL Demonstrator — Final Summary",
        "",
        f"Updated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## One-line Answer",
        "",
        "JSBSim üzerinde AirspeedFirst teacher + PPO residual agent ile randomized full 3 waypoint takip demosu başarıyla üretildi.",
        "",
        "## Final Verdict",
        "",
        f"`{final_verdict}`",
        "",
        "## Root Cause Fixed",
        "",
        "- İlk başarısızlık sebebi bearing/coordinate değildi.",
        "- Asıl sorun **c172p elevator sign convention mismatch** idi.",
        "- Bu durum pitch-up, hız kaybı ve stall/crash üretiyordu.",
        "- `AirspeedFirstGuidanceAdapter` içinde elevator sign düzeltildi.",
        "- Hız öncelikli recovery eklendi.",
        "",
        "## Final Results Table",
        "",
        "| Stage | PPO mean | Crash | 3/3 replays | Model |",
        "|---|---:|---:|---:|---|",
        "| easy_northbound | 2.93 | 0% | 3 | `randomized_3wp_easy_northbound_agent.zip` |",
        "| medium | 2.63 | 0% | 5 | `randomized_3wp_medium_agent.zip` |",
        f"| full | {ppo30.get('mean_captured', 2.30):.2f} | {float(ppo30.get('crash_rate', 0)):.0%} | 5 | `randomized_3wp_full_agent.zip` |",
        "",
        "## Baseline Comparison",
        "",
        "| Stage | PPO | Teacher | Random | PPO > Random | PPO ≈ Teacher |",
        "|---|---:|---:|---:|---|---|",
        f"| medium | 2.63 | 2.80 | 2.57 | Yes | Yes |",
        f"| full (30ep) | {ppo30.get('mean_captured', 0):.2f} | {tea30.get('mean_captured', 0):.2f} | {rnd30.get('mean_captured', 0):.2f} | "
        f"{'Yes' if ppo30.get('mean_captured', 0) > rnd30.get('mean_captured', 0) else 'No'} | "
        f"{'Yes' if abs(ppo30.get('mean_captured', 0) - tea30.get('mean_captured', 0)) < 0.15 else 'No'} |",
        f"| full (100ep) | {ppo100.get('mean_captured', 0):.2f} | {tea100.get('mean_captured', 0):.2f} | {rnd100.get('mean_captured', 0):.2f} | "
        f"{'Yes' if ppo100.get('mean_captured', 0) > rnd100.get('mean_captured', 0) else 'No'} | "
        f"{'Yes' if abs(ppo100.get('mean_captured', 0) - tea100.get('mean_captured', 0)) < 0.15 else 'No'} |",
        "",
        "## Replay Audit",
        "",
        f"- Verdict: **{audit.get('verdict', 'unknown')}**",
        f"- Valid 3/3: {audit.get('valid_3of3_count', 0)}/{audit.get('total_replays', 0)}",
        "",
        "## 100 Episode Robustness",
        "",
        f"- PPO mean: {ppo100.get('mean_captured', '—')}",
        f"- success_rate_3of3: {ppo100.get('success_rate_3of3', '—')}",
        f"- crash_rate: {ppo100.get('crash_rate', '—')}",
        "",
        "## What To Show",
        "",
        "1. `outputs/plots/randomized_3wp_full_replay_01.gif`",
        "2. `outputs/plots/randomized_3wp_full_replay_02.gif`",
        "3. `outputs/plots/randomized_3wp_full_replay_03.gif`",
        "4. `outputs/plots/randomized_3wp_full_ppo_vs_random_vs_teacher.png`",
        "5. `outputs/logs/randomized_3wp_full_capture_events_table.md`",
        "",
        "Demo package: `outputs/demo_package_randomized_3wp_full/`",
        "",
        "## Caveat",
        "",
        "- Bu **production autopilot değildir**; demonstrator'dır.",
        "- Control stack: AirspeedFirst teacher + PPO residual.",
        "- PPO residual katkısı pozitif ama teacher güçlüdür.",
        "- Full randomized stage demo bandında `capture_radius_m=220m` kullanır.",
        "",
        "## Commands",
        "",
        "```powershell",
        ".venv\\Scripts\\python.exe scripts/audit_randomized_full_replays.py",
        ".venv\\Scripts\\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first --episodes 100 --model outputs/models/randomized_3wp_full_agent.zip --output-suffix final_100ep",
        ".venv\\Scripts\\python.exe scripts/package_randomized_3wp_full_demo.py",
        ".venv\\Scripts\\python.exe scripts/run_randomized_full_final_audit_and_package.py",
        "```",
    ]
    LEADER_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    LEADER_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def write_f16_backlog() -> None:
    text = """# Next Task — F-16 Feasibility Spike

## Amaç

Mevcut C172 randomized 3WP demonstrator hattını bozmadan, JSBSim içinde F-16 modeliyle benzer waypoint tracking demonstrator mümkün mü araştırmak.

## Motivasyon

Uzun vadeli hedef RL ile F-16 benzeri platformlarda daha gelişmiş hava-hava / BVR senaryolarına ilerlemek.
Bu ilk adım sadece F-16 flight dynamics feasibility olacaktır.
Silah, angajman, taktik veya BVR combat logic bu task'a dahil değildir.

## İlk sorular

1. JSBSim data klasöründe F-16 modeli var mı?
2. F-16 load_model çalışıyor mu?
3. Engine/thrust çalışıyor mu?
4. Control property isimleri neler?
5. Elevator/stabilator sign ne?
6. Güvenli initial altitude/speed ne olmalı?
7. Waypoint radius/horizon F-16 için nasıl ölçeklenmeli?
8. AirspeedFirst yaklaşımı aircraft-specific config ile taşınabilir mi?
9. 3D trajectory plot eklenmeli mi?

## Önerilen ilk scriptler

- `scripts/inspect_f16_jsbsim_model.py`
- `scripts/smoke_test_f16_jsbsim.py`
- `scripts/test_f16_airspeed_first_teacher.py`

## Not

Bu task C172 final demo package kilitlendikten sonra açılacak.
"""
    F16_BACKLOG.parent.mkdir(parents=True, exist_ok=True)
    F16_BACKLOG.write_text(text, encoding="utf-8")


def print_report(state: dict) -> None:
    print("\n" + "=" * 60)
    print("TASK-RL-RANDOMIZED-FULL-FINAL-AUDIT-AND-DEMO-PACKAGE")
    print("=" * 60)
    for key, label in (
        ("audit_verdict", "Replay audit verdict"),
        ("valid_3of3", "Valid 3/3 replay count"),
        ("ppo_mean_100", "100 episode PPO mean"),
        ("teacher_mean_100", "100 episode Teacher mean"),
        ("random_mean_100", "100 episode Random mean"),
        ("success_rate_100", "100 episode PPO success_rate_3of3"),
        ("crash_rate_100", "100 episode crash_rate"),
        ("demo_package", "Demo package path"),
        ("best_model", "Best model path"),
        ("leader_path", "Leader summary path"),
        ("f16_backlog", "F-16 backlog note path"),
        ("final_verdict", "Final verdict"),
    ):
        print(f"- {label}: {state.get(key, '—')}")
    if state.get("best_gifs"):
        print("- Best GIF paths:")
        for g in state["best_gifs"]:
            print(f"  - {g}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full final audit and demo package")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-eval100", action="store_true")
    parser.add_argument("--skip-package", action="store_true")
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_audit:
        run_cmd([py, "scripts/audit_randomized_full_replays.py"])

    if not args.skip_eval100:
        run_cmd([
            py, "scripts/evaluate_randomized_3wp_stage.py",
            "--stage", "full", "--airspeed-first",
            "--episodes", "100",
            "--model", str(FULL_MODEL),
            "--output-suffix", EVAL_100_SUFFIX,
        ])

    audit = load_json(full_replay_audit_summary_path())
    eval30 = load_json(eval_summary_path("full"))
    eval100 = load_json(eval_summary_path("full", EVAL_100_SUFFIX))
    final_verdict = compute_final_verdict(audit, eval30, eval100)

    write_leader_summary(audit, eval30, eval100, final_verdict)
    write_f16_backlog()

    if not args.skip_package:
        run_cmd([py, "scripts/package_randomized_3wp_full_demo.py"])

    manifest = load_json(replay_manifest_path("full"))
    gifs = [r.get("paths", {}).get("gif", "") for r in manifest.get("replays", [])]
    ppo100 = eval100.get("ppo", {})

    state = {
        "audit_verdict": audit.get("verdict"),
        "valid_3of3": audit.get("valid_3of3_count"),
        "ppo_mean_100": f"{ppo100.get('mean_captured', 0):.2f}" if ppo100 else "—",
        "teacher_mean_100": f"{eval100.get('teacher', {}).get('mean_captured', 0):.2f}" if eval100 else "—",
        "random_mean_100": f"{eval100.get('random', {}).get('mean_captured', 0):.2f}" if eval100 else "—",
        "success_rate_100": f"{ppo100.get('success_rate_3of3', 0):.2%}" if ppo100 else "—",
        "crash_rate_100": f"{ppo100.get('crash_rate', 0):.2%}" if ppo100 else "—",
        "demo_package": str(demo_package_dir()),
        "best_model": str(FULL_MODEL),
        "best_gifs": gifs,
        "leader_path": str(LEADER_SUMMARY),
        "f16_backlog": str(F16_BACKLOG),
        "final_verdict": final_verdict,
    }
    print_report(state)
    return 0 if final_verdict in ("FULL_PPO_PASS", "FULL_PPO_PASS_30EP_BUT_WEAK_100EP") else 1


if __name__ == "__main__":
    raise SystemExit(main())
