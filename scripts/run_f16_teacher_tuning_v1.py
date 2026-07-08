"""Orchestrator for F-16 Teacher Tuning V1."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = ROOT / "scripts"
REPORT = ROOT / "outputs" / "logs" / "f16_feasibility_report.md"

STEPS = [
    "analyze_f16_teacher_failures.py",
    "test_f16_airspeed_first_teacher.py",
    "test_f16_throttle_response.py",
    "sweep_f16_teacher_config.py",
    "plot_f16_teacher_best.py",
]


def run_step(script: str) -> int:
    print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
    result = subprocess.run([str(PYTHON), str(SCRIPTS / script)], cwd=str(ROOT))
    return result.returncode


def update_report() -> None:
    failure = _load_json(ROOT / "outputs" / "logs" / "f16_teacher_failure_analysis_summary.json")
    teacher = _load_json(ROOT / "outputs" / "logs" / "f16_airspeed_first_teacher_summary.json")
    throttle = _load_json(ROOT / "outputs" / "logs" / "f16_throttle_response_summary.json")
    sweep = _load_json(ROOT / "outputs" / "logs" / "f16_teacher_config_sweep_summary.json")
    best = _load_json(ROOT / "outputs" / "logs" / "f16_teacher_best_config.json")

    verdict = sweep.get("verdict", "F16_WAYPOINT_TEACHER_PARTIAL") if sweep else "F16_WAYPOINT_TEACHER_PARTIAL"
    best_cfg = best.get("config", {}) if best else {}
    scene_totals = best.get("scene_totals", {}) if best else {}

    section = [
        "",
        "## Teacher Tuning V1",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Best config:** `{json.dumps(best_cfg)}`",
        "",
        "### Failure Analysis",
        "",
    ]
    if failure and failure.get("scene_results"):
        for r in failure["scene_results"]:
            section.append(
                f"- {r['scene']}: {r['failure_category']} "
                f"({r['captured_count']}/{r['total_waypoints']})"
            )
        section.append(f"- East captured: {failure.get('east_captured', 'n/a')}")
        section.append(f"- North captured: {failure.get('north_captured', 'n/a')}")

    section.extend([
        "",
        "### Baseline Teacher (default config)",
        "",
    ])
    if teacher:
        section.append(f"- verdict: {teacher.get('verdict', 'n/a')}")
        for r in teacher.get("scene_results", []):
            section.append(
                f"- {r['scene']}: {r['captured_count']}/{r['total_waypoints']} captured, "
                f"crash={r.get('crash', False)}"
            )

    section.extend([
        "",
        "### Throttle Response",
        "",
    ])
    if throttle:
        section.append(f"- verdict: {throttle.get('verdict', 'n/a')}")
        section.append(f"- speed spread: {throttle.get('speed_spread_kts', 'n/a')} kts")
        section.append(f"- thrust spread: {throttle.get('thrust_spread_lbs', 'n/a')} lbs")

    section.extend([
        "",
        "### Config Sweep (best)",
        "",
    ])
    if scene_totals:
        for scene, t in scene_totals.items():
            section.append(f"- {scene}: {t['captured']}/{t['total']}")
    if sweep and sweep.get("top_configs"):
        section.append("")
        section.append("Top configs:")
        for c in sweep["top_configs"][:3]:
            section.append(f"- captured {c['total_captured']}/{c['total_waypoints']}: {c}")

    section.extend([
        "",
        "### Artifacts",
        "",
        "- `outputs/logs/f16_teacher_failure_analysis.md`",
        "- `outputs/logs/f16_teacher_trace_*.csv`",
        "- `outputs/logs/f16_teacher_config_sweep.csv`",
        "- `outputs/logs/f16_teacher_best_config.json`",
        "- `outputs/plots/f16_teacher_best_*`",
        "- `outputs/plots/f16_throttle_response.png`",
        "",
    ])

    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else "# F-16 JSBSim Feasibility Report\n"
    marker = "## Teacher Tuning V1"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"
    text = text.rstrip() + "\n" + "\n".join(section)
    # Update final verdict line if present
    if "## Final Verdict:" in text:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("## Final Verdict:"):
                lines[i] = f"## Final Verdict: `{verdict}`"
                break
        text = "\n".join(lines) + ("\n" if not text.endswith("\n") else "")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError:
        return None


def main() -> int:
    rc = 0
    for step in STEPS:
        if run_step(step) != 0:
            rc = 1
    update_report()
    sweep = _load_json(ROOT / "outputs" / "logs" / "f16_teacher_config_sweep_summary.json")
    verdict = sweep.get("verdict", "UNKNOWN") if sweep else "UNKNOWN"
    print(f"\n{'='*60}")
    print(f"F-16 Teacher Tuning V1 complete — verdict: {verdict}")
    print(f"Report: {REPORT}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
