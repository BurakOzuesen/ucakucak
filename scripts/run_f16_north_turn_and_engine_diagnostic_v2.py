"""Orchestrator for F-16 North Turn and Engine Diagnostic V2."""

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
    "diagnose_f16_heading_alignment.py",
    "diagnose_f16_turn_performance.py",
    "diagnose_f16_roll_heading_controller.py",
    "diagnose_f16_engine_properties.py",
    "sweep_f16_north_recovery_config.py",
    "plot_f16_north_recovery_best.py",
]


def run_step(script: str, extra_args: list[str] | None = None) -> int:
    cmd = [str(PYTHON), str(SCRIPTS / script)] + (extra_args or [])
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


def compute_final_verdict(
    alignment: dict | None,
    north: dict | None,
    engine: dict | None,
) -> str:
    engine_verdict = (engine or {}).get("verdict", "F16_THROTTLE_UNCLEAR")
    engine_understood = engine_verdict in (
        "F16_THROTTLE_CONTROL_CONFIRMED",
        "F16_THROTTLE_PROPERTY_FOUND_BUT_THRUST_UNREADABLE",
        "F16_ENGINE_IDLE_ONLY",
    )
    if engine_verdict == "F16_ENGINE_IDLE_ONLY" and not north:
        return "F16_ENGINE_CONTROL_BLOCKER"

    best = (north or {}).get("best", {})
    totals = best.get("scene_totals", {})
    long_cap = totals.get("long_wp_north", {}).get("captured", 0)
    three_cap = totals.get("three_wp_north", {}).get("captured", 0)
    crash = False

    if long_cap >= 1 and three_cap >= 1 and not crash and engine_understood:
        return "F16_READY_FOR_NAV_RL"
    if long_cap >= 1 or three_cap >= 1:
        return "F16_NORTH_RECOVERY_PARTIAL"
    if engine_verdict == "F16_ENGINE_IDLE_ONLY":
        return "F16_ENGINE_CONTROL_BLOCKER"
    return "F16_WAYPOINT_TEACHER_TUNED_PARTIAL"


def update_report(verdict: str) -> None:
    alignment = _load_json(ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix_summary.json")
    turn = _load_json(ROOT / "outputs" / "logs" / "f16_turn_performance_summary.json")
    roll = _load_json(ROOT / "outputs" / "logs" / "f16_roll_heading_controller_diagnostic_summary.json")
    engine = _load_json(ROOT / "outputs" / "logs" / "f16_engine_property_summary.json")
    north = _load_json(ROOT / "outputs" / "logs" / "f16_north_recovery_sweep_summary.json")
    north_best = _load_json(ROOT / "outputs" / "logs" / "f16_north_recovery_best_config.json")

    section = [
        "",
        "## North Turn and Engine Diagnostic V2",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"- **Verdict:** `{verdict}`",
        "",
        "### Heading Alignment Matrix",
        "",
    ]
    if alignment and alignment.get("decision"):
        d = alignment["decision"]
        section.append(f"- {d.get('coord_verdict', 'n/a')}: {d.get('coord_detail', '')}")
        section.append(f"- East: {d.get('east_verdict', 'n/a')}")

    section.extend(["", "### Fixed Bank Turn Performance", ""])
    if turn:
        section.append(f"- Recommended bank: {turn.get('recommended_max_bank_deg')} deg")
        section.append(f"- Recommended speed: {turn.get('recommended_target_speed_kts')} kts")
        section.append(f"- {turn.get('north_geometry_note', '')}")

    section.extend(["", "### Roll/Heading Controller", ""])
    if roll:
        for s in roll.get("scene_summaries", []):
            section.append(f"- {s['scene']}: {s['failure_category']}")

    section.extend(["", "### North Recovery Sweep", ""])
    if north_best:
        totals = north_best.get("scene_totals", {})
        section.append(f"- Best config: `{json.dumps(north_best.get('config', {}))}`")
        for scene, t in totals.items():
            section.append(f"- {scene}: {t['captured']}/{t['total']}")

    section.extend(["", "### Engine/Throttle", ""])
    if engine:
        section.append(f"- Verdict: {engine.get('verdict', 'n/a')}")

    rec_cfg = north_best.get("config", {}) if north_best else {}
    section.extend([
        "",
        "### Recommended F-16 Nav Config",
        "",
        f"`{json.dumps(rec_cfg)}`",
        "",
        "### Artifacts",
        "",
        "- `outputs/logs/f16_heading_alignment_matrix.md`",
        "- `outputs/logs/f16_turn_performance_summary.json`",
        "- `outputs/logs/f16_roll_heading_controller_diagnostic_summary.json`",
        "- `outputs/logs/f16_engine_property_summary.json`",
        "- `outputs/logs/f16_north_recovery_best_config.json`",
        "- `outputs/plots/f16_north_recovery_*`",
        "",
    ])

    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else "# F-16 JSBSim Feasibility Report\n"
    marker = "## North Turn and Engine Diagnostic V2"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"
    text = text.rstrip() + "\n" + "\n".join(section)
    if "## Final Verdict:" in text:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("## Final Verdict:"):
                lines[i] = f"## Final Verdict: `{verdict}`"
                break
        text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")


def print_final_report(verdict: str) -> None:
    alignment = _load_json(ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix_summary.json")
    turn = _load_json(ROOT / "outputs" / "logs" / "f16_turn_performance_summary.json")
    roll = _load_json(ROOT / "outputs" / "logs" / "f16_roll_heading_controller_diagnostic_summary.json")
    north_best = _load_json(ROOT / "outputs" / "logs" / "f16_north_recovery_best_config.json")
    engine = _load_json(ROOT / "outputs" / "logs" / "f16_engine_property_summary.json")

    align_dec = (alignment or {}).get("decision", {}).get("coord_verdict", "n/a")
    turn_note = (turn or {}).get("north_geometry_note", "n/a")
    roll_cat = (roll or {}).get("primary_category", "n/a")
    totals = (north_best or {}).get("scene_totals", {})
    long_best = totals.get("long_wp_north", {})
    three_best = totals.get("three_wp_north", {})
    engine_v = (engine or {}).get("verdict", "n/a")
    rec = (north_best or {}).get("config", {})

    print(f"\n{'='*60}")
    print("- heading alignment result:", align_dec)
    print("- fixed bank turn summary:", turn_note)
    print("- roll/heading controller diagnosis:", roll_cat)
    print("- north recovery best result:", totals)
    print(f"- long_wp_north best: {long_best.get('captured', 0)}/{long_best.get('total', 1)}")
    print(f"- three_wp_north best: {three_best.get('captured', 0)}/{three_best.get('total', 3)}")
    print("- throttle/engine verdict:", engine_v)
    print("- recommended F-16 nav config:", rec)
    print("- best north plots: outputs/plots/f16_north_recovery_*")
    print("- updated report path:", REPORT)
    print("- final verdict:", verdict)
    if verdict == "F16_READY_FOR_NAV_RL":
        print("- recommended next step: proceed to F-16 nav RL env spike")
    elif verdict == "F16_NORTH_RECOVERY_PARTIAL":
        print("- recommended next step: refine north teacher with recovery config; optional full sweep")
    elif verdict == "F16_ENGINE_CONTROL_BLOCKER":
        print("- recommended next step: fix JSBSim engine spool/throttle before RL")
    else:
        print("- recommended next step: increase bank/heading_gain or reduce speed; re-run north sweep")


def main() -> int:
    rc = 0
    for step in STEPS:
        if run_step(step) != 0:
            rc = 1

    alignment = _load_json(ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix_summary.json")
    north = _load_json(ROOT / "outputs" / "logs" / "f16_north_recovery_sweep_summary.json")
    engine = _load_json(ROOT / "outputs" / "logs" / "f16_engine_property_summary.json")
    verdict = compute_final_verdict(alignment, north, engine)
    update_report(verdict)
    print_final_report(verdict)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
