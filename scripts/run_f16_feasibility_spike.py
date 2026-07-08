"""Orchestrate F-16 feasibility spike and write final report."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs" / "logs" / "f16_feasibility_report.md"


def run_step(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_report(
    inventory: dict,
    smoke: dict,
    control: dict,
    teacher: dict,
    verdict: str,
) -> None:
    lines = [
        "# F-16 JSBSim Feasibility Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        f"## Final Verdict: `{verdict}`",
        "",
        "## Scope",
        "",
        "No PPO, no BVR, no weapons, no engagement logic.",
        "Only flight dynamics / control / waypoint feasibility.",
        "",
        "## Model Inventory",
        "",
        f"- model available: **{inventory.get('f16_model_available', False)}**",
        f"- model path: `{inventory.get('aircraft_path', '—')}`",
        f"- load_model: `{inventory.get('load_model_candidate', '—')}` ({inventory.get('load_model_ok', False)})",
        f"- engine files: {len(inventory.get('engine_files', []))}",
        f"- system files: {len(inventory.get('system_files', []))}",
        "",
        "## Smoke Test",
        "",
        f"- verdict: {smoke.get('verdict', 'not run')}",
        f"- stable IC: {smoke.get('stable_ic', {})}",
        f"- engine n2: {smoke.get('n2_after_start', '—')}",
        f"- thrust lbs: {smoke.get('engine_thrust_lbs', '—')}",
        f"- neutral flight steps: {smoke.get('neutral_flight_steps', '—')}",
        "",
        "## Control Sign Audit",
        "",
        f"- verdict: {control.get('verdict', 'not run')}",
        f"- signs: {control.get('control_signs', {})}",
        "",
        "## 2D/3D Trajectory",
        "",
        "- 2D: `outputs/plots/f16_smoke_trajectory_2d.png`",
        "- 3D: `outputs/plots/f16_smoke_trajectory_3d.png`",
        "",
        "## AirspeedFirst Teacher Feasibility",
        "",
        f"- verdict: {teacher.get('verdict', 'not run')}",
    ]
    for r in teacher.get("scene_results", []):
        lines.append(f"- {r['scene']}: {r['captured_count']}/{r['total_waypoints']} captured, crash={r['crash']}")
    lines.extend([
        "",
        f"- recommended config: {teacher.get('recommended_config', {})}",
        "",
        "## Recommendation",
        "",
    ])
    if verdict == "F16_READY_FOR_NAV_RL":
        lines.append("- Continue with F-16 nav RL feasibility using aircraft-specific adapter.")
        lines.append("- JSBSim autopilot not required for next spike.")
    elif verdict == "F16_WAYPOINT_TEACHER_PARTIAL":
        lines.append("- Partial waypoint tracking — refine F-16 teacher gains before RL.")
        lines.append("- Aircraft-specific adapter recommended.")
    elif verdict == "F16_MODEL_NOT_FOUND":
        lines.append("- Install/locate F-16 JSBSim model before proceeding.")
    else:
        lines.append("- More tuning or different IC/model may be needed.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_verdict(inventory: dict, smoke: dict, control: dict, teacher: dict) -> str:
    if not inventory.get("f16_model_available"):
        return "F16_MODEL_NOT_FOUND"
    if smoke.get("verdict") != "F16_SMOKE_PASS":
        return smoke.get("verdict", "F16_LOAD_FAIL")
    if smoke.get("neutral_flight_steps", 0) >= 300 and not smoke.get("unsafe"):
        base = "F16_STABLE_FLIGHT_PASS"
    else:
        base = "F16_SMOKE_PASS"
    t_verdict = teacher.get("verdict", "")
    if t_verdict == "F16_READY_FOR_NAV_RL":
        return "F16_READY_FOR_NAV_RL"
    if t_verdict == "F16_WAYPOINT_TEACHER_PARTIAL":
        return "F16_WAYPOINT_TEACHER_PARTIAL"
    if control.get("verdict") == "F16_CONTROL_SIGN_PASS":
        return base
    return "FAIL"


def main() -> int:
    py = sys.executable
    inventory = {}
    smoke = {}
    control = {}
    teacher = {}

    code = run_step([py, "scripts/inspect_f16_jsbsim_model.py"])
    inventory = load_json(ROOT / "outputs" / "logs" / "f16_model_inventory.json")
    if code != 0 or not inventory.get("f16_model_available"):
        verdict = "F16_MODEL_NOT_FOUND"
        write_report(inventory, smoke, control, teacher, verdict)
        print_report(inventory, smoke, control, teacher, verdict)
        return 1

    run_step([py, "scripts/smoke_test_f16_jsbsim.py"])
    smoke = load_json(ROOT / "outputs" / "logs" / "f16_smoke_summary.json")
    if smoke.get("verdict") != "F16_SMOKE_PASS":
        verdict = compute_verdict(inventory, smoke, control, teacher)
        write_report(inventory, smoke, control, teacher, verdict)
        print_report(inventory, smoke, control, teacher, verdict)
        return 1

    run_step([py, "scripts/audit_f16_control_signs.py"])
    control = load_json(ROOT / "outputs" / "logs" / "f16_control_sign_audit_summary.json")

    run_step([py, "scripts/plot_f16_smoke_trajectory.py"])

    if control.get("verdict") == "F16_CONTROL_SIGN_PASS":
        run_step([py, "scripts/test_f16_airspeed_first_teacher.py"])
        teacher = load_json(ROOT / "outputs" / "logs" / "f16_airspeed_first_teacher_summary.json")

    verdict = compute_verdict(inventory, smoke, control, teacher)
    write_report(inventory, smoke, control, teacher, verdict)
    print_report(inventory, smoke, control, teacher, verdict)
    return 0 if verdict not in ("FAIL", "F16_MODEL_NOT_FOUND", "F16_LOAD_FAIL") else 1


def print_report(inventory: dict, smoke: dict, control: dict, teacher: dict, verdict: str) -> None:
    stable_ic = smoke.get("stable_ic", {})
    print("\n" + "=" * 60)
    print("TASK-F16-FEASIBILITY-SPIKE REPORT")
    print("=" * 60)
    print(f"- F-16 model available: {inventory.get('f16_model_available', False)}")
    print(f"- model name/path: {inventory.get('load_model_candidate')} / {inventory.get('aircraft_path')}")
    print(f"- load_model: {inventory.get('load_model_ok', False)}")
    print(f"- stable initial condition: {stable_ic}")
    print(f"- engine/thrust: n2={smoke.get('n2_after_start')} thrust={smoke.get('engine_thrust_lbs')}")
    print(f"- control sign audit: {control.get('verdict', 'not run')} {control.get('control_signs', {})}")
    print(f"- neutral flight: {smoke.get('verdict')} steps={smoke.get('neutral_flight_steps')}")
    print(f"- 2D trajectory path: outputs/plots/f16_smoke_trajectory_2d.png")
    print(f"- 3D trajectory path: outputs/plots/f16_smoke_trajectory_3d.png")
    print(f"- waypoint teacher result: {teacher.get('verdict', 'not run')}")
    for r in teacher.get("scene_results", []):
        print(f"    {r['scene']}: {r['captured_count']}/{r['total_waypoints']}")
    rec = "Continue F-16 nav RL spike with aircraft-specific adapter" if verdict in (
        "F16_READY_FOR_NAV_RL", "F16_WAYPOINT_TEACHER_PARTIAL", "F16_STABLE_FLIGHT_PASS"
    ) else "Fix model/load/control before RL"
    print(f"- recommended next step: {rec}")
    print(f"- verdict: {verdict}")
    print("=" * 60)


if __name__ == "__main__":
    raise SystemExit(main())
