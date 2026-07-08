"""Analyze F-16 teacher failures and classify root causes."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import SCENE_TEMPLATES, classify_failure, run_f16_teacher_scene  # noqa: E402
from f16_utils import F16AircraftConfig, write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_teacher_failure_analysis.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_teacher_failure_analysis_summary.json"
OUT_MD = ROOT / "outputs" / "logs" / "f16_teacher_failure_analysis.md"


def load_existing_logs() -> dict:
    logs: dict = {}
    for name in (
        "f16_airspeed_first_teacher_summary",
        "f16_smoke_summary",
        "f16_control_sign_audit_summary",
    ):
        path = ROOT / "outputs" / "logs" / f"{name}.json"
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                logs[name] = json.load(handle)
    return logs


def build_markdown(rows: list[dict], logs: dict) -> str:
    east = [r for r in rows if "east" in r["scene"]]
    north = [r for r in rows if "north" in r["scene"]]
    lines = [
        "# F-16 Teacher Failure Analysis",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        "| Scene | Captured | Failure Category | Min Dist (m) | Final Dist (m) | Max Roll (deg) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scene']} | {r['captured_count']}/{r['total_waypoints']} | "
            f"{r['failure_category']} | {r.get('min_dist_active_wp_m', 'n/a'):.0f} | "
            f"{r.get('final_distance_m', 0):.0f} | {r.get('max_abs_roll_deg', 0):.1f} |"
        )

    lines.extend([
        "",
        "## East vs North Asymmetry",
        "",
        "Initial heading is fixed at **90° (east)**. East-aligned waypoints require little or no turn;",
        "north waypoints require a ~90° left turn that is limited by `max_bank_deg` and heading gain.",
        "",
    ])
    east_cap = sum(r["captured_count"] for r in east)
    east_tot = sum(r["total_waypoints"] for r in east)
    north_cap = sum(r["captured_count"] for r in north)
    north_tot = sum(r["total_waypoints"] for r in north)
    lines.append(f"- East scenes: **{east_cap}/{east_tot}** waypoints captured")
    lines.append(f"- North scenes: **{north_cap}/{north_tot}** waypoints captured")

    lines.extend([
        "",
        "## long_wp_east vs three_wp_east",
        "",
        "`three_wp_east` captures early waypoints at 3k/6k because heading aligns with the east track.",
        "`long_wp_east` has a single waypoint at 8k; minimum distance likely falls just outside "
        "`capture_radius_m=1000` (~1053 m observed), indicating **CAPTURE_RADIUS_TOO_SMALL**.",
        "",
        "## Prior Logs",
        "",
    ])
    teacher = logs.get("f16_airspeed_first_teacher_summary", {})
    if teacher:
        lines.append(f"- Prior teacher verdict: `{teacher.get('verdict', 'n/a')}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    cfg = F16AircraftConfig(
        target_speed_kts=350.0,
        target_altitude_ft=15000.0,
        capture_radius_m=1000.0,
        max_bank_deg=25.0,
        max_steps=4000,
        waypoint_scale="medium",
    )
    logs = load_existing_logs()
    rows: list[dict] = []

    for scene in SCENE_TEMPLATES:
        res = run_f16_teacher_scene(scene, cfg, collect_trace=False)
        category = classify_failure(res)
        active_idx = min(res["captured_count"], len(res["min_distance_to_each_wp_m"]) - 1)
        min_active = res["min_distance_to_each_wp_m"][active_idx] if res["min_distance_to_each_wp_m"] else float("nan")
        row = {
            "scene": scene,
            "captured_count": res["captured_count"],
            "total_waypoints": res["total_waypoints"],
            "failure_category": category,
            "final_distance_m": res["final_distance_m"],
            "min_dist_active_wp_m": min_active,
            "avg_heading_error_deg": res["avg_heading_error_deg"],
            "final_heading_error_deg": res["final_heading_error_deg"],
            "max_abs_roll_deg": res["max_abs_roll_deg"],
            "terminated_reason": res["terminated_reason"],
            "crash": res["crash"],
        }
        rows.append(row)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    categories = {}
    for r in rows:
        categories[r["failure_category"]] = categories.get(r["failure_category"], 0) + 1

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "target_speed_kts": cfg.target_speed_kts,
            "target_altitude_ft": cfg.target_altitude_ft,
            "capture_radius_m": cfg.capture_radius_m,
            "max_bank_deg": cfg.max_bank_deg,
            "max_steps": cfg.max_steps,
            "heading_gain": cfg.heading_gain,
            "waypoint_scale": cfg.waypoint_scale,
        },
        "scene_results": rows,
        "failure_category_counts": categories,
        "east_captured": sum(r["captured_count"] for r in rows if "east" in r["scene"]),
        "north_captured": sum(r["captured_count"] for r in rows if "north" in r["scene"]),
        "prior_logs": {k: v.get("verdict") for k, v in logs.items() if isinstance(v, dict)},
    }
    write_json(OUT_JSON, summary)
    OUT_MD.write_text(build_markdown(rows, logs), encoding="utf-8")

    print("=== F-16 Teacher Failure Analysis ===")
    for r in rows:
        print(f"  {r['scene']}: {r['failure_category']} ({r['captured_count']}/{r['total_waypoints']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
