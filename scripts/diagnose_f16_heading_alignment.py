"""F-16 heading alignment matrix diagnostic."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import (  # noqa: E402
    SCENE_TEMPLATES,
    classify_failure,
    load_best_v1_config,
    run_f16_teacher_scene,
)
from f16_utils import write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix_summary.json"
OUT_MD = ROOT / "outputs" / "logs" / "f16_heading_alignment_matrix.md"

SCENES = list(SCENE_TEMPLATES.keys())
HEADINGS = [0, 45, 90, 180]


def build_decision(rows: list[dict]) -> dict[str, str]:
    by_key = {(r["scenario"], r["init_heading_deg"]): r for r in rows}
    north_at_0 = [by_key.get((s, 0)) for s in SCENES if "north" in s and by_key.get((s, 0))]
    north0_cap = sum(r["captured_count"] for r in north_at_0)
    north0_tot = sum(r["total_waypoints"] for r in north_at_0)
    east90 = by_key.get(("long_wp_east", 90), {})
    east0 = by_key.get(("long_wp_east", 0), {})

    if any(r["captured_count"] >= 1 for r in north_at_0):
        coord_verdict = "coordinate_bearing_ok_turn_intercept_problem"
        detail = (
            f"North captures at heading=0 ({north0_cap}/{north0_tot}) -> "
            "coordinate/bearing OK; failure at 90 is turn/intercept."
        )
    elif north0_cap == 0:
        coord_verdict = "coordinate_or_geometry_suspect"
        detail = "North fails even at heading=0 -> coordinate/bearing or waypoint geometry suspect."
    else:
        coord_verdict = "mixed"
        detail = f"Partial north@0 capture ({north0_cap}/{north0_tot})."

    if east90.get("captured_count", 0) >= 1 and east0.get("captured_count", 0) == 0:
        east_verdict = "east_turn_intercept"
    else:
        east_verdict = "east_inconclusive"

    return {
        "coord_verdict": coord_verdict,
        "coord_detail": detail,
        "east_verdict": east_verdict,
    }


def build_markdown(rows: list[dict], decision: dict) -> str:
    lines = [
        "# F-16 Heading Alignment Matrix",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Decision",
        "",
        f"- **Coordinate/bearing:** {decision['coord_verdict']}",
        f"  - {decision['coord_detail']}",
        f"- **East alignment:** {decision['east_verdict']}",
        "",
        "## Matrix",
        "",
        "| Scenario | Init Hdg | Captured | Final Dist (m) | Max Roll | Category |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {r['init_heading_deg']} | "
            f"{r['captured_count']}/{r['total_waypoints']} | {r['final_distance_to_active_wp_m']:.0f} | "
            f"{r['max_abs_roll_deg']:.1f} | {r['failure_category']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    cfg = load_best_v1_config()
    rows: list[dict] = []

    for scene in SCENES:
        for hdg in HEADINGS:
            res = run_f16_teacher_scene(scene, cfg, init_heading_deg=hdg, collect_trace=False)
            category = classify_failure(res)
            row = {
                "scenario": scene,
                "init_heading_deg": hdg,
                "captured_count": res["captured_count"],
                "total_waypoints": res["total_waypoints"],
                "final_distance_to_active_wp_m": res["final_distance_to_active_wp_m"],
                "min_distance_to_each_wp_m": res["min_distance_to_each_wp_m"],
                "avg_heading_error_deg": res["avg_heading_error_deg"],
                "final_heading_error_deg": res["final_heading_error_deg"],
                "max_abs_roll_deg": res["max_abs_roll_deg"],
                "max_abs_pitch_deg": res["max_abs_pitch_deg"],
                "min_speed_kts": res["min_speed_kts"],
                "min_altitude_ft": res["min_altitude_ft"],
                "path_length_m": res["path_length_m"],
                "terminated_reason": res["terminated_reason"],
                "failure_category": category,
            }
            rows.append(row)
            print(f"  {scene} hdg={hdg}: {res['captured_count']}/{res['total_waypoints']} [{category}]")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for r in rows:
        fr = dict(r)
        fr["min_distance_to_each_wp_m"] = json.dumps(r["min_distance_to_each_wp_m"])
        flat_rows.append(fr)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    decision = build_decision(rows)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {k: getattr(cfg, k) for k in (
            "target_speed_kts", "capture_radius_m", "max_bank_deg", "max_steps",
            "heading_gain", "waypoint_scale", "waypoint_scale_m",
        )},
        "decision": decision,
        "rows": rows,
    }
    write_json(OUT_JSON, summary)
    OUT_MD.write_text(build_markdown(rows, decision), encoding="utf-8")

    print("=== F-16 Heading Alignment Matrix ===")
    print(f"Decision: {decision['coord_verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
