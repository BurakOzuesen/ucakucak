"""F-16 AirspeedFirst-style teacher waypoint feasibility test (thin wrapper)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import (  # noqa: E402
    SCENE_TEMPLATES,
    build_waypoints,
    plot_trajectory_2d,
    plot_trajectory_3d,
    run_f16_teacher_scene,
    write_trace_csv,
)
from f16_utils import F16AircraftConfig, write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_airspeed_first_teacher_eval.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_airspeed_first_teacher_summary.json"
TRACE_DIR = ROOT / "outputs" / "logs"
PLOT_2D = ROOT / "outputs" / "plots" / "f16_airspeed_first_teacher_trajectory_2d.png"
PLOT_3D = ROOT / "outputs" / "plots" / "f16_airspeed_first_teacher_trajectory_3d.png"
PLOT_SA = ROOT / "outputs" / "plots" / "f16_airspeed_first_teacher_speed_altitude.png"
PLOT_PR = ROOT / "outputs" / "plots" / "f16_airspeed_first_teacher_pitch_roll.png"


def save_plots(best: dict) -> None:
    trace = best["trace"]
    t = [r["sim_time_sec"] for r in trace]
    PLOT_2D.parent.mkdir(parents=True, exist_ok=True)

    plot_trajectory_2d(trace, best.get("waypoints", []), PLOT_2D, f"F-16 Teacher {best['scene']} (2D)")
    plot_trajectory_3d(trace, PLOT_3D, f"F-16 Teacher {best['scene']} (3D)")

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(t, [r["speed_kts"] for r in trace], label="speed")
    ax2 = ax1.twinx()
    ax2.plot(t, [r["altitude_ft"] for r in trace], color="orange", label="alt")
    ax1.set_title("F-16 Teacher Speed/Altitude")
    fig.savefig(PLOT_SA, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, [r["pitch_deg"] for r in trace], label="pitch")
    ax.plot(t, [r["roll_deg"] for r in trace], label="roll")
    ax.legend()
    ax.set_title("F-16 Teacher Pitch/Roll")
    fig.savefig(PLOT_PR, dpi=120)
    plt.close(fig)


def main() -> int:
    audit = ROOT / "outputs" / "logs" / "f16_control_sign_audit_summary.json"
    if audit.exists():
        with audit.open(encoding="utf-8") as handle:
            if json.load(handle).get("verdict") != "F16_CONTROL_SIGN_PASS":
                print("Control audit not PASS — skipping teacher test")
                return 1

    cfg = F16AircraftConfig(
        target_speed_kts=350.0,
        target_altitude_ft=15000.0,
        capture_radius_m=1000.0,
        max_bank_deg=25.0,
        max_steps=4000,
        waypoint_scale="medium",
    )
    results: list[dict] = []
    all_rows: list[dict] = []
    for scene in SCENE_TEMPLATES:
        res = run_f16_teacher_scene(scene, cfg, collect_trace=True)
        trace = res.pop("trace")
        trace_path = TRACE_DIR / f"f16_teacher_trace_{scene}.csv"
        write_trace_csv(trace_path, trace)
        all_rows.extend(trace)
        results.append(res)

    long_ok = any(
        r["scene"].startswith("long_wp") and r["captured_count"] >= 1 and not r["crash"]
        for r in results
    )
    three_partial = any(
        r["scene"].startswith("three_wp") and r["captured_count"] >= 1 and not r["crash"]
        for r in results
    )
    three_full = any(r["scene"].startswith("three_wp") and r["all_captured"] for r in results)

    if three_full and long_ok:
        verdict = "F16_READY_FOR_NAV_RL"
    elif long_ok or three_partial:
        verdict = "F16_WAYPOINT_TEACHER_PARTIAL"
    else:
        verdict = "FAIL"

    best_scene = max(results, key=lambda r: (r["captured_count"], -r.get("final_distance_m", 1e9)))
    best_trace = [r for r in all_rows if r.get("scenario") == best_scene["scene"]]
    save_plots({**best_scene, "trace": best_trace, "waypoints": build_waypoints(best_scene["scene"], cfg.waypoint_scale)})

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary = {
        "verdict": verdict,
        "aircraft_config": {
            "target_speed_kts": cfg.target_speed_kts,
            "target_altitude_ft": cfg.target_altitude_ft,
            "capture_radius_m": cfg.capture_radius_m,
            "max_bank_deg": cfg.max_bank_deg,
            "max_steps": cfg.max_steps,
            "cruise_throttle": cfg.cruise_throttle,
            "elevator_sign": cfg.elevator_sign,
            "heading_gain": cfg.heading_gain,
            "waypoint_scale": cfg.waypoint_scale,
        },
        "scene_results": [{k: v for k, v in r.items() if k != "trace"} for r in results],
        "trace_files": [str(TRACE_DIR / f"f16_teacher_trace_{s}.csv") for s in SCENE_TEMPLATES],
        "recommended_config": {
            "init_altitude_ft": cfg.target_altitude_ft,
            "init_speed_kts": cfg.target_speed_kts,
            "target_speed_kts": cfg.target_speed_kts,
            "capture_radius_m": cfg.capture_radius_m,
            "max_bank_deg": cfg.max_bank_deg,
            "max_steps": cfg.max_steps,
            "heading_gain": cfg.heading_gain,
            "waypoint_scale": cfg.waypoint_scale,
        },
    }
    write_json(OUT_JSON, summary)

    print("=== F-16 AirspeedFirst Teacher ===")
    print(f"Verdict: {verdict}")
    for r in results:
        print(f"  {r['scene']}: captured {r['captured_count']}/{r['total_waypoints']} crash={r['crash']}")
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
