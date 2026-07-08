"""F-16 roll/heading controller diagnostic for north scenarios."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_diagnostic_core import analyze_roll_heading_trace, classify_north_controller_failure  # noqa: E402
from f16_teacher_core import load_best_v1_config, run_f16_teacher_scene  # noqa: E402
from f16_utils import write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_roll_heading_controller_diagnostic.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_roll_heading_controller_diagnostic_summary.json"
PLOT_BANK = ROOT / "outputs" / "plots" / "f16_target_bank_vs_actual_roll_north.png"
PLOT_HDG = ROOT / "outputs" / "plots" / "f16_heading_error_north.png"
PLOT_AIL = ROOT / "outputs" / "plots" / "f16_aileron_command_north.png"

SCENES = ["long_wp_north", "three_wp_north"]


def main() -> int:
    cfg = load_best_v1_config()
    all_trace_rows: list[dict] = []
    scene_summaries: list[dict] = []

    for scene in SCENES:
        res = run_f16_teacher_scene(scene, cfg, init_heading_deg=90.0, collect_trace=True)
        trace = res["trace"]
        analysis = analyze_roll_heading_trace(trace, cfg.max_bank_deg)
        wp_dist = res["waypoints"][0][1] if res["waypoints"] else 4800
        res["waypoint_distance_m"] = wp_dist
        category = classify_north_controller_failure(res, trace, analysis)
        for r in trace:
            row = {
                "scenario": scene,
                "step": r["step"],
                "sim_time_sec": r["sim_time_sec"],
                "target_bank_deg": r.get("target_bank_deg"),
                "roll_deg": r["roll_deg"],
                "bank_error_deg": r.get("target_bank_deg", 0) - r["roll_deg"],
                "heading_error_deg": r.get("heading_error_deg"),
                "aileron_cmd": r.get("aileron_cmd", r.get("aileron_cmd")),
                "aileron_saturated": int(abs(r.get("aileron_cmd", 0)) > 0.45),
            }
            all_trace_rows.append(row)

        scene_summaries.append({
            "scene": scene,
            "captured_count": res["captured_count"],
            "total_waypoints": res["total_waypoints"],
            "failure_category": category,
            **analysis,
        })
        print(f"  {scene}: {category} ({res['captured_count']}/{res['total_waypoints']})")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trace_rows)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"max_bank_deg": cfg.max_bank_deg, "heading_gain": cfg.heading_gain},
        "scene_summaries": scene_summaries,
        "primary_category": scene_summaries[0]["failure_category"] if scene_summaries else "UNKNOWN",
    }
    write_json(OUT_JSON, summary)

    PLOT_BANK.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(SCENES), 1, figsize=(12, 4 * len(SCENES)), sharex=True)
    if len(SCENES) == 1:
        axes = [axes]
    for ax, scene in zip(axes, SCENES):
        st = [r for r in all_trace_rows if r["scenario"] == scene]
        t = [r["sim_time_sec"] for r in st]
        ax.plot(t, [r["target_bank_deg"] for r in st], label="target bank")
        ax.plot(t, [r["roll_deg"] for r in st], label="actual roll")
        ax.set_title(scene)
        ax.legend()
    fig.suptitle("F-16 Target Bank vs Actual Roll (North)")
    fig.tight_layout()
    fig.savefig(PLOT_BANK, dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(len(SCENES), 1, figsize=(12, 4 * len(SCENES)), sharex=True)
    if len(SCENES) == 1:
        axes = [axes]
    for ax, scene in zip(axes, SCENES):
        st = [r for r in all_trace_rows if r["scenario"] == scene]
        ax.plot([r["sim_time_sec"] for r in st], [r["heading_error_deg"] for r in st])
        ax.set_title(f"{scene} heading error")
    fig.suptitle("F-16 Heading Error (North)")
    fig.tight_layout()
    fig.savefig(PLOT_HDG, dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(len(SCENES), 1, figsize=(12, 4 * len(SCENES)), sharex=True)
    if len(SCENES) == 1:
        axes = [axes]
    for ax, scene in zip(axes, SCENES):
        st = [r for r in all_trace_rows if r["scenario"] == scene]
        ax.plot([r["sim_time_sec"] for r in st], [r["aileron_cmd"] for r in st])
        ax.axhline(0.45, color="r", linestyle="--", alpha=0.5)
        ax.axhline(-0.45, color="r", linestyle="--", alpha=0.5)
        ax.set_title(f"{scene} aileron")
    fig.suptitle("F-16 Aileron Command (North)")
    fig.tight_layout()
    fig.savefig(PLOT_AIL, dpi=120)
    plt.close(fig)

    print("=== F-16 Roll/Heading Controller Diagnostic ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
