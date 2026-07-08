"""Mini grid sweep for F-16 teacher config."""

from __future__ import annotations

import csv
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import SCENE_TEMPLATES, run_f16_teacher_scene, score_config_result  # noqa: E402
from f16_utils import F16AircraftConfig, write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_teacher_config_sweep.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_teacher_config_sweep_summary.json"
OUT_BEST = ROOT / "outputs" / "logs" / "f16_teacher_best_config.json"
PLOT_CAPTURE = ROOT / "outputs" / "plots" / "f16_teacher_sweep_capture_by_config.png"
PLOT_DIST = ROOT / "outputs" / "plots" / "f16_teacher_sweep_final_distance.png"

SWEEP = {
    "capture_radius_m": [1000, 1500, 2000],
    "max_bank_deg": [30, 40],
    "target_speed_kts": [300, 350],
    "max_steps": [2500, 4000],
}


def compute_verdict(scene_totals: dict[str, dict]) -> str:
    long_ok = any(
        scene_totals[s]["captured"] >= 1
        for s in scene_totals if s.startswith("long_wp")
    )
    north_cap = sum(scene_totals[s]["captured"] for s in scene_totals if "north" in s)
    north_tot = sum(scene_totals[s]["total"] for s in scene_totals if "north" in s)
    three_full = all(
        scene_totals[s]["captured"] >= scene_totals[s]["total"]
        for s in scene_totals if s.startswith("three_wp")
    )
    if three_full and long_ok and north_cap >= north_tot * 0.67:
        return "F16_READY_FOR_NAV_RL"
    if long_ok or north_cap >= 2:
        return "F16_WAYPOINT_TEACHER_TUNED_PARTIAL"
    return "F16_WAYPOINT_TEACHER_PARTIAL"


def main() -> int:
    keys = list(SWEEP.keys())
    combos = list(itertools.product(*(SWEEP[k] for k in keys)))
    rows: list[dict] = []
    best_score = -1e9
    best_config: dict | None = None
    best_scene_totals: dict | None = None

    print(f"Running {len(combos)} configs x {len(SCENE_TEMPLATES)} scenes = {len(combos)*len(SCENE_TEMPLATES)} runs")

    for combo in combos:
        params = dict(zip(keys, combo))
        cfg = F16AircraftConfig(
            target_speed_kts=params["target_speed_kts"],
            target_altitude_ft=15000.0,
            capture_radius_m=params["capture_radius_m"],
            max_bank_deg=params["max_bank_deg"],
            max_steps=params["max_steps"],
            waypoint_scale="medium",
        )
        total_captured = 0
        total_wps = 0
        total_score = 0.0
        scene_totals: dict[str, dict] = {}
        max_final_dist = 0.0
        any_crash = False

        for scene in SCENE_TEMPLATES:
            res = run_f16_teacher_scene(scene, cfg, collect_trace=False)
            sc = score_config_result(res)
            total_score += sc
            total_captured += res["captured_count"]
            total_wps += res["total_waypoints"]
            max_final_dist = max(max_final_dist, res["final_distance_m"])
            any_crash = any_crash or res["crash"]
            scene_totals[scene] = {
                "captured": res["captured_count"],
                "total": res["total_waypoints"],
            }
            rows.append({
                **params,
                "scene": scene,
                "captured_count": res["captured_count"],
                "total_waypoints": res["total_waypoints"],
                "score": sc,
                "final_distance_m": res["final_distance_m"],
                "crash": res["crash"],
                "max_abs_roll_deg": res["max_abs_roll_deg"],
            })

        if total_score > best_score:
            best_score = total_score
            best_config = params.copy()
            best_scene_totals = scene_totals

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate by config
    agg: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in agg:
            agg[key] = {"captured": 0, "total": 0, "final_dist": [], "params": dict(zip(keys, key))}
        agg[key]["captured"] += row["captured_count"]
        agg[key]["total"] += row["total_waypoints"]
        agg[key]["final_dist"].append(row["final_distance_m"])

    def _avg_dist(vals: list[float]) -> float:
        finite = [v for v in vals if math.isfinite(v)]
        return float(np.mean(finite)) if finite else 0.0

    agg_list = sorted(agg.values(), key=lambda a: a["captured"], reverse=True)
    verdict = compute_verdict(best_scene_totals or {})

    best_payload = {
        "config": {
            **(best_config or {}),
            "target_altitude_ft": 15000.0,
            "waypoint_scale": "medium",
            "heading_gain": 0.9,
            "cruise_throttle": 0.8,
        },
        "score": best_score,
        "scene_totals": best_scene_totals,
        "verdict": verdict,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_BEST, best_payload)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sweep_grid": SWEEP,
        "total_runs": len(rows),
        "best_config": best_payload,
        "verdict": verdict,
        "top_configs": [
            {
                **a["params"],
                "total_captured": a["captured"],
                "total_waypoints": a["total"],
                "avg_final_dist_m": _avg_dist(a["final_dist"]),
            }
            for a in agg_list[:5]
        ],
    }
    write_json(OUT_JSON, summary)

    # Plots
    PLOT_CAPTURE.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"r={a['params']['capture_radius_m']} b={a['params']['max_bank_deg']}\n"
              f"s={a['params']['target_speed_kts']} st={a['params']['max_steps']}"
              for a in agg_list[:16]]
    captures = [a["captured"] for a in agg_list[:16]]
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(range(len(captures)), captures)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("total captured waypoints")
    ax.set_title("F-16 Teacher Sweep: Capture by Config (top 16)")
    fig.tight_layout()
    fig.savefig(PLOT_CAPTURE, dpi=120)
    plt.close(fig)

    avg_dists = [float(np.mean(a["final_dist"])) for a in agg_list[:16]]
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(range(len(avg_dists)), avg_dists)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("avg final distance (m)")
    ax.set_title("F-16 Teacher Sweep: Final Distance (top 16)")
    fig.tight_layout()
    fig.savefig(PLOT_DIST, dpi=120)
    plt.close(fig)

    print("=== F-16 Teacher Config Sweep ===")
    print(f"Verdict: {verdict}")
    print(f"Best config: {best_config}")
    print(f"Best score: {best_score:.2f}")
    if best_scene_totals:
        for s, t in best_scene_totals.items():
            print(f"  {s}: {t['captured']}/{t['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
