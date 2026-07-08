"""North recovery config sweep for F-16 teacher."""

from __future__ import annotations

import argparse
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

from f16_teacher_core import (  # noqa: E402
    config_from_dict,
    run_f16_teacher_scene,
    score_north_recovery_result,
)
from f16_utils import F16AircraftConfig, write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_north_recovery_sweep.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_north_recovery_sweep_summary.json"
OUT_BEST = ROOT / "outputs" / "logs" / "f16_north_recovery_best_config.json"
PLOT_HEAT = ROOT / "outputs" / "plots" / "f16_north_recovery_capture_heatmap.png"
PLOT_DIST = ROOT / "outputs" / "plots" / "f16_north_recovery_final_distance.png"

NORTH_SCENES = ["long_wp_north", "three_wp_north"]

STAGE1_GRID = {
    "target_speed_kts": [275, 300],
    "max_bank_deg": [55, 65],
    "heading_gain": [2.0],
    "capture_radius_m": [2000],
    "max_steps": [6000],
    "waypoint_scale_m": [10000.0],
}

FULL_GRID = {
    "target_speed_kts": [250, 275, 300],
    "max_bank_deg": [45, 55, 65],
    "heading_gain": [1.5, 2.0, 2.5],
    "capture_radius_m": [1500, 2000],
    "max_steps": [4000, 6000],
    "waypoint_scale_m": [6000.0, 10000.0],
}


def build_combos(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def evaluate_combo(params: dict) -> tuple[dict, list[dict]]:
    cfg = F16AircraftConfig(
        target_speed_kts=params["target_speed_kts"],
        target_altitude_ft=15000.0,
        capture_radius_m=params["capture_radius_m"],
        max_bank_deg=params["max_bank_deg"],
        max_steps=params["max_steps"],
        heading_gain=params["heading_gain"],
        waypoint_scale_m=params["waypoint_scale_m"],
        unsafe_max_roll_deg=80.0,
        cruise_throttle=0.8,
    )
    scene_results: list[dict] = []
    total_score = 0.0
    for scene in NORTH_SCENES:
        res = run_f16_teacher_scene(scene, cfg, init_heading_deg=90.0, collect_trace=False)
        sc = score_north_recovery_result(res)
        total_score += sc
        scene_results.append({
            **params,
            "scene": scene,
            "captured_count": res["captured_count"],
            "total_waypoints": res["total_waypoints"],
            "score": sc,
            "final_distance_m": res["final_distance_m"],
            "crash": res["crash"],
            "max_abs_roll_deg": res["max_abs_roll_deg"],
        })
    return {"params": params, "total_score": total_score, "scene_results": scene_results}, scene_results


def compute_verdict(long_cap: int, three_cap: int, crash: bool) -> str:
    if crash:
        return "F16_WAYPOINT_TEACHER_TUNED_PARTIAL"
    if long_cap >= 1 and three_cap >= 1:
        if three_cap >= 2:
            return "F16_NORTH_RECOVERY_PARTIAL"
        return "F16_NORTH_RECOVERY_PARTIAL"
    if long_cap >= 1 or three_cap >= 1:
        return "F16_NORTH_RECOVERY_PARTIAL"
    return "F16_WAYPOINT_TEACHER_TUNED_PARTIAL"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run full grid (stage 2)")
    args = parser.parse_args()

    grid = FULL_GRID if args.full else STAGE1_GRID
    combos = build_combos(grid)
    print(f"North recovery sweep: {len(combos)} configs x {len(NORTH_SCENES)} scenes")

    rows: list[dict] = []
    best_score = -1e9
    best_params: dict | None = None
    best_totals: dict[str, dict] = {}

    for params in combos:
        agg, scene_rows = evaluate_combo(params)
        rows.extend(scene_rows)
        long_r = next(r for r in scene_rows if r["scene"] == "long_wp_north")
        three_r = next(r for r in scene_rows if r["scene"] == "three_wp_north")
        if agg["total_score"] > best_score:
            best_score = agg["total_score"]
            best_params = params
            best_totals = {
                "long_wp_north": {"captured": long_r["captured_count"], "total": long_r["total_waypoints"]},
                "three_wp_north": {"captured": three_r["captured_count"], "total": three_r["total_waypoints"]},
            }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    long_cap = best_totals.get("long_wp_north", {}).get("captured", 0)
    three_cap = best_totals.get("three_wp_north", {}).get("captured", 0)
    any_crash = any(
        r["crash"] for r in rows
        if best_params and all(r[k] == best_params[k] for k in best_params)
    )
    verdict = compute_verdict(long_cap, three_cap, any_crash)
    pass_target = long_cap >= 1 and three_cap >= 1

    best_payload = {
        "config": {**(best_params or {}), "target_altitude_ft": 15000.0, "cruise_throttle": 0.8, "unsafe_max_roll_deg": 80.0},
        "score": best_score,
        "scene_totals": best_totals,
        "verdict": verdict,
        "pass_target": pass_target,
        "strong_target": long_cap >= 1 and three_cap >= 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUT_BEST, best_payload)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "grid": grid,
        "total_runs": len(rows),
        "best": best_payload,
        "verdict": verdict,
    }
    write_json(OUT_JSON, summary)

    # Heatmap: capture by bank x speed (aggregate)
    agg_map: dict[tuple, int] = {}
    for r in rows:
        key = (r["max_bank_deg"], r["target_speed_kts"])
        agg_map[key] = agg_map.get(key, 0) + r["captured_count"]
    banks = sorted({k[0] for k in agg_map})
    speeds = sorted({k[1] for k in agg_map})
    mat = np.zeros((len(banks), len(speeds)))
    for i, b in enumerate(banks):
        for j, s in enumerate(speeds):
            mat[i, j] = agg_map.get((b, s), 0)

    PLOT_HEAT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(speeds)))
    ax.set_xticklabels(speeds)
    ax.set_yticks(range(len(banks)))
    ax.set_yticklabels(banks)
    ax.set_xlabel("target_speed_kts")
    ax.set_ylabel("max_bank_deg")
    ax.set_title("F-16 North Recovery: Total Captures")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOT_HEAT, dpi=120)
    plt.close(fig)

    by_config: dict[tuple, list[float]] = {}
    for r in rows:
        key = tuple(r[k] for k in ("target_speed_kts", "max_bank_deg", "heading_gain", "capture_radius_m"))
        fd = r["final_distance_m"]
        if math.isfinite(fd):
            by_config.setdefault(key, []).append(fd)
    labels = [f"s={k[0]} b={k[1]}" for k in sorted(by_config.keys())[:12]]
    dists = [float(np.mean(by_config[k])) for k in sorted(by_config.keys())[:12]]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(dists)), dists)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("avg final distance (m)")
    ax.set_title("F-16 North Recovery Final Distance")
    fig.tight_layout()
    fig.savefig(PLOT_DIST, dpi=120)
    plt.close(fig)

    print("=== F-16 North Recovery Sweep ===")
    print(f"Verdict: {verdict}")
    print(f"Best: {best_params}")
    print(f"  long_wp_north: {long_cap}/1")
    print(f"  three_wp_north: {three_cap}/3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
