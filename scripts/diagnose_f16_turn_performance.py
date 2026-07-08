"""F-16 fixed-bank turn performance diagnostic."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_diagnostic_core import run_fixed_bank_turn  # noqa: E402
from f16_utils import write_json  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_turn_performance.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_turn_performance_summary.json"
PLOT_RATE = ROOT / "outputs" / "plots" / "f16_turn_heading_rate_by_bank.png"
PLOT_RADIUS = ROOT / "outputs" / "plots" / "f16_turn_radius_by_speed_bank.png"
PLOT_TRACK = ROOT / "outputs" / "plots" / "f16_turn_bank_tracking.png"

SPEEDS = [250, 300, 350]
BANKS = [20, 30, 40, 50, 60]
DIRECTIONS = ["left", "right"]


def main() -> int:
    rows: list[dict] = []
    for speed in SPEEDS:
        for bank in BANKS:
            for direction in DIRECTIONS:
                res = run_fixed_bank_turn(speed, bank, direction)
                res.pop("trace", None)
                rows.append(res)
                print(f"  {speed}kts bank={bank} {direction}: hdg_chg={res['heading_change_deg']:.1f} "
                      f"R={res['estimated_turn_radius_m']:.0f}m dist90={res['distance_to_turn_90deg_m']}")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    left_rows = [r for r in rows if r["direction"] == "left"]
    best_90 = min(
        (r for r in left_rows if np.isfinite(r.get("distance_to_turn_90deg_m", float("nan")))),
        key=lambda r: r["distance_to_turn_90deg_m"],
        default=None,
    )
    rec_bank = 40
    rec_speed = 275
    candidates = [r for r in left_rows if r["commanded_bank_deg"] in (30, 40, 50) and not r["unsafe"]]
    if candidates:
        best = min(candidates, key=lambda r: r.get("distance_to_turn_90deg_m", 1e9))
        rec_bank = int(best["commanded_bank_deg"])
        rec_speed = int(best["speed_kts"])

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "recommended_max_bank_deg": rec_bank,
        "recommended_target_speed_kts": rec_speed,
        "best_90deg_turn": best_90,
        "north_wp_distances_m": {"medium_long": 4800, "long_scale": 8000},
        "north_geometry_note": (
            f"90deg turn at {rec_speed}kts/{rec_bank}deg bank needs ~"
            f"{best_90['distance_to_turn_90deg_m']:.0f}m" if best_90 else "n/a"
        ),
        "rows": rows,
    }
    write_json(OUT_JSON, summary)

    PLOT_RATE.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for speed in SPEEDS:
        subset = [r for r in left_rows if r["speed_kts"] == speed]
        ax.plot(
            [r["commanded_bank_deg"] for r in subset],
            [r["heading_rate_deg_s"] for r in subset],
            marker="o", label=f"{speed} kts",
        )
    ax.set_xlabel("commanded bank (deg)")
    ax.set_ylabel("heading rate (deg/s)")
    ax.set_title("F-16 Turn Heading Rate by Bank")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_RATE, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for speed in SPEEDS:
        subset = [r for r in left_rows if r["speed_kts"] == speed]
        ax.plot(
            [r["commanded_bank_deg"] for r in subset],
            [r["estimated_turn_radius_m"] for r in subset],
            marker="o", label=f"{speed} kts",
        )
    ax.axhline(4800, color="gray", linestyle="--", label="long_wp_north medium (4800m)")
    ax.axhline(8000, color="red", linestyle="--", label="long_wp_north long (8000m)")
    ax.set_xlabel("commanded bank (deg)")
    ax.set_ylabel("turn radius (m)")
    ax.set_title("F-16 Turn Radius by Speed/Bank")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_RADIUS, dpi=120)
    plt.close(fig)


    # Bank tracking: one representative run
    sample = run_fixed_bank_turn(300, 40, "left")
    trace = sample.pop("trace")
    fig, ax = plt.subplots(figsize=(10, 5))
    t = [r["sim_time_sec"] for r in trace]
    ax.plot(t, [r["target_roll_deg"] for r in trace], label="target")
    ax.plot(t, [r["roll_deg"] for r in trace], label="actual")
    ax.set_xlabel("sim time (s)")
    ax.set_ylabel("roll (deg)")
    ax.set_title("F-16 Bank Tracking (300kts, 40deg left)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_TRACK, dpi=120)
    plt.close(fig)

    print("=== F-16 Turn Performance ===")
    print(f"Recommended: bank={rec_bank}, speed={rec_speed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
