"""F-16 JSBSim neutral flight smoke test."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_utils import (  # noqa: E402
    F16IC,
    create_fdm,
    is_unsafe,
    load_f16,
    read_telemetry_row,
    set_initial_condition,
    set_neutral_controls,
    start_jet_engine,
    write_json,
)

OUT_CSV = ROOT / "outputs" / "logs" / "f16_smoke_test.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_smoke_summary.json"
PLOT_SPEED = ROOT / "outputs" / "plots" / "f16_smoke_speed_altitude.png"
PLOT_ATT = ROOT / "outputs" / "plots" / "f16_smoke_pitch_roll.png"
PLOT_CMD = ROOT / "outputs" / "plots" / "f16_smoke_commands.png"

IC_CANDIDATES = (
    F16IC(altitude_ft=10000, speed_kts=300, heading_deg=90),
    F16IC(altitude_ft=15000, speed_kts=350, heading_deg=90),
    F16IC(altitude_ft=20000, speed_kts=400, heading_deg=90),
)
STEPS = 1500


def run_ic_trial(ic: F16IC) -> tuple[list[dict], dict]:
    fdm = create_fdm()
    if not load_f16(fdm):
        raise RuntimeError("load_model failed")
    set_initial_condition(fdm, ic)
    engine_info = start_jet_engine(fdm, throttle=0.8)
    set_neutral_controls(fdm, throttle=0.8)
    lat0 = fdm.get_property_value("position/lat-gc-deg")
    lon0 = fdm.get_property_value("position/long-gc-deg")
    rows: list[dict] = []
    unsafe = False
    for step in range(1, STEPS + 1):
        fdm.run()
        row = read_telemetry_row(fdm, step, lat0, lon0)
        row["ic_alt_ft"] = ic.altitude_ft
        row["ic_speed_kts"] = ic.speed_kts
        rows.append(row)
        if is_unsafe(row):
            unsafe = True
            row["unsafe"] = 1
            break
    stats = {
        "ic": {"altitude_ft": ic.altitude_ft, "speed_kts": ic.speed_kts, "heading_deg": ic.heading_deg},
        "engine_info": engine_info,
        "steps_run": len(rows),
        "unsafe": unsafe,
        "min_speed_kts": min(r["speed_kts"] for r in rows),
        "min_altitude_ft": min(r["altitude_ft"] for r in rows),
        "max_abs_roll_deg": max(abs(r["roll_deg"]) for r in rows),
        "max_abs_pitch_deg": max(abs(r["pitch_deg"]) for r in rows),
        "stable_score": len(rows) if not unsafe else 0,
    }
    return rows, stats


def save_plots(rows: list[dict]) -> None:
    t = [r["sim_time_sec"] for r in rows]
    PLOT_SPEED.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(t, [r["speed_kts"] for r in rows], label="speed_kts")
    ax1.set_ylabel("Speed (kts)")
    ax2 = ax1.twinx()
    ax2.plot(t, [r["altitude_ft"] for r in rows], color="orange", label="altitude_ft")
    ax2.set_ylabel("Altitude (ft)")
    ax1.set_xlabel("sim_time_sec")
    ax1.set_title("F-16 Smoke: Speed & Altitude")
    fig.tight_layout()
    fig.savefig(PLOT_SPEED, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, [r["pitch_deg"] for r in rows], label="pitch_deg")
    ax.plot(t, [r["roll_deg"] for r in rows], label="roll_deg")
    ax.set_xlabel("sim_time_sec")
    ax.set_title("F-16 Smoke: Pitch & Roll")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_ATT, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, [r["throttle_cmd"] for r in rows], label="throttle")
    ax.plot(t, [r["elevator_cmd"] for r in rows], label="elevator")
    ax.plot(t, [r["aileron_cmd"] for r in rows], label="aileron")
    ax.plot(t, [r["rudder_cmd"] for r in rows], label="rudder")
    ax.set_xlabel("sim_time_sec")
    ax.set_title("F-16 Smoke: Commands")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_CMD, dpi=120)
    plt.close(fig)


def main() -> int:
    inv = ROOT / "outputs" / "logs" / "f16_model_inventory.json"
    if inv.exists():
        with inv.open(encoding="utf-8") as handle:
            if not json.load(handle).get("f16_model_available"):
                print("F16_MODEL_NOT_FOUND — skipping smoke test")
                return 1

    best_rows: list[dict] = []
    best_stats: dict | None = None
    all_stats: list[dict] = []
    for ic in IC_CANDIDATES:
        rows, stats = run_ic_trial(ic)
        all_stats.append(stats)
        if best_stats is None or stats["stable_score"] > best_stats["stable_score"]:
            best_stats = stats
            best_rows = rows

    assert best_stats is not None
    passed = (
        best_stats["steps_run"] >= 300
        and not best_stats["unsafe"]
        and best_stats["engine_info"]["n2_after_start"] >= 15.0
    )
    verdict = "F16_SMOKE_PASS" if passed else "F16_LOAD_FAIL"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(best_rows[0].keys()))
        writer.writeheader()
        writer.writerows(best_rows)

    summary = {
        "verdict": verdict,
        "stable_ic": best_stats["ic"],
        "all_ic_trials": all_stats,
        "engine_thrust_lbs": best_stats["engine_info"].get("thrust_lbs"),
        "n2_after_start": best_stats["engine_info"].get("n2_after_start"),
        "neutral_flight_steps": best_stats["steps_run"],
        "unsafe": best_stats["unsafe"],
        "min_speed_kts": best_stats["min_speed_kts"],
        "min_altitude_ft": best_stats["min_altitude_ft"],
        "plots": {
            "speed_altitude": str(PLOT_SPEED),
            "pitch_roll": str(PLOT_ATT),
            "commands": str(PLOT_CMD),
        },
    }
    write_json(OUT_JSON, summary)
    save_plots(best_rows)

    print(f"=== F-16 Smoke Test ===")
    print(f"Verdict: {verdict}")
    print(f"Stable IC: {best_stats['ic']}")
    print(f"Steps: {best_stats['steps_run']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
