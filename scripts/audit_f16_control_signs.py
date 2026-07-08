"""Audit F-16 control surface sign conventions."""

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
    read_telemetry_row,
    set_neutral_controls,
    setup_f16_airborne,
    write_json,
)

OUT_CSV = ROOT / "outputs" / "logs" / "f16_control_sign_audit.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_control_sign_audit_summary.json"
PLOT_PITCH = ROOT / "outputs" / "plots" / "f16_control_sign_pitch_response.png"
PLOT_ROLL = ROOT / "outputs" / "plots" / "f16_control_sign_roll_response.png"
PLOT_THR = ROOT / "outputs" / "plots" / "f16_control_sign_throttle_response.png"

PULSE_TESTS = (
    ("elevator_pos", "fcs/elevator-cmd-norm", 0.2),
    ("elevator_neg", "fcs/elevator-cmd-norm", -0.2),
    ("aileron_pos", "fcs/aileron-cmd-norm", 0.2),
    ("aileron_neg", "fcs/aileron-cmd-norm", -0.2),
    ("rudder_pos", "fcs/rudder-cmd-norm", 0.2),
    ("rudder_neg", "fcs/rudder-cmd-norm", -0.2),
    ("throttle_low", "fcs/throttle-cmd-norm", 0.3),
    ("throttle_high", "fcs/throttle-cmd-norm", 1.0),
)

PULSE_STEPS = 80
SETTLE_STEPS = 40


def run_pulse(test_name: str, prop: str, value: float) -> tuple[dict, list[dict]]:
    ic = F16IC(altitude_ft=15000, speed_kts=350, heading_deg=90)
    fdm, lat0, lon0 = setup_f16_airborne(ic, throttle=0.8)
    trace: list[dict] = []
    for step in range(1, SETTLE_STEPS + 1):
        fdm.run()
        trace.append(read_telemetry_row(fdm, step, lat0, lon0, {"phase": "settle", "test": test_name}))
    before = trace[-1]
    fdm.set_property_value(prop, float(value))
    for step in range(SETTLE_STEPS + 1, SETTLE_STEPS + PULSE_STEPS + 1):
        fdm.run()
        trace.append(read_telemetry_row(fdm, step, lat0, lon0, {"phase": "pulse", "test": test_name}))
    after = trace[-1]
    fdm.set_property_value(prop, 0.0 if "throttle" not in prop else 0.8)
    for step in range(SETTLE_STEPS + PULSE_STEPS + 1, SETTLE_STEPS + 2 * PULSE_STEPS + 1):
        fdm.run()
        trace.append(read_telemetry_row(fdm, step, lat0, lon0, {"phase": "recover", "test": test_name}))

    summary = {
        "test": test_name,
        "property": prop,
        "cmd_value": value,
        "delta_pitch_deg": after["pitch_deg"] - before["pitch_deg"],
        "delta_roll_deg": after["roll_deg"] - before["roll_deg"],
        "delta_heading_deg": (after["heading_deg"] - before["heading_deg"] + 180) % 360 - 180,
        "delta_speed_kts": after["speed_kts"] - before["speed_kts"],
        "delta_thrust_lbs": after["thrust_lbs"] - before["thrust_lbs"],
    }
    return summary, trace


def interpret_signs(rows: list[dict]) -> dict[str, str]:
    by_test = {r["test"]: r for r in rows}
    elev_pos = by_test.get("elevator_pos", {})
    elev_neg = by_test.get("elevator_neg", {})
    ail_pos = by_test.get("aileron_pos", {})
    ail_neg = by_test.get("aileron_neg", {})
    rud_pos = by_test.get("rudder_pos", {})
    thr_low = by_test.get("throttle_low", {})
    thr_high = by_test.get("throttle_high", {})

    def pitch_interp(dp_pos: float) -> str:
        if dp_pos < -0.5:
            return "positive_cmd_pitch_down"
        if dp_pos > 0.5:
            return "positive_cmd_pitch_up"
        return "weak_or_fbw_masked"

    return {
        "elevator": pitch_interp(elev_pos.get("delta_pitch_deg", 0)),
        "aileron": "positive_cmd_positive_roll" if ail_pos.get("delta_roll_deg", 0) > 1 else "unclear",
        "rudder": "positive_cmd_yaw_effect_observed" if abs(rud_pos.get("delta_heading_deg", 0)) > 0.05 else "weak",
        "throttle": "higher_throttle_higher_speed" if thr_high.get("delta_speed_kts", 0) > thr_low.get("delta_speed_kts", 0) else "unclear",
    }


def save_plots(all_trace: list[dict], summaries: list[dict]) -> None:
    PLOT_PITCH.parent.mkdir(parents=True, exist_ok=True)
    elev = [r for r in all_trace if "elevator" in r.get("test", "")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in ("elevator_pos", "elevator_neg"):
        sub = [r for r in elev if r.get("test") == name]
        ax.plot([r["sim_time_sec"] for r in sub], [r["pitch_deg"] for r in sub], label=name)
    ax.set_title("F-16 Elevator Pulse Pitch Response")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PITCH, dpi=120)
    plt.close(fig)

    ail = [r for r in all_trace if "aileron" in r.get("test", "")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in ("aileron_pos", "aileron_neg"):
        sub = [r for r in ail if r.get("test") == name]
        ax.plot([r["sim_time_sec"] for r in sub], [r["roll_deg"] for r in sub], label=name)
    ax.set_title("F-16 Aileron Pulse Roll Response")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_ROLL, dpi=120)
    plt.close(fig)

    thr = [r for r in all_trace if "throttle" in r.get("test", "")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in ("throttle_low", "throttle_high"):
        sub = [r for r in thr if r.get("test") == name]
        ax.plot([r["sim_time_sec"] for r in sub], [r["speed_kts"] for r in sub], label=name)
    ax.set_title("F-16 Throttle Speed Response")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_THR, dpi=120)
    plt.close(fig)


def main() -> int:
    smoke = ROOT / "outputs" / "logs" / "f16_smoke_summary.json"
    if smoke.exists():
        with smoke.open(encoding="utf-8") as handle:
            if json.load(handle).get("verdict") != "F16_SMOKE_PASS":
                print("Smoke not PASS — skipping control audit")
                return 1

    summaries: list[dict] = []
    all_trace: list[dict] = []
    for test_name, prop, val in PULSE_TESTS:
        summary, trace = run_pulse(test_name, prop, val)
        summaries.append(summary)
        all_trace.extend(trace)

    signs = interpret_signs(summaries)
    passed = signs["elevator"] != "unclear" and signs["aileron"] != "unclear"
    verdict = "F16_CONTROL_SIGN_PASS" if passed else "FAIL"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    write_json(OUT_JSON, {
        "verdict": verdict,
        "control_signs": signs,
        "pulse_summaries": summaries,
        "plots": {
            "pitch": str(PLOT_PITCH),
            "roll": str(PLOT_ROLL),
            "throttle": str(PLOT_THR),
        },
    })
    save_plots(all_trace, summaries)

    print(f"=== F-16 Control Sign Audit ===")
    print(f"Verdict: {verdict}")
    print(f"Signs: {signs}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
