"""F-16 throttle response steady-state test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_utils import (  # noqa: E402
    F16IC,
    read_telemetry_row,
    safe_get,
    set_neutral_controls,
    setup_f16_airborne,
    write_json,
)

OUT_JSON = ROOT / "outputs" / "logs" / "f16_throttle_response_summary.json"
OUT_PLOT = ROOT / "outputs" / "plots" / "f16_throttle_response.png"
THROTTLE_LEVELS = [0.0, 0.3, 0.6, 1.0]
HOLD_STEPS = 400


def run_throttle_hold(throttle: float) -> dict:
    ic = F16IC(altitude_ft=15000.0, speed_kts=350.0, heading_deg=90.0)
    fdm, lat0, lon0 = setup_f16_airborne(ic, throttle=0.8)
    trace: list[dict] = []

    for step in range(1, HOLD_STEPS + 1):
        set_neutral_controls(fdm, throttle=throttle)
        fdm.run()
        row = read_telemetry_row(fdm, step, lat0, lon0, extra={"throttle_hold": throttle})
        trace.append(row)

    speed_start = trace[0]["speed_kts"]
    speed_end = trace[-1]["speed_kts"]
    alt_start = trace[0]["altitude_ft"]
    alt_end = trace[-1]["altitude_ft"]
    n2_end = trace[-1]["n2"]
    thrust_end = trace[-1]["thrust_lbs"]

    return {
        "throttle": throttle,
        "hold_steps": HOLD_STEPS,
        "speed_start_kts": speed_start,
        "speed_end_kts": speed_end,
        "speed_delta_kts": speed_end - speed_start,
        "altitude_start_ft": alt_start,
        "altitude_end_ft": alt_end,
        "altitude_delta_ft": alt_end - alt_start,
        "n2_end": n2_end,
        "thrust_end_lbs": thrust_end,
        "trace": trace,
    }


def main() -> int:
    results: list[dict] = []
    plot_traces: dict[float, list[dict]] = {}
    for thr in THROTTLE_LEVELS:
        res = run_throttle_hold(thr)
        trace = res.pop("trace")
        plot_traces[thr] = trace
        res["trace_len"] = len(trace)
        results.append(res)
        print(f"  throttle={thr}: speed {res['speed_start_kts']:.1f} -> {res['speed_end_kts']:.1f} kts, "
              f"n2={res['n2_end']:.1f}, thrust={res['thrust_end_lbs']:.0f} lbs")

    speed_spread = max(r["speed_end_kts"] for r in results) - min(r["speed_end_kts"] for r in results)
    thrust_spread = max(r["thrust_end_lbs"] for r in results) - min(r["thrust_end_lbs"] for r in results)
    if speed_spread > 15 and thrust_spread > 100:
        verdict = "F16_THROTTLE_CONTROLS_ENGINE"
    elif speed_spread > 5:
        verdict = "F16_THROTTLE_PARTIAL_EFFECT"
    else:
        verdict = "F16_THROTTLE_UNCLEAR"

    summary = {
        "verdict": verdict,
        "throttle_levels": THROTTLE_LEVELS,
        "hold_steps": HOLD_STEPS,
        "ic": {"altitude_ft": 15000, "speed_kts": 350, "heading_deg": 90},
        "results": results,
        "speed_spread_kts": speed_spread,
        "thrust_spread_lbs": thrust_spread,
    }
    write_json(OUT_JSON, summary)

    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for thr in THROTTLE_LEVELS:
        trace = plot_traces[thr]
        t = [r["sim_time_sec"] for r in trace]
        axes[0, 0].plot(t, [r["speed_kts"] for r in trace], label=f"thr={thr}")
        axes[0, 1].plot(t, [r["altitude_ft"] for r in trace], label=f"thr={thr}")
        axes[1, 0].plot(t, [r["n2"] for r in trace], label=f"thr={thr}")
        axes[1, 1].plot(t, [r["thrust_lbs"] for r in trace], label=f"thr={thr}")

    axes[0, 0].set_title("Speed vs time")
    axes[0, 1].set_title("Altitude vs time")
    axes[1, 0].set_title("N2 vs time")
    axes[1, 1].set_title("Thrust vs time")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle("F-16 Throttle Response")
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=120)
    plt.close(fig)

    print(f"=== F-16 Throttle Response ===")
    print(f"Verdict: {verdict}")
    print(f"Speed spread: {speed_spread:.1f} kts, Thrust spread: {thrust_spread:.0f} lbs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
