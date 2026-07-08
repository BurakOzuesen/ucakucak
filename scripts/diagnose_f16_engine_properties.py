"""F-16 engine/throttle property discovery diagnostic."""

from __future__ import annotations

import csv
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

from f16_utils import (  # noqa: E402
    F16IC,
    create_fdm,
    load_f16,
    read_telemetry_row,
    safe_get,
    set_initial_condition,
    set_neutral_controls,
    setup_f16_airborne,
    start_jet_engine,
    write_json,
)

OUT_CATALOG = ROOT / "outputs" / "logs" / "f16_engine_property_catalog.txt"
OUT_CSV = ROOT / "outputs" / "logs" / "f16_engine_property_diagnostic.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_engine_property_summary.json"
OUT_PLOT = ROOT / "outputs" / "plots" / "f16_engine_property_response.png"

KEYWORDS = (
    "throttle", "thrust", "n1", "n2", "rpm", "fuel", "engine",
    "turbine", "nozzle", "afterburner", "starter", "running", "cutoff",
)

THROTTLE_WRITE_CANDIDATES = [
    "fcs/throttle-cmd-norm",
    "fcs/throttle-cmd-norm[0]",
    "propulsion/engine/throttle-cmd-norm",
    "propulsion/engine[0]/throttle-cmd-norm",
    "propulsion/engine[0]/throttle-cmd-norm[0]",
]

READ_CANDIDATES = [
    "fcs/throttle-cmd-norm",
    "fcs/throttle-pos-norm",
    "propulsion/engine[0]/throttle-cmd-norm",
    "propulsion/engine[0]/thrust-lbs",
    "propulsion/engine/thrust-lbs",
    "propulsion/engine[0]/n1",
    "propulsion/engine[0]/n2",
    "propulsion/engine/n1",
    "propulsion/engine/n2",
    "propulsion/starter_cmd",
    "propulsion/cutoff_cmd",
]

THROTTLE_LEVELS = [0.0, 0.3, 0.6, 1.0]
HOLD_STEPS = 400


def scan_catalog() -> list[str]:
    fdm = create_fdm()
    load_f16(fdm)
    set_initial_condition(fdm, F16IC())
    try:
        catalog = fdm.get_property_catalog()
    except Exception:
        catalog = []
    matched = sorted({p for p in catalog for kw in KEYWORDS if kw in p.lower()})
    extra: set[str] = set()
    for kw in KEYWORDS:
        try:
            result = fdm.query_property_catalog(kw)
            if result:
                for line in result.strip().splitlines():
                    extra.add(line.strip())
        except Exception:
            pass
    return sorted(set(matched) | extra)


def probe_readable(props: list[str]) -> dict[str, float]:
    fdm = create_fdm()
    load_f16(fdm)
    set_initial_condition(fdm, F16IC())
    start_jet_engine(fdm, throttle=0.8)
    out: dict[str, float] = {}
    for prop in props:
        val = safe_get(fdm, prop)
        if math.isfinite(val):
            out[prop] = val
    return out


def run_throttle_candidate(write_prop: str, throttle: float) -> dict:
    ic = F16IC(altitude_ft=15000.0, speed_kts=350.0, heading_deg=90.0)
    fdm, lat0, lon0 = setup_f16_airborne(ic, throttle=0.8)
    trace: list[dict] = []
    writable = True
    try:
        fdm.set_property_value(write_prop, float(throttle))
    except Exception:
        writable = False

    for step in range(1, HOLD_STEPS + 1):
        if writable:
            try:
                fdm.set_property_value(write_prop, float(throttle))
            except Exception:
                pass
        set_neutral_controls(fdm, throttle=throttle if write_prop == "fcs/throttle-cmd-norm" else 0.8)
        fdm.run()
        row = read_telemetry_row(fdm, step, lat0, lon0, extra={"throttle_hold": throttle})
        row["write_prop"] = write_prop
        row["writable"] = writable
        for rp in READ_CANDIDATES:
            row[f"read_{rp.replace('/', '_')}"] = safe_get(fdm, rp)
        trace.append(row)

    return {
        "write_prop": write_prop,
        "throttle": throttle,
        "writable": writable,
        "speed_start_kts": trace[0]["speed_kts"],
        "speed_end_kts": trace[-1]["speed_kts"],
        "speed_delta_kts": trace[-1]["speed_kts"] - trace[0]["speed_kts"],
        "thrust_start_lbs": trace[0]["thrust_lbs"],
        "thrust_end_lbs": trace[-1]["thrust_lbs"],
        "thrust_delta_lbs": trace[-1]["thrust_lbs"] - trace[0]["thrust_lbs"],
        "n2_start": trace[0]["n2"],
        "n2_end": trace[-1]["n2"],
        "n2_delta": trace[-1]["n2"] - trace[0]["n2"],
        "trace": trace,
    }


def compute_verdict(rows: list[dict], readable: dict[str, float]) -> str:
    best = [r for r in rows if r["write_prop"] == "fcs/throttle-cmd-norm"]
    if not best:
        return "F16_THROTTLE_UNCLEAR"
    speed_spread = max(r["speed_end_kts"] for r in best) - min(r["speed_end_kts"] for r in best)
    thrust_spread = max(r["thrust_end_lbs"] for r in best) - min(r["thrust_end_lbs"] for r in best)
    n2_spread = max(r["n2_end"] for r in best) - min(r["n2_end"] for r in best)
    max_thrust = max(r["thrust_end_lbs"] for r in best)

    if speed_spread > 10 and (thrust_spread > 100 or n2_spread > 5):
        return "F16_THROTTLE_CONTROL_CONFIRMED"
    if n2_spread > 2 and max_thrust < 50:
        return "F16_ENGINE_IDLE_ONLY"
    if "propulsion/engine[0]/thrust-lbs" in readable and thrust_spread < 10 and speed_spread < 5:
        return "F16_THROTTLE_PROPERTY_FOUND_BUT_THRUST_UNREADABLE"
    return "F16_THROTTLE_UNCLEAR"


def main() -> int:
    catalog = scan_catalog()
    OUT_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    OUT_CATALOG.write_text("\n".join(catalog) + "\n", encoding="utf-8")

    all_props = sorted(set(THROTTLE_WRITE_CANDIDATES + READ_CANDIDATES + catalog[:50]))
    readable = probe_readable(all_props)

    rows: list[dict] = []
    plot_traces: dict[tuple[str, float], list] = {}
    for write_prop in THROTTLE_WRITE_CANDIDATES:
        for thr in THROTTLE_LEVELS:
            res = run_throttle_candidate(write_prop, thr)
            trace = res.pop("trace")
            plot_traces[(write_prop, thr)] = trace
            rows.append(res)
            print(f"  {write_prop} thr={thr}: d_speed={res['speed_delta_kts']:.2f} "
                  f"d_thrust={res['thrust_delta_lbs']:.0f} d_n2={res['n2_delta']:.1f}")

    flat_rows = [{k: v for k, v in r.items()} for r in rows]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    verdict = compute_verdict(rows, readable)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "catalog_count": len(catalog),
        "readable_at_startup": readable,
        "throttle_write_candidates": THROTTLE_WRITE_CANDIDATES,
        "results": flat_rows,
    }
    write_json(OUT_JSON, summary)

    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for thr in THROTTLE_LEVELS:
        trace = plot_traces.get(("fcs/throttle-cmd-norm", thr), [])
        if not trace:
            continue
        t = [r["sim_time_sec"] for r in trace]
        axes[0, 0].plot(t, [r["speed_kts"] for r in trace], label=f"thr={thr}")
        axes[0, 1].plot(t, [r["altitude_ft"] for r in trace], label=f"thr={thr}")
        axes[1, 0].plot(t, [r["n2"] for r in trace], label=f"thr={thr}")
        axes[1, 1].plot(t, [r["thrust_lbs"] for r in trace], label=f"thr={thr}")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle("F-16 Engine Property Response (fcs/throttle-cmd-norm)")
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=120)
    plt.close(fig)

    print(f"=== F-16 Engine Properties ===\nVerdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
