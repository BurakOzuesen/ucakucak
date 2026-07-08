"""F-16 diagnostic helpers: fixed-bank turns, roll/heading trace analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from f16_utils import F16IC, is_unsafe, read_telemetry_row, set_neutral_controls, setup_f16_airborne

KTS_TO_MPS = 0.514444
G_MPS2 = 9.80665


def run_fixed_bank_turn(
    speed_kts: float,
    bank_deg: float,
    direction: str,
    altitude_ft: float = 10000.0,
    duration_steps: int = 5400,
    cruise_throttle: float = 0.8,
) -> dict[str, Any]:
    sign = -1.0 if direction == "left" else 1.0
    target_roll = sign * abs(bank_deg)
    ic = F16IC(altitude_ft=altitude_ft, speed_kts=speed_kts, heading_deg=90.0)
    fdm, lat0, lon0 = setup_f16_airborne(ic, throttle=cruise_throttle)
    trace: list[dict] = []
    heading_start = None
    prev_x = prev_y = None
    path_len = 0.0
    aileron_saturated = 0
    elevator_saturated = 0
    rudder_saturated = 0
    min_speed = 9999.0
    max_speed = 0.0
    min_alt = 9999.0
    max_pitch = 0.0
    max_roll = 0.0
    unsafe = False

    for step in range(1, duration_steps + 1):
        row = read_telemetry_row(fdm, step, lat0, lon0)
        roll = row["roll_deg"]
        pitch = row["pitch_deg"]
        alt_err = altitude_ft - row["altitude_ft"]
        pitch_cmd = float(np.clip(alt_err * 0.002, -4.0, 4.0))
        elevator = float(np.clip((pitch_cmd - pitch) * -0.04, -0.35, 0.35))
        aileron = float(np.clip((target_roll - roll) * 0.06, -0.5, 0.5))
        fdm.set_property_value("fcs/aileron-cmd-norm", aileron)
        fdm.set_property_value("fcs/elevator-cmd-norm", elevator)
        fdm.set_property_value("fcs/rudder-cmd-norm", 0.0)
        fdm.set_property_value("fcs/throttle-cmd-norm", cruise_throttle)
        fdm.run()
        post = read_telemetry_row(
            fdm, step, lat0, lon0,
            extra={
                "target_roll_deg": target_roll,
                "aileron_cmd": aileron,
                "elevator_cmd": elevator,
            },
        )
        trace.append(post)
        if heading_start is None:
            heading_start = post["heading_deg"]
        if prev_x is not None:
            path_len += math.hypot(post["x_m"] - prev_x, post["y_m"] - prev_y)
        prev_x, prev_y = post["x_m"], post["y_m"]
        if abs(aileron) > 0.45:
            aileron_saturated += 1
        if abs(elevator) > 0.30:
            elevator_saturated += 1
        min_speed = min(min_speed, post["speed_kts"])
        max_speed = max(max_speed, post["speed_kts"])
        min_alt = min(min_alt, post["altitude_ft"])
        max_pitch = max(max_pitch, abs(post["pitch_deg"]))
        max_roll = max(max_roll, abs(post["roll_deg"]))
        if is_unsafe(post, min_alt_ft=3000, min_speed_kts=120, max_roll_deg=75):
            unsafe = True
            break

    turn_metrics = estimate_turn_metrics(trace, heading_start or 90.0)
    rolls = [abs(r["roll_deg"]) for r in trace]
    return {
        "speed_kts": speed_kts,
        "commanded_bank_deg": bank_deg,
        "direction": direction,
        "achieved_avg_bank_deg": float(np.mean(rolls)) if rolls else 0.0,
        "achieved_max_bank_deg": max_roll,
        "heading_change_deg": turn_metrics["heading_change_deg"],
        "heading_rate_deg_s": turn_metrics["heading_rate_deg_s"],
        "estimated_turn_radius_m": turn_metrics["estimated_turn_radius_m"],
        "time_to_turn_90deg_sec": turn_metrics["time_to_turn_90deg_sec"],
        "distance_to_turn_90deg_m": turn_metrics["distance_to_turn_90deg_m"],
        "min_speed_kts": min_speed,
        "max_speed_kts": max_speed,
        "min_altitude_ft": min_alt,
        "max_abs_pitch_deg": max_pitch,
        "unsafe": unsafe,
        "crash": unsafe,
        "aileron_saturation_frac": aileron_saturated / max(len(trace), 1),
        "elevator_saturation_frac": elevator_saturated / max(len(trace), 1),
        "rudder_saturation_frac": rudder_saturated / max(len(trace), 1),
        "path_length_m": path_len,
        "trace": trace,
    }


def estimate_turn_metrics(trace: list[dict], heading_start: float) -> dict[str, Any]:
    if not trace:
        return {
            "heading_change_deg": 0.0,
            "heading_rate_deg_s": 0.0,
            "estimated_turn_radius_m": float("nan"),
            "time_to_turn_90deg_sec": float("nan"),
            "distance_to_turn_90deg_m": float("nan"),
        }

    def hdg_delta(h0: float, h1: float) -> float:
        return (h1 - h0 + 180.0) % 360.0 - 180.0

    heading_end = trace[-1]["heading_deg"]
    heading_change = abs(hdg_delta(heading_start, heading_end))
    t_total = trace[-1]["sim_time_sec"] - trace[0]["sim_time_sec"]
    heading_rate = heading_change / t_total if t_total > 0 else 0.0

    avg_speed_kts = float(np.mean([r["speed_kts"] for r in trace]))
    avg_bank = float(np.mean([abs(r["roll_deg"]) for r in trace]))
    v_mps = avg_speed_kts * KTS_TO_MPS
    bank_rad = math.radians(max(avg_bank, 1.0))
    turn_radius = v_mps * v_mps / (G_MPS2 * math.tan(bank_rad)) if bank_rad > 0.01 else float("inf")

    time_90 = float("nan")
    dist_90 = float("nan")
    cum_dist = 0.0
    prev_x = prev_y = None
    for i, row in enumerate(trace):
        if prev_x is not None:
            cum_dist += math.hypot(row["x_m"] - prev_x, row["y_m"] - prev_y)
        prev_x, prev_y = row["x_m"], row["y_m"]
        delta = abs(hdg_delta(heading_start, row["heading_deg"]))
        if delta >= 90.0 and not math.isfinite(time_90):
            time_90 = row["sim_time_sec"] - trace[0]["sim_time_sec"]
            dist_90 = cum_dist

    return {
        "heading_change_deg": heading_change,
        "heading_rate_deg_s": heading_rate,
        "estimated_turn_radius_m": turn_radius,
        "time_to_turn_90deg_sec": time_90,
        "distance_to_turn_90deg_m": dist_90,
    }


def analyze_roll_heading_trace(trace: list[dict], max_bank_deg: float) -> dict[str, Any]:
    if not trace:
        return {}
    bank_errors = []
    aileron_saturated = 0
    for r in trace:
        tb = r.get("target_bank_deg", 0.0)
        roll = r.get("roll_deg", 0.0)
        bank_errors.append(abs(tb - roll))
        if abs(r.get("aileron_cmd", r.get("aileron_cmd", 0))) > 0.45:
            aileron_saturated += 1

    n = len(trace)
    early = trace[: max(1, n // 3)]
    late = trace[-max(1, n // 3):]
    early_err = float(np.mean([abs(r.get("heading_error_deg", 0)) for r in early]))
    late_err = float(np.mean([abs(r.get("heading_error_deg", 0)) for r in late]))
    max_roll = max(abs(r.get("roll_deg", 0)) for r in trace)

    return {
        "avg_bank_tracking_error_deg": float(np.mean(bank_errors)),
        "max_bank_tracking_error_deg": float(np.max(bank_errors)),
        "aileron_saturation_frac": aileron_saturated / n,
        "early_heading_error_deg": early_err,
        "late_heading_error_deg": late_err,
        "heading_error_decay": early_err - late_err,
        "max_roll_to_bank_limit_ratio": max_roll / max(max_bank_deg, 1.0),
        "max_abs_roll_deg": max_roll,
    }


def classify_north_controller_failure(
    metrics: dict[str, Any],
    trace: list[dict],
    analysis: dict[str, Any] | None = None,
) -> str:
    if metrics.get("all_captured"):
        return "PASS"
    if metrics.get("crash"):
        return "UNKNOWN"

    analysis = analysis or analyze_roll_heading_trace(trace, metrics.get("config", {}).get("max_bank_deg", 30))
    init_hdg = metrics.get("init_heading_deg", 90.0)

    if init_hdg == 0.0 and metrics.get("captured_count", 0) == 0:
        return "COORDINATE_OR_BEARING_SUSPECT"

    if analysis.get("avg_bank_tracking_error_deg", 0) > 8 and analysis.get("aileron_saturation_frac", 0) > 0.2:
        return "ROLL_CONTROLLER_TOO_WEAK"

    max_bank = metrics.get("config", {}).get("max_bank_deg", 30)
    if analysis.get("max_roll_to_bank_limit_ratio", 0) >= 0.9 and metrics.get("final_heading_error_deg", 0) > 30:
        return "BANK_LIMIT_TOO_LOW"

    if metrics.get("avg_heading_error_deg", 0) > 25 and analysis.get("max_roll_to_bank_limit_ratio", 0) < 0.7:
        return "HEADING_GAIN_TOO_LOW"

    turn_dist = metrics.get("distance_to_turn_90deg_m")
    wp_dist = metrics.get("waypoint_distance_m")
    if turn_dist and wp_dist and turn_dist > wp_dist * 0.8:
        return "SPEED_TOO_HIGH_FOR_GEOMETRY"

    if metrics.get("terminated_reason") == "horizon":
        return "HORIZON_TOO_SHORT"

    return "BANK_LIMIT_TOO_LOW"
