"""F-16 waypoint teacher core: scenes, control law, metrics, plots."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from f16_diagnostic_core import analyze_roll_heading_trace, classify_north_controller_failure
from f16_utils import (
    F16AircraftConfig,
    F16IC,
    ROOT,
    bearing_deg,
    is_unsafe,
    latlon_to_local_m,
    read_telemetry_row,
    setup_f16_airborne,
    shortest_heading_error_deg,
)

WAYPOINT_SCALES_M = {"short": 3000.0, "medium": 6000.0, "long": 10000.0}

SCENE_TEMPLATES: dict[str, str] = {
    "long_wp_east": "long_east",
    "long_wp_north": "long_north",
    "three_wp_east": "three_east",
    "three_wp_north": "three_north",
}


def build_waypoints(
    scene: str,
    scale: str = "medium",
    scale_m: float | None = None,
) -> list[tuple[float, float]]:
    d = scale_m if scale_m is not None else WAYPOINT_SCALES_M.get(scale, WAYPOINT_SCALES_M["medium"])
    if scene == "long_wp_east":
        return [(d * 0.8, 0.0)]
    if scene == "long_wp_north":
        return [(0.0, d * 0.8)]
    if scene == "three_wp_east":
        return [(d * 0.5, 0.0), (d, 0.0), (d * 1.5, 0.0)]
    if scene == "three_wp_north":
        return [(0.0, d * 0.5), (0.0, d), (0.0, d * 1.5)]
    raise ValueError(f"Unknown scene: {scene}")


def compute_f16_teacher_targets(
    cfg: F16AircraftConfig,
    target_bearing_deg: float,
    row: dict[str, Any],
    *,
    speed_target_override_kts: float | None = None,
) -> dict[str, Any]:
    heading = row["heading_deg"]
    speed = row["speed_kts"]
    altitude = row["altitude_ft"]

    hdg_err = shortest_heading_error_deg(target_bearing_deg, heading)
    heading_gain = cfg.heading_gain
    target_bank = float(np.clip(hdg_err * heading_gain, -cfg.max_bank_deg, cfg.max_bank_deg))

    speed_target = speed_target_override_kts if speed_target_override_kts is not None else cfg.target_speed_kts
    speed_err = speed_target - speed
    if speed_err > 20:
        mode = "speed_build"
        throttle = 1.0
        target_pitch = -2.0
        alt_gain = 0.0
    elif speed_err < -20:
        mode = "speed_shed"
        throttle = max(0.5, cfg.cruise_throttle - 0.1)
        target_pitch = 2.0
        alt_gain = 0.0
    else:
        mode = "normal"
        throttle = float(np.clip(cfg.cruise_throttle + speed_err * 0.005, 0.55, 0.95))
        alt_err = cfg.target_altitude_ft - altitude
        alt_gain = 0.002
        target_pitch = float(np.clip(alt_err * alt_gain, -6.0, 6.0))

    return {
        "target_bank_deg": target_bank,
        "target_pitch_deg": target_pitch,
        "target_speed_kts": speed_target,
        "airspeed_first_mode": mode,
        "bank_limit_deg": cfg.max_bank_deg,
        "heading_gain_effective": heading_gain,
        "altitude_gain_effective": alt_gain,
        "throttle_cmd": throttle,
        "heading_error_deg": hdg_err,
    }


def apply_f16_controls_from_targets(
    fdm,
    cfg: F16AircraftConfig,
    targets: dict[str, Any],
    target_bearing_deg: float,
    row: dict[str, Any],
    *,
    residual_bank_deg: float = 0.0,
    residual_pitch_deg: float = 0.0,
    residual_speed_kts: float = 0.0,
) -> dict[str, Any]:
    roll = row["roll_deg"]
    pitch = row["pitch_deg"]
    hdg_err = targets.get("heading_error_deg", shortest_heading_error_deg(target_bearing_deg, row["heading_deg"]))

    applied_bank = float(np.clip(
        targets["target_bank_deg"] + residual_bank_deg,
        -cfg.max_bank_deg,
        cfg.max_bank_deg,
    ))
    applied_pitch = float(targets["target_pitch_deg"] + residual_pitch_deg)
    applied_speed = float(targets["target_speed_kts"] + residual_speed_kts)

    # Recompute throttle from applied speed target if residual speed changed
    if abs(residual_speed_kts) > 1e-6:
        speed_err = applied_speed - row["speed_kts"]
        if speed_err > 20:
            throttle = 1.0
        elif speed_err < -20:
            throttle = max(0.5, cfg.cruise_throttle - 0.1)
        else:
            throttle = float(np.clip(cfg.cruise_throttle + speed_err * 0.005, 0.55, 0.95))
    else:
        throttle = targets["throttle_cmd"]

    aileron = float(np.clip((applied_bank - roll) * 0.04, -0.5, 0.5))
    pitch_err = applied_pitch - pitch
    elevator = float(np.clip(pitch_err * -0.04 * cfg.elevator_sign, -0.35, 0.35))
    rudder = float(np.clip(hdg_err * 0.002, -0.15, 0.15))

    fdm.set_property_value("fcs/aileron-cmd-norm", aileron)
    fdm.set_property_value("fcs/elevator-cmd-norm", elevator)
    fdm.set_property_value("fcs/rudder-cmd-norm", rudder)
    fdm.set_property_value("fcs/throttle-cmd-norm", throttle)

    return {
        **targets,
        "applied_target_bank_deg": applied_bank,
        "applied_target_pitch_deg": applied_pitch,
        "applied_target_speed_kts": applied_speed,
        "throttle_cmd": throttle,
        "elevator_cmd": elevator,
        "aileron_cmd": aileron,
        "rudder_cmd": rudder,
    }


def apply_f16_teacher(
    fdm,
    cfg: F16AircraftConfig,
    target_bearing_deg: float,
    row: dict[str, Any],
) -> dict[str, Any]:
    targets = compute_f16_teacher_targets(cfg, target_bearing_deg, row)
    return apply_f16_controls_from_targets(fdm, cfg, targets, target_bearing_deg, row)


def run_f16_teacher_scene(
    scene: str,
    cfg: F16AircraftConfig,
    *,
    waypoints: list[tuple[float, float]] | None = None,
    collect_trace: bool = True,
    init_heading_deg: float = 90.0,
) -> dict[str, Any]:
    wps = waypoints if waypoints is not None else build_waypoints(
        scene, cfg.waypoint_scale, cfg.waypoint_scale_m
    )
    ic = F16IC(
        altitude_ft=cfg.target_altitude_ft,
        speed_kts=cfg.target_speed_kts,
        heading_deg=init_heading_deg,
    )
    fdm, lat0, lon0 = setup_f16_airborne(ic, throttle=cfg.cruise_throttle)
    active = 0
    captured = 0
    capture_events: list[dict] = []
    trace: list[dict] = []
    heading_errors: list[float] = []
    min_dist_per_wp = [float("inf")] * len(wps)
    unsafe = False
    path_len = 0.0
    prev_x = prev_y = None
    min_speed = 9999.0
    max_speed = 0.0
    min_alt = 9999.0
    max_alt = 0.0
    max_roll = 0.0
    max_pitch = 0.0
    terminated_reason = "horizon"

    for step in range(1, cfg.max_steps + 1):
        x_m, y_m = latlon_to_local_m(
            fdm.get_property_value("position/lat-gc-deg"),
            fdm.get_property_value("position/long-gc-deg"),
            lat0,
            lon0,
        )
        for i, (wx, wy) in enumerate(wps):
            d_wp = math.hypot(wx - x_m, wy - y_m)
            min_dist_per_wp[i] = min(min_dist_per_wp[i], d_wp)

        if active < len(wps):
            wx, wy = wps[active]
            dist = math.hypot(wx - x_m, wy - y_m)
            brg = bearing_deg(wx - x_m, wy - y_m)
        else:
            dist = 0.0
            brg = math.degrees(fdm.get_property_value("attitude/psi-rad"))

        pre = read_telemetry_row(fdm, step, lat0, lon0)
        hdg_err = shortest_heading_error_deg(brg, pre["heading_deg"])
        heading_errors.append(abs(hdg_err))
        ctrl = apply_f16_teacher(fdm, cfg, brg, pre)
        fdm.run()
        post = read_telemetry_row(
            fdm, step, lat0, lon0,
            extra={
                "scenario": scene,
                "active_waypoint_index": active,
                "captured_count": captured,
                "distance_to_active_wp_m": dist,
                "bearing_to_wp_deg": brg,
                "heading_error_deg": hdg_err,
                "target_bank_deg": ctrl["target_bank_deg"],
                "target_pitch_deg": ctrl["target_pitch_deg"],
                "target_speed_kts": ctrl["target_speed_kts"],
                "airspeed_first_mode": ctrl["airspeed_first_mode"],
                "bank_limit_deg": ctrl["bank_limit_deg"],
                "heading_gain_effective": ctrl["heading_gain_effective"],
                "altitude_gain_effective": ctrl["altitude_gain_effective"],
                "unsafe": 0,
            },
        )
        if collect_trace:
            trace.append(post)

        if prev_x is not None:
            path_len += math.hypot(post["x_m"] - prev_x, post["y_m"] - prev_y)
        prev_x, prev_y = post["x_m"], post["y_m"]
        min_speed = min(min_speed, post["speed_kts"])
        max_speed = max(max_speed, post["speed_kts"])
        min_alt = min(min_alt, post["altitude_ft"])
        max_alt = max(max_alt, post["altitude_ft"])
        max_roll = max(max_roll, abs(post["roll_deg"]))
        max_pitch = max(max_pitch, abs(post["pitch_deg"]))

        if is_unsafe(post, min_alt_ft=5000, min_speed_kts=150, max_roll_deg=cfg.unsafe_max_roll_deg):
            unsafe = True
            terminated_reason = "unsafe"
            if trace:
                trace[-1]["unsafe"] = 1
            break

        if active < len(wps) and dist <= cfg.capture_radius_m:
            captured += 1
            capture_events.append({"wp": active, "step": step, "dist_m": dist})
            active += 1
            if active >= len(wps):
                terminated_reason = "captured_all"
                break

    final_dist = trace[-1]["distance_to_active_wp_m"] if trace else float("nan")
    min_dist_finite = [d if math.isfinite(d) else float("nan") for d in min_dist_per_wp]

    return {
        "scene": scene,
        "init_heading_deg": init_heading_deg,
        "waypoints": wps,
        "captured_count": captured,
        "total_waypoints": len(wps),
        "all_captured": captured >= len(wps),
        "unsafe": unsafe,
        "crash": unsafe,
        "min_speed_kts": min_speed,
        "max_speed_kts": max_speed,
        "min_altitude_ft": min_alt,
        "max_altitude_ft": max_alt,
        "max_abs_roll_deg": max_roll,
        "max_abs_pitch_deg": max_pitch,
        "path_length_m": path_len,
        "final_distance_m": final_dist,
        "final_distance_to_active_wp_m": final_dist,
        "min_distance_to_each_wp_m": min_dist_finite,
        "avg_heading_error_deg": float(np.mean(heading_errors)) if heading_errors else float("nan"),
        "final_heading_error_deg": float(heading_errors[-1]) if heading_errors else float("nan"),
        "capture_radius_m": cfg.capture_radius_m,
        "max_steps": cfg.max_steps,
        "terminated_reason": terminated_reason,
        "capture_events": capture_events,
        "trace": trace,
        "config": {
            "capture_radius_m": cfg.capture_radius_m,
            "max_bank_deg": cfg.max_bank_deg,
            "target_speed_kts": cfg.target_speed_kts,
            "max_steps": cfg.max_steps,
            "waypoint_scale": cfg.waypoint_scale,
            "heading_gain": cfg.heading_gain,
            "waypoint_scale_m": cfg.waypoint_scale_m,
        },
    }


def score_north_recovery_result(result: dict[str, Any]) -> float:
    score = float(result["captured_count"])
    if result.get("crash"):
        score -= 10.0
    fd = float(result.get("final_distance_to_active_wp_m", result.get("final_distance_m", 0)) or 0)
    if not math.isfinite(fd):
        fd = 0.0
    score -= 0.001 * fd
    if result.get("min_altitude_ft", 9999) < 5000:
        score -= 3.0
    if result.get("min_speed_kts", 999) < 150:
        score -= 3.0
    if result.get("max_abs_roll_deg", 0) > 75:
        score -= 2.0
    return score


def load_best_v1_config() -> F16AircraftConfig:
    path = ROOT / "outputs" / "logs" / "f16_teacher_best_config.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        return config_from_dict(data.get("config", {}))
    return F16AircraftConfig()


def classify_failure(metrics: dict[str, Any]) -> str:
    if metrics.get("crash"):
        if metrics.get("min_speed_kts", 999) < 150:
            return "SPEED_TARGET_BAD"
        if metrics.get("min_altitude_ft", 9999) < 5000:
            return "ALTITUDE_ENERGY_BAD"
        return "UNKNOWN"
    if metrics.get("all_captured"):
        return "PASS"

    radius = float(metrics.get("capture_radius_m", 1000))
    min_dists = metrics.get("min_distance_to_each_wp_m", [])
    active_idx = min(metrics.get("captured_count", 0), len(min_dists) - 1) if min_dists else 0
    min_active = min_dists[active_idx] if min_dists else float("inf")
    final_dist = float(metrics.get("final_distance_m", float("inf")))

    if min_active < radius * 1.2 and not metrics.get("all_captured"):
        if min_active > radius:
            return "CAPTURE_RADIUS_TOO_SMALL"
    if final_dist > radius and min_active <= radius * 1.5 and metrics.get("captured_count", 0) == 0:
        if "east" in metrics.get("scene", "") and metrics.get("max_abs_roll_deg", 0) < 5:
            return "CAPTURE_RADIUS_TOO_SMALL"

    scene = metrics.get("scene", "")
    if "north" in scene:
        if metrics.get("max_abs_roll_deg", 0) >= metrics.get("config", {}).get("max_bank_deg", 25) * 0.9:
            if metrics.get("final_heading_error_deg", 0) > 30:
                return "BANK_LIMIT_TOO_LOW"
            return "TURN_RADIUS_TOO_LARGE"
        if metrics.get("avg_heading_error_deg", 0) > 25:
            return "HEADING_GAIN_TOO_LOW"

    if metrics.get("terminated_reason") == "horizon" and final_dist > radius:
        return "HORIZON_TOO_SHORT"

    if metrics.get("min_speed_kts", 999) < 200:
        return "SPEED_TARGET_BAD"
    if metrics.get("min_altitude_ft", 9999) < 8000:
        return "ALTITUDE_ENERGY_BAD"

    return "UNKNOWN"


def score_config_result(result: dict[str, Any]) -> float:
    score = float(result["captured_count"])
    if result.get("crash"):
        score -= 10.0
    fd = float(result.get("final_distance_m", 0) or 0)
    if not math.isfinite(fd):
        fd = 0.0
    score -= 0.001 * fd
    if result.get("min_speed_kts", 999) < 200:
        score -= 2.0
    if result.get("min_altitude_ft", 9999) < 8000:
        score -= 2.0
    if result.get("max_abs_roll_deg", 0) > 55:
        score -= 1.0
    return score


def write_trace_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectory_2d(
    trace: list[dict],
    waypoints: list[tuple[float, float]],
    out_path: Path,
    title: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = [r["x_m"] for r in trace]
    y = [r["y_m"] for r in trace]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, label="path")
    if waypoints:
        wx, wy = zip(*waypoints)
        ax.scatter(wx, wy, marker="x", color="blue", s=80, label="waypoints")
    ax.scatter([x[0]], [y[0]], color="green", label="start")
    ax.scatter([x[-1]], [y[-1]], color="red", label="end")
    ax.set_xlabel("x_m (east)")
    ax.set_ylabel("y_m (north)")
    ax.set_title(title)
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_trajectory_3d(trace: list[dict], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = [r["x_m"] for r in trace]
    y = [r["y_m"] for r in trace]
    z = [r["altitude_ft"] for r in trace]
    fig = plt.figure(figsize=(10, 8))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.plot(x, y, z)
    ax3.set_xlabel("x_m")
    ax3.set_ylabel("y_m")
    ax3.set_zlabel("altitude_ft")
    ax3.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def config_from_dict(d: dict[str, Any]) -> F16AircraftConfig:
    wsm = d.get("waypoint_scale_m")
    return F16AircraftConfig(
        target_speed_kts=float(d.get("target_speed_kts", 350)),
        target_altitude_ft=float(d.get("target_altitude_ft", 15000)),
        capture_radius_m=float(d.get("capture_radius_m", 1000)),
        max_bank_deg=float(d.get("max_bank_deg", 25)),
        max_steps=int(d.get("max_steps", 4000)),
        cruise_throttle=float(d.get("cruise_throttle", 0.8)),
        heading_gain=float(d.get("heading_gain", 0.9)),
        waypoint_scale=str(d.get("waypoint_scale", "medium")),
        waypoint_scale_m=float(wsm) if wsm is not None else None,
        unsafe_max_roll_deg=float(d.get("unsafe_max_roll_deg", 75.0)),
    )
