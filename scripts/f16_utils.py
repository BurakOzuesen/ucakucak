"""Shared helpers for F-16 JSBSim feasibility scripts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsbsim

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
F16_MODEL_NAME = "f16"

CONTROL_CMD_PROPERTIES = (
    "fcs/aileron-cmd-norm",
    "fcs/elevator-cmd-norm",
    "fcs/rudder-cmd-norm",
    "fcs/throttle-cmd-norm",
)

CONTROL_POS_PROPERTIES = (
    "fcs/left-aileron-pos-norm",
    "fcs/elevator-pos-norm",
    "fcs/rudder-pos-norm",
    "fcs/throttle-pos-norm",
)

PROPULSION_PROPERTIES = (
    "propulsion/engine[0]/n1",
    "propulsion/engine[0]/n2",
    "propulsion/engine[0]/thrust-lbs",
    "propulsion/total-fuel-lbs",
    "propulsion/starter_cmd",
    "propulsion/cutoff_cmd",
)

TELEMETRY_PROPERTIES = (
    "simulation/sim-time-sec",
    "position/h-sl-ft",
    "velocities/vc-kts",
    "velocities/mach",
    "attitude/phi-rad",
    "attitude/theta-rad",
    "attitude/psi-rad",
    "aero/alpha-rad",
    "position/lat-gc-deg",
    "position/long-gc-deg",
)


@dataclass
class F16IC:
    altitude_ft: float = 15000.0
    speed_kts: float = 350.0
    heading_deg: float = 90.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


@dataclass
class F16AircraftConfig:
    model_name: str = F16_MODEL_NAME
    ic: F16IC = field(default_factory=F16IC)
    target_speed_kts: float = 350.0
    target_altitude_ft: float = 15000.0
    capture_radius_m: float = 1000.0
    max_bank_deg: float = 25.0
    max_steps: int = 4000
    cruise_throttle: float = 0.8
    # Control sign: positive elevator cmd -> pitch down on F-16 (measured)
    elevator_sign: float = 1.0
    heading_gain: float = 0.9
    waypoint_scale: str = "medium"  # short | medium | long
    waypoint_scale_m: float | None = None
    unsafe_max_roll_deg: float = 75.0


def jsbsim_package_root() -> Path:
    return Path(jsbsim.__file__).resolve().parent


def find_f16_candidates(package_root: Path) -> list[dict[str, Any]]:
    aircraft_dir = package_root / "aircraft"
    candidates: list[dict[str, Any]] = []
    if not aircraft_dir.is_dir():
        return candidates
    patterns = ("f16", "f-16", "F16", "F-16")
    for entry in sorted(aircraft_dir.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name.lower()
        if any(p.lower().replace("-", "") in name.replace("-", "") for p in patterns):
            xmls = sorted(entry.glob("*.xml"))
            candidates.append(
                {
                    "directory": entry.name,
                    "path": str(entry),
                    "xml_files": [str(p) for p in xmls],
                    "load_model_name": entry.name,
                    "primary_xml": str(xmls[0]) if xmls else None,
                }
            )
    return candidates


def safe_get(fdm: jsbsim.FGFDMExec, prop: str, default: float = float("nan")) -> float:
    try:
        return float(fdm.get_property_value(prop))
    except Exception:
        return default


def create_fdm() -> jsbsim.FGFDMExec:
    root = jsbsim_package_root()
    fdm = jsbsim.FGFDMExec(str(root))
    fdm.set_debug_level(0)
    return fdm


def load_f16(fdm: jsbsim.FGFDMExec, model_name: str = F16_MODEL_NAME) -> bool:
    return bool(fdm.load_model(model_name))


def set_initial_condition(fdm: jsbsim.FGFDMExec, ic: F16IC) -> None:
    fdm.set_property_value("ic/h-sl-ft", float(ic.altitude_ft))
    fdm.set_property_value("ic/vc-kts", float(ic.speed_kts))
    fdm.set_property_value("ic/psi-true-deg", float(ic.heading_deg))
    fdm.set_property_value("ic/theta-deg", float(ic.pitch_deg))
    fdm.set_property_value("ic/phi-deg", float(ic.roll_deg))
    fdm.run_ic()


def start_jet_engine(fdm: jsbsim.FGFDMExec, throttle: float = 0.8, spool_steps: int = 500) -> dict[str, float]:
    fdm.set_property_value("propulsion/starter_cmd", 1.0)
    n2_max = 0.0
    for _ in range(spool_steps):
        fdm.run()
        n2_max = max(n2_max, safe_get(fdm, "propulsion/engine[0]/n2", 0.0))
        if n2_max >= 15.0:
            break
    fdm.set_property_value("propulsion/cutoff_cmd", 0.0)
    fdm.set_property_value("fcs/throttle-cmd-norm", float(throttle))
    for _ in range(200):
        fdm.run()
    return {
        "n2_after_start": safe_get(fdm, "propulsion/engine[0]/n2", 0.0),
        "thrust_lbs": safe_get(fdm, "propulsion/engine[0]/thrust-lbs", 0.0),
        "speed_kts": safe_get(fdm, "velocities/vc-kts", 0.0),
    }


def set_neutral_controls(fdm: jsbsim.FGFDMExec, throttle: float = 0.8) -> None:
    fdm.set_property_value("fcs/aileron-cmd-norm", 0.0)
    fdm.set_property_value("fcs/elevator-cmd-norm", 0.0)
    fdm.set_property_value("fcs/rudder-cmd-norm", 0.0)
    fdm.set_property_value("fcs/throttle-cmd-norm", float(throttle))


def latlon_to_local_m(
    lat_deg: float,
    lon_deg: float,
    lat0_deg: float,
    lon0_deg: float,
) -> tuple[float, float]:
    lat_scale = 111_320.0
    lon_scale = 111_320.0 * math.cos(math.radians(lat0_deg))
    x_m = (lon_deg - lon0_deg) * lon_scale
    y_m = (lat_deg - lat0_deg) * lat_scale
    return x_m, y_m


def read_telemetry_row(
    fdm: jsbsim.FGFDMExec,
    step: int,
    lat0: float,
    lon0: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lat = safe_get(fdm, "position/lat-gc-deg")
    lon = safe_get(fdm, "position/long-gc-deg")
    x_m, y_m = latlon_to_local_m(lat, lon, lat0, lon0)
    row = {
        "step": step,
        "sim_time_sec": safe_get(fdm, "simulation/sim-time-sec"),
        "altitude_ft": safe_get(fdm, "position/h-sl-ft"),
        "speed_kts": safe_get(fdm, "velocities/vc-kts"),
        "mach": safe_get(fdm, "velocities/mach"),
        "heading_deg": math.degrees(safe_get(fdm, "attitude/psi-rad")),
        "roll_deg": math.degrees(safe_get(fdm, "attitude/phi-rad")),
        "pitch_deg": math.degrees(safe_get(fdm, "attitude/theta-rad")),
        "alpha_deg": math.degrees(safe_get(fdm, "aero/alpha-rad")),
        "throttle_cmd": safe_get(fdm, "fcs/throttle-cmd-norm"),
        "elevator_cmd": safe_get(fdm, "fcs/elevator-cmd-norm"),
        "aileron_cmd": safe_get(fdm, "fcs/aileron-cmd-norm"),
        "rudder_cmd": safe_get(fdm, "fcs/rudder-cmd-norm"),
        "thrust_lbs": safe_get(fdm, "propulsion/engine[0]/thrust-lbs"),
        "n1": safe_get(fdm, "propulsion/engine[0]/n1"),
        "n2": safe_get(fdm, "propulsion/engine[0]/n2"),
        "lat_deg": lat,
        "lon_deg": lon,
        "x_m": x_m,
        "y_m": y_m,
    }
    if extra:
        row.update(extra)
    return row


def shortest_heading_error_deg(target_deg: float, current_deg: float) -> float:
    err = (target_deg - current_deg + 180.0) % 360.0 - 180.0
    return float(err)


def bearing_deg(dx: float, dy: float) -> float:
    return float((math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0)


def setup_f16_airborne(
    ic: F16IC | None = None,
    throttle: float = 0.8,
) -> tuple[jsbsim.FGFDMExec, float, float]:
    ic = ic or F16IC()
    fdm = create_fdm()
    if not load_f16(fdm):
        raise RuntimeError("Failed to load F-16 model")
    set_initial_condition(fdm, ic)
    start_jet_engine(fdm, throttle=throttle)
    set_neutral_controls(fdm, throttle=throttle)
    lat0 = safe_get(fdm, "position/lat-gc-deg")
    lon0 = safe_get(fdm, "position/long-gc-deg")
    return fdm, lat0, lon0


def is_unsafe(row: dict[str, Any], min_alt_ft: float = 1000.0, min_speed_kts: float = 120.0, max_roll_deg: float = 70.0) -> bool:
    return (
        row["altitude_ft"] < min_alt_ft
        or row["speed_kts"] < min_speed_kts
        or abs(row["roll_deg"]) > max_roll_deg
    )


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def inventory_control_properties(package_root: Path, model_dir: Path) -> dict[str, Any]:
    found: dict[str, Any] = {"cmd": [], "pos": [], "propulsion": [], "readable": {}}
    fdm = create_fdm()
    if not load_f16(fdm):
        return found
    set_initial_condition(fdm, F16IC())
    for group, props in (
        ("cmd", CONTROL_CMD_PROPERTIES),
        ("pos", CONTROL_POS_PROPERTIES),
        ("propulsion", PROPULSION_PROPERTIES),
    ):
        for prop in props:
            val = safe_get(fdm, prop)
            if math.isfinite(val):
                found[group].append(prop)
                found["readable"][prop] = val
    return found
