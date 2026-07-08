"""C172P engine start helpers for JSBSim propulsion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

NA = "N/A"

READ_PROPERTIES = (
    "propulsion/engine[0]/set-running",
    "propulsion/engine[0]/running",
    "propulsion/engine[0]/rpm",
    "propulsion/engine/propeller-rpm",
    "propulsion/engine[0]/thrust-lbs",
    "propulsion/engine/thrust-lbs",
    "propulsion/engine[0]/power-hp",
    "propulsion/engine[0]/starter",
    "propulsion/engine[0]/cranking",
    "propulsion/engine[0]/magnetos",
    "propulsion/magneto_cmd",
    "propulsion/starter_cmd",
    "fcs/throttle-cmd-norm",
    "fcs/throttle-pos-norm",
    "fcs/mixture-cmd-norm",
    "fcs/mixture-pos-norm",
    "fcs/propeller-cmd-norm",
    "fcs/propeller-pos-norm",
    "systems/electrical/battery-switch",
    "systems/electrical/master-switch",
    "systems/engine/fuel-pump",
    "systems/fuel/fuel-pump",
    "systems/fuel/tank-selector",
    "propulsion/tank[0]/contents-lbs",
    "propulsion/tank[1]/contents-lbs",
    "velocities/vc-kts",
    "position/h-sl-ft",
)

RPM_PROPERTIES = (
    "propulsion/engine/propeller-rpm",
    "propulsion/engine[0]/rpm",
)

THRUST_PROPERTIES = (
    "propulsion/engine/thrust-lbs",
    "propulsion/engine[0]/thrust-lbs",
)

THROTTLE_SET_CANDIDATES = (
    "fcs/throttle-cmd-norm",
    "fcs/throttle-cmd-norm[0]",
    "propulsion/engine[0]/throttle-cmd-norm",
)

PRIMING_SET_CANDIDATES = (
    ("propulsion/engine[0]/set-running", 1.0),
    ("fcs/mixture-cmd-norm", 1.0),
    ("fcs/propeller-cmd-norm", 1.0),
)

MAGNETO_START_SETS = (
    ("propulsion/magneto_cmd", 3.0),
    ("propulsion/starter_cmd", 1.0),
)

ELECTRICAL_SET_CANDIDATES = (
    ("systems/electrical/battery-switch", 1.0),
    ("systems/electrical/master-switch", 1.0),
    ("systems/engine/fuel-pump", 1.0),
    ("systems/fuel/fuel-pump", 1.0),
    ("systems/fuel/tank-selector", 1.0),
)


@dataclass
class EngineStartResult:
    success: bool
    strategy: str
    rpm_max: float
    thrust_max: float
    running_final: float | str
    notes: list[str]


def safe_read(fdm: Any, property_name: str) -> float | str:
    try:
        return float(fdm.get_property_value(property_name))
    except Exception:
        return NA


def safe_set(fdm: Any, property_name: str, value: float) -> bool:
    try:
        fdm.set_property_value(property_name, float(value))
        return True
    except Exception:
        return False


def set_first_available(fdm: Any, candidates: tuple[str, ...], value: float) -> str | None:
    for property_name in candidates:
        if safe_set(fdm, property_name, value):
            return property_name
    return None


def discover_properties(fdm: Any) -> dict[str, float | str]:
    return {name: safe_read(fdm, name) for name in READ_PROPERTIES}


def read_rpm(fdm: Any) -> float:
    for property_name in RPM_PROPERTIES:
        value = safe_read(fdm, property_name)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    value = safe_read(fdm, RPM_PROPERTIES[0])
    return float(value) if isinstance(value, (int, float)) else 0.0


def read_thrust(fdm: Any) -> float:
    for property_name in THRUST_PROPERTIES:
        value = safe_read(fdm, property_name)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def read_running(fdm: Any) -> float | str:
    for property_name in (
        "propulsion/engine[0]/set-running",
        "propulsion/engine[0]/running",
    ):
        value = safe_read(fdm, property_name)
        if value != NA:
            return value
    return NA


def is_engine_running(fdm: Any, min_thrust_lbs: float = 10.0, min_rpm: float = 500.0) -> bool:
    return read_rpm(fdm) > min_rpm or read_thrust(fdm) > min_thrust_lbs


def apply_priming(fdm: Any, throttle: float) -> list[str]:
    logs: list[str] = []
    for property_name, value in PRIMING_SET_CANDIDATES:
        logs.append(
            f"{'OK' if safe_set(fdm, property_name, value) else 'FAIL'} set {property_name}={value}"
        )
    prop = set_first_available(fdm, THROTTLE_SET_CANDIDATES, throttle)
    logs.append(f"{'OK' if prop else 'FAIL'} set throttle={throttle} via {prop}")
    return logs


def apply_magneto_start_commands(
    fdm: Any,
    throttle: float,
    mixture: float = 1.0,
    include_electrical: bool = False,
) -> list[str]:
    logs: list[str] = []
    if include_electrical:
        for property_name, value in ELECTRICAL_SET_CANDIDATES:
            if safe_set(fdm, property_name, value):
                logs.append(f"OK set {property_name}={value}")
    for property_name, value in MAGNETO_START_SETS:
        logs.append(
            f"{'OK' if safe_set(fdm, property_name, value) else 'FAIL'} set {property_name}={value}"
        )
    for property_name, value in (("fcs/mixture-cmd-norm", mixture),):
        logs.append(
            f"{'OK' if safe_set(fdm, property_name, value) else 'FAIL'} set {property_name}={value}"
        )
    prop = set_first_available(fdm, THROTTLE_SET_CANDIDATES, throttle)
    logs.append(f"{'OK' if prop else 'FAIL'} set throttle={throttle} via {prop}")
    return logs


def run_internal_steps(fdm: Any, steps: int) -> None:
    for _ in range(steps):
        fdm.run()


def auto_start_engine(
    fdm: Any,
    *,
    starter_throttle: float = 0.2,
    cruise_throttle: float = 0.8,
    starter_steps: int = 400,
    stabilize_steps: int = 50,
) -> EngineStartResult:
    """Magneto + starter sequence used by successful Strategy C."""
    notes = apply_magneto_start_commands(fdm, throttle=starter_throttle, include_electrical=True)
    rpm_max = 0.0
    thrust_max = 0.0

    for _ in range(starter_steps):
        fdm.run()
        rpm_max = max(rpm_max, read_rpm(fdm))
        thrust_max = max(thrust_max, read_thrust(fdm), abs(read_thrust(fdm)))
        if is_engine_running(fdm):
            break

    safe_set(fdm, "propulsion/starter_cmd", 0.0)
    set_first_available(fdm, THROTTLE_SET_CANDIDATES, cruise_throttle)
    run_internal_steps(fdm, stabilize_steps)
    rpm_max = max(rpm_max, read_rpm(fdm))
    thrust_max = max(thrust_max, read_thrust(fdm))

    success = rpm_max > 500.0 or thrust_max > 10.0
    if success:
        notes.append(
            f"engine running rpm_max={rpm_max:.1f} thrust_max={thrust_max:.1f}"
        )
    else:
        notes.append("engine failed to reach rpm/thrust thresholds")

    return EngineStartResult(
        success=success,
        strategy="C_magneto_starter",
        rpm_max=rpm_max,
        thrust_max=thrust_max,
        running_final=read_running(fdm),
        notes=notes,
    )
