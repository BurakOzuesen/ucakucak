"""Guidance command abstraction for high-level flight control."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields
from typing import Any

import jsbsim
import numpy as np


@dataclass
class GuidanceCommand:
    target_altitude_ft: float
    target_speed_kts: float
    target_heading_deg: float


@dataclass
class GuidanceState:
    altitude_ft: float
    speed_kts: float
    heading_deg: float


@dataclass
class SimplePIDParams:
    heading_to_bank_gain: float = 0.006
    roll_kp: float = 1.2
    roll_kd: float = 0.4
    max_bank_rad: float = 0.35
    altitude_to_pitch_gain: float = 0.0003
    pitch_kp: float = 1.0
    pitch_kd: float = 0.25
    max_pitch_rad: float = 0.15
    base_throttle: float = 0.65
    speed_gain: float = 0.015


@dataclass
class SafeGuidanceParams:
    heading_to_bank_gain: float = 0.004
    max_bank_rad: float = 0.20
    roll_kp: float = 0.7
    roll_kd: float = 0.35
    altitude_to_pitch_gain: float = 0.00020
    max_pitch_rad: float = 0.10
    pitch_kp: float = 0.8
    pitch_kd: float = 0.35
    base_throttle: float = 0.70
    speed_gain: float = 0.010
    max_aileron_delta_per_step: float = 0.05
    max_elevator_delta_per_step: float = 0.05
    max_throttle_delta_per_step: float = 0.03
    min_safe_altitude_ft: float = 1000.0
    stall_speed_kts: float = 60.0
    recovery_pitch_rad: float = 0.04
    recovery_throttle: float = 0.9


def _rate_limit(new_value: float, prev_value: float, max_delta: float) -> float:
    delta = float(np.clip(new_value - prev_value, -max_delta, max_delta))
    return float(prev_value + delta)


def _clip_and_rate_limit(
    raw: float, prev: float, low: float, high: float, max_delta: float
) -> float:
    clipped = float(np.clip(raw, low, high))
    return _rate_limit(clipped, prev, max_delta)

def shortest_heading_error_deg(target_deg: float, current_deg: float) -> float:
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


SURFACE_PROPERTY_CANDIDATES = {
    "aileron": ("fcs/aileron-cmd-norm",),
    "elevator": ("fcs/elevator-cmd-norm",),
    "rudder": ("fcs/rudder-cmd-norm",),
    "throttle": (
        "fcs/throttle-cmd-norm",
        "fcs/throttle-cmd-norm[0]",
        "propulsion/engine[0]/throttle-cmd-norm",
    ),
}


class GuidanceAdapter(ABC):
    """Interface for applying high-level guidance commands to the FDM."""

    @abstractmethod
    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        """Reset adapter state for a new episode."""

    @abstractmethod
    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        """Apply a guidance command and return adapter metadata."""


def _resolve_surface_properties(
    fdm: jsbsim.FGFDMExec,
) -> dict[str, str | None]:
    resolved: dict[str, str | None] = {}
    for control_name, candidates in SURFACE_PROPERTY_CANDIDATES.items():
        property_name = None
        for candidate in candidates:
            try:
                fdm.get_property_value(candidate)
                property_name = candidate
                break
            except Exception:
                continue
        resolved[control_name] = property_name
    return resolved


def _set_property_safe(
    fdm: jsbsim.FGFDMExec, property_name: str, value: float
) -> bool:
    try:
        fdm.set_property_value(property_name, float(value))
        return True
    except Exception as exc:
        warnings.warn(f"Failed to set {property_name}={value}: {exc}")
        return False


def _read_flight_state(fdm: jsbsim.FGFDMExec) -> dict[str, float]:
    return {
        "altitude_ft": float(fdm.get_property_value("position/h-sl-ft")),
        "speed_kts": float(fdm.get_property_value("velocities/vc-kts")),
        "roll_rad": float(fdm.get_property_value("attitude/phi-rad")),
        "pitch_rad": float(fdm.get_property_value("attitude/theta-rad")),
        "heading_deg": float(
            np.rad2deg(fdm.get_property_value("attitude/psi-rad")) % 360.0
        ),
        "roll_rate_rad_s": float(fdm.get_property_value("velocities/p-rad_sec")),
        "pitch_rate_rad_s": float(fdm.get_property_value("velocities/q-rad_sec")),
    }


class PlaceholderGuidanceAdapter(GuidanceAdapter):
    """Placeholder adapter until inference set_altitude/speed/heading is connected."""

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._fdm = fdm

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        return {
            "adapter_name": "PlaceholderGuidanceAdapter",
            "adapter_status": "placeholder",
            "command": asdict(command),
            "fdm_command_applied": False,
        }


class SimplePIDGuidanceAdapter(GuidanceAdapter):
    """Map guidance targets to JSBSim surface commands via tunable PD loops."""

    def __init__(self, params: SimplePIDParams | None = None, **kwargs: float) -> None:
        if params is None:
            valid = {field.name for field in fields(SimplePIDParams)}
            params = SimplePIDParams(
                **{key: value for key, value in kwargs.items() if key in valid}
            )
        self.params = params

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._surface_properties = _resolve_surface_properties(fdm)

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        p = self.params
        state = _read_flight_state(fdm)

        heading_error_deg = shortest_heading_error_deg(
            command.target_heading_deg, state["heading_deg"]
        )
        altitude_error_ft = command.target_altitude_ft - state["altitude_ft"]
        speed_error_kts = command.target_speed_kts - state["speed_kts"]

        target_bank_rad = float(
            np.clip(heading_error_deg * p.heading_to_bank_gain, -p.max_bank_rad, p.max_bank_rad)
        )
        aileron_cmd = float(
            np.clip(
                p.roll_kp * (target_bank_rad - state["roll_rad"])
                - p.roll_kd * state["roll_rate_rad_s"],
                -1.0,
                1.0,
            )
        )

        target_pitch_rad = float(
            np.clip(
                altitude_error_ft * p.altitude_to_pitch_gain,
                -p.max_pitch_rad,
                p.max_pitch_rad,
            )
        )
        elevator_cmd = float(
            np.clip(
                p.pitch_kp * (target_pitch_rad - state["pitch_rad"])
                - p.pitch_kd * state["pitch_rate_rad_s"],
                -1.0,
                1.0,
            )
        )

        throttle_cmd = float(
            np.clip(p.base_throttle + speed_error_kts * p.speed_gain, 0.0, 1.0)
        )
        rudder_cmd = 0.0

        applied: dict[str, bool] = {}
        for control_name, value in (
            ("aileron", aileron_cmd),
            ("elevator", elevator_cmd),
            ("rudder", rudder_cmd),
            ("throttle", throttle_cmd),
        ):
            property_name = self._surface_properties.get(control_name)
            if property_name is not None:
                applied[control_name] = _set_property_safe(
                    fdm, property_name, value
                )

        return {
            "adapter_name": "SimplePIDGuidanceAdapter",
            "adapter_status": "active",
            "fdm_command_applied": any(applied.values()),
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "target_bank_rad": target_bank_rad,
            "target_pitch_rad": target_pitch_rad,
            "roll_rate_rad_s": state["roll_rate_rad_s"],
            "pitch_rate_rad_s": state["pitch_rate_rad_s"],
            "roll_kp": p.roll_kp,
            "roll_kd": p.roll_kd,
            "pitch_kp": p.pitch_kp,
            "pitch_kd": p.pitch_kd,
            "max_bank_rad": p.max_bank_rad,
            "max_pitch_rad": p.max_pitch_rad,
            "aileron_cmd": aileron_cmd,
            "elevator_cmd": elevator_cmd,
            "rudder_cmd": rudder_cmd,
            "throttle_cmd": throttle_cmd,
            "surface_properties": dict(self._surface_properties),
            "surface_applied": applied,
            "params": asdict(p),
        }


@dataclass
class DemoAssistedParams:
    heading_to_bank_gain: float = 0.005
    max_bank_rad: float = 0.22
    roll_kp: float = 0.65
    roll_kd: float = 0.30
    altitude_to_pitch_gain: float = 0.00018
    max_pitch_rad: float = 0.10
    pitch_kp: float = 0.75
    pitch_kd: float = 0.30
    base_throttle: float = 0.72
    speed_gain: float = 0.012
    max_aileron_delta_per_step: float = 0.06
    max_elevator_delta_per_step: float = 0.06
    max_throttle_delta_per_step: float = 0.04


class DemoAssistedGuidanceAdapter(GuidanceAdapter):
    """Demo-only assisted guidance with rate limits (not production autopilot)."""

    def __init__(self, params: DemoAssistedParams | None = None) -> None:
        self.params = params or DemoAssistedParams()
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = self.params.base_throttle

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._surface_properties = _resolve_surface_properties(fdm)
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = self.params.base_throttle

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        p = self.params
        state = _read_flight_state(fdm)
        heading_error_deg = shortest_heading_error_deg(
            command.target_heading_deg, state["heading_deg"]
        )
        altitude_error_ft = command.target_altitude_ft - state["altitude_ft"]
        speed_error_kts = command.target_speed_kts - state["speed_kts"]

        target_bank_rad = float(
            np.clip(
                heading_error_deg * p.heading_to_bank_gain,
                -p.max_bank_rad,
                p.max_bank_rad,
            )
        )
        roll_error = target_bank_rad - state["roll_rad"]
        aileron_raw = p.roll_kp * roll_error - p.roll_kd * state["roll_rate_rad_s"]

        target_pitch_rad = float(
            np.clip(
                altitude_error_ft * p.altitude_to_pitch_gain,
                -p.max_pitch_rad,
                p.max_pitch_rad,
            )
        )
        pitch_error = target_pitch_rad - state["pitch_rad"]
        elevator_raw = p.pitch_kp * pitch_error - p.pitch_kd * state["pitch_rate_rad_s"]
        throttle_raw = p.base_throttle + p.speed_gain * speed_error_kts

        aileron_cmd = _clip_and_rate_limit(
            aileron_raw, self.prev_aileron_cmd, -0.55, 0.55, p.max_aileron_delta_per_step
        )
        elevator_cmd = _clip_and_rate_limit(
            elevator_raw, self.prev_elevator_cmd, -0.55, 0.55, p.max_elevator_delta_per_step
        )
        throttle_cmd = _clip_and_rate_limit(
            throttle_raw, self.prev_throttle_cmd, 0.40, 1.0, p.max_throttle_delta_per_step
        )
        self.prev_aileron_cmd = aileron_cmd
        self.prev_elevator_cmd = elevator_cmd
        self.prev_throttle_cmd = throttle_cmd

        applied: dict[str, bool] = {}
        for control_name, value in (
            ("aileron", aileron_cmd),
            ("elevator", elevator_cmd),
            ("rudder", 0.0),
            ("throttle", throttle_cmd),
        ):
            property_name = self._surface_properties.get(control_name)
            if property_name is not None:
                applied[control_name] = _set_property_safe(fdm, property_name, value)

        return {
            "adapter_name": "DemoAssistedGuidanceAdapter",
            "adapter_class": "DemoAssistedGuidanceAdapter",
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "aileron_cmd": aileron_cmd,
            "elevator_cmd": elevator_cmd,
            "rudder_cmd": 0.0,
            "throttle_cmd": throttle_cmd,
            "target_pitch_deg": float(np.rad2deg(target_pitch_rad)),
            "target_bank_deg": float(np.rad2deg(target_bank_rad)),
            "recovery_active": False,
            "recovery_mode": "none",
            "dynamic_max_bank_deg": float(np.rad2deg(p.max_bank_rad)),
            "dynamic_max_pitch_deg": float(np.rad2deg(p.max_pitch_rad)),
            "surface_applied": applied,
        }


class EnergyAwareDemoGuidanceAdapter(GuidanceAdapter):
    """Energy-priority teacher guidance: airspeed recovery before aggressive pursuit."""

    def __init__(self, params: DemoAssistedParams, learnability: Any) -> None:
        self.params = params
        self.lp = learnability
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = params.base_throttle

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._surface_properties = _resolve_surface_properties(fdm)
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = self.params.base_throttle

    def _dynamic_bank_deg(self, speed_kts: float) -> float:
        lp = self.lp
        if speed_kts < lp.hard_recovery_speed_kts:
            return lp.max_bank_recovery_deg
        if speed_kts < lp.soft_recovery_speed_kts:
            return lp.max_bank_slow_deg
        if speed_kts < 95.0:
            return min(12.0, lp.max_bank_normal_deg)
        return lp.max_bank_normal_deg

    def _dynamic_pitch_deg(self, speed_kts: float, recovery_mode: str) -> float:
        lp = self.lp
        if recovery_mode == "hard":
            return max(lp.recovery_pitch_deg, -2.0)
        if recovery_mode == "soft":
            return lp.max_pitch_slow_deg
        return lp.max_pitch_normal_deg

    def _recovery_mode(self, speed_kts: float) -> str:
        lp = self.lp
        if speed_kts < lp.hard_recovery_speed_kts:
            return "hard"
        if speed_kts < lp.soft_recovery_speed_kts:
            return "soft"
        return "none"

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        p = self.params
        lp = self.lp
        state = _read_flight_state(fdm)
        speed = state["speed_kts"]
        recovery_mode = self._recovery_mode(speed)
        recovery_active = recovery_mode != "none"
        energy_priority = recovery_active or speed < lp.recovery_exit_speed_kts

        heading_error_deg = shortest_heading_error_deg(
            command.target_heading_deg, state["heading_deg"]
        )
        altitude_error_ft = command.target_altitude_ft - state["altitude_ft"]
        target_speed = lp.target_cruise_speed_kts
        speed_error_kts = target_speed - speed

        max_bank_deg = self._dynamic_bank_deg(speed)
        max_bank_rad = float(np.deg2rad(max_bank_deg))
        max_pitch_deg = self._dynamic_pitch_deg(speed, recovery_mode)
        max_pitch_rad = float(np.deg2rad(max_pitch_deg))

        heading_gain = p.heading_to_bank_gain
        if recovery_mode == "hard":
            target_bank_rad = 0.0
            heading_gain = 0.0
        elif recovery_mode == "soft":
            heading_gain *= lp.heading_error_gain_slow_multiplier
            target_bank_rad = float(
                np.clip(heading_error_deg * heading_gain, -max_bank_rad, max_bank_rad)
            )
        else:
            target_bank_rad = float(
                np.clip(heading_error_deg * heading_gain, -max_bank_rad, max_bank_rad)
            )

        roll_error = target_bank_rad - state["roll_rad"]
        aileron_raw = p.roll_kp * roll_error - p.roll_kd * state["roll_rate_rad_s"]

        alt_gain = p.altitude_to_pitch_gain
        if speed < lp.altitude_hold_enabled_below_speed_kts or recovery_mode != "none":
            alt_gain *= lp.altitude_error_pitch_gain_slow_multiplier
        if recovery_mode == "hard":
            target_pitch_rad = float(np.deg2rad(lp.recovery_pitch_deg))
        else:
            target_pitch_rad = float(
                np.clip(altitude_error_ft * alt_gain, -max_pitch_rad, max_pitch_rad)
            )
        pitch_error = target_pitch_rad - state["pitch_rad"]
        elevator_raw = p.pitch_kp * pitch_error - p.pitch_kd * state["pitch_rate_rad_s"]

        if recovery_mode == "hard":
            throttle_raw = lp.recovery_throttle
        elif recovery_mode == "soft":
            throttle_raw = lp.recovery_throttle
        elif speed < lp.soft_recovery_speed_kts:
            throttle_raw = 1.0
        elif speed < 95.0:
            throttle_raw = max(0.9, lp.cruise_throttle_base + lp.speed_throttle_gain * speed_error_kts)
        else:
            throttle_raw = float(
                np.clip(
                    lp.cruise_throttle_base + lp.speed_throttle_gain * speed_error_kts,
                    lp.normal_min_throttle,
                    0.95,
                )
            )

        throttle_delta = p.max_throttle_delta_per_step
        if recovery_active:
            throttle_delta = max(throttle_delta, 0.15)

        aileron_cmd = _clip_and_rate_limit(
            aileron_raw, self.prev_aileron_cmd, -0.55, 0.55, p.max_aileron_delta_per_step
        )
        elevator_cmd = _clip_and_rate_limit(
            elevator_raw, self.prev_elevator_cmd, -0.55, 0.55, p.max_elevator_delta_per_step
        )
        throttle_cmd = _clip_and_rate_limit(
            throttle_raw, self.prev_throttle_cmd, lp.normal_min_throttle, 1.0, throttle_delta
        )
        self.prev_aileron_cmd = aileron_cmd
        self.prev_elevator_cmd = elevator_cmd
        self.prev_throttle_cmd = throttle_cmd

        applied: dict[str, bool] = {}
        for control_name, value in (
            ("aileron", aileron_cmd),
            ("elevator", elevator_cmd),
            ("rudder", 0.0),
            ("throttle", throttle_cmd),
        ):
            property_name = self._surface_properties.get(control_name)
            if property_name is not None:
                applied[control_name] = _set_property_safe(fdm, property_name, value)

        return {
            "adapter_name": "EnergyAwareDemoGuidanceAdapter",
            "adapter_class": "EnergyAwareDemoGuidanceAdapter",
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "aileron_cmd": aileron_cmd,
            "elevator_cmd": elevator_cmd,
            "rudder_cmd": 0.0,
            "throttle_cmd": throttle_cmd,
            "target_pitch_deg": float(np.rad2deg(target_pitch_rad)),
            "target_bank_deg": float(np.rad2deg(target_bank_rad)),
            "recovery_active": recovery_active,
            "recovery_mode": recovery_mode,
            "dynamic_max_bank_deg": max_bank_deg,
            "dynamic_max_pitch_deg": max_pitch_deg,
            "energy_priority_active": energy_priority,
            "surface_applied": applied,
        }


class AirspeedFirstGuidanceAdapter(GuidanceAdapter):
    """Airspeed-first teacher: sustain speed before waypoint/altitude pursuit."""

    def __init__(self, params: DemoAssistedParams, learnability: Any) -> None:
        self.params = params
        self.lp = learnability
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = params.base_throttle

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._surface_properties = _resolve_surface_properties(fdm)
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = self.params.base_throttle

    def _airspeed_mode(self, speed_kts: float) -> str:
        lp = self.lp
        if speed_kts < lp.af_hard_floor_speed_kts:
            return "hard"
        if speed_kts < lp.af_min_operational_speed_kts:
            return "soft"
        if speed_kts < 100.0:
            return "speed_build"
        return "normal"

    def _apply_pitch_caps(self, target_pitch_deg: float, speed_kts: float, altitude_ft: float) -> float:
        lp = self.lp
        mode = self._airspeed_mode(speed_kts)
        if mode == "hard":
            pitch = min(target_pitch_deg, lp.af_hard_recovery_pitch_deg)
            pitch = min(pitch, 0.0)
        elif mode == "soft":
            pitch = min(target_pitch_deg, lp.af_soft_recovery_pitch_deg)
            pitch = min(pitch, 0.0)
        elif mode == "speed_build":
            pitch = float(np.clip(target_pitch_deg, -2.0, lp.af_speed_build_pitch_up_limit_deg))
        else:
            pitch = float(np.clip(target_pitch_deg, -5.0, lp.af_normal_pitch_up_limit_deg))

        if speed_kts < 100.0:
            pitch = min(pitch, 2.0)
        if speed_kts < lp.af_min_operational_speed_kts:
            pitch = min(pitch, 0.0)
        if speed_kts < lp.af_hard_floor_speed_kts:
            pitch = min(pitch, 0.0)

        if altitude_ft < lp.af_low_altitude_floor_ft and speed_kts >= lp.af_hard_floor_speed_kts:
            pitch = max(pitch, 0.0)
        return pitch

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        p = self.params
        lp = self.lp
        state = _read_flight_state(fdm)
        speed = state["speed_kts"]
        altitude = state["altitude_ft"]
        pitch_deg = float(np.rad2deg(state["pitch_rad"]))
        mode = self._airspeed_mode(speed)
        if pitch_deg > 12.0 or (pitch_deg > 6.0 and speed < 95.0):
            mode = "hard"
        elif pitch_deg > 6.0 and mode in ("normal", "speed_build"):
            mode = "soft"
        recovery_active = mode in ("hard", "soft", "speed_build")

        heading_error_deg = shortest_heading_error_deg(
            command.target_heading_deg, state["heading_deg"]
        )
        altitude_error_ft = command.target_altitude_ft - altitude
        target_speed = lp.af_target_speed_kts
        speed_error_kts = target_speed - speed

        if mode == "hard":
            heading_gain = 0.0
            alt_gain = 0.0
            max_bank_deg = lp.af_hard_max_bank_deg
            target_pitch_deg = lp.af_hard_recovery_pitch_deg
            throttle_raw = 1.0
        elif mode == "soft":
            heading_gain = 0.2
            alt_gain = 0.0
            max_bank_deg = lp.af_soft_max_bank_deg
            target_pitch_deg = lp.af_soft_recovery_pitch_deg
            throttle_raw = 1.0
        elif mode == "speed_build":
            heading_gain = lp.af_heading_gain_speed_build
            alt_gain = 0.1
            max_bank_deg = lp.af_speed_build_max_bank_deg
            speed_pitch = float(np.clip(-0.08 * speed_error_kts, -2.0, lp.af_speed_build_pitch_up_limit_deg))
            alt_pitch = float(np.clip(altitude_error_ft * alt_gain * 0.00004, -1.0, lp.af_speed_build_pitch_up_limit_deg))
            target_pitch_deg = speed_pitch + alt_pitch
            throttle_raw = 1.0
        else:
            heading_gain = 1.0
            alt_gain = 0.25
            max_bank_deg = lp.af_normal_max_bank_deg
            speed_pitch = float(np.clip(-0.05 * speed_error_kts, -3.0, 2.0))
            alt_pitch = float(np.clip(altitude_error_ft * alt_gain * 0.00003, -2.0, lp.af_normal_pitch_up_limit_deg))
            target_pitch_deg = speed_pitch + alt_pitch
            throttle_raw = float(
                np.clip(
                    max(0.85, lp.af_cruise_throttle_base + lp.af_speed_gain * speed_error_kts),
                    0.85,
                    1.0,
                )
            )

        target_pitch_deg = self._apply_pitch_caps(target_pitch_deg, speed, altitude)
        max_bank_rad = float(np.deg2rad(max_bank_deg))
        target_pitch_rad = float(np.deg2rad(target_pitch_deg))

        if mode == "hard":
            target_bank_rad = 0.0
        else:
            effective_heading_gain = p.heading_to_bank_gain * heading_gain
            target_bank_rad = float(
                np.clip(heading_error_deg * effective_heading_gain, -max_bank_rad, max_bank_rad)
            )

        roll_error = target_bank_rad - state["roll_rad"]
        aileron_raw = p.roll_kp * roll_error - p.roll_kd * state["roll_rate_rad_s"]
        pitch_error = target_pitch_rad - state["pitch_rad"]
        pitch_kp = 1.6 if mode in ("hard", "soft", "speed_build") else p.pitch_kp
        elevator_raw = pitch_kp * pitch_error - p.pitch_kd * state["pitch_rate_rad_s"]
        if pitch_deg > 8.0 and speed < 100.0:
            elevator_raw = max(elevator_raw, 0.4)

        throttle_delta = p.max_throttle_delta_per_step
        elevator_delta = p.max_elevator_delta_per_step
        aileron_delta = p.max_aileron_delta_per_step
        if recovery_active:
            throttle_delta = max(throttle_delta, 0.25)
            elevator_delta = 0.18 if mode in ("hard", "soft") else 0.12
            aileron_delta = max(aileron_delta, 0.08)

        if pitch_deg > 10.0:
            elevator_surface = 0.55
            self.prev_elevator_cmd = -0.55
        else:
            elevator_internal = _clip_and_rate_limit(
                elevator_raw, self.prev_elevator_cmd, -0.55, 0.55, elevator_delta
            )
            self.prev_elevator_cmd = elevator_internal
            elevator_surface = -elevator_internal
        elevator_cmd = elevator_surface

        aileron_cmd = _clip_and_rate_limit(
            aileron_raw, self.prev_aileron_cmd, -0.55, 0.55, aileron_delta
        )
        throttle_cmd = _clip_and_rate_limit(
            throttle_raw, self.prev_throttle_cmd, 0.35, 1.0, throttle_delta
        )
        self.prev_aileron_cmd = aileron_cmd
        self.prev_throttle_cmd = throttle_cmd

        applied: dict[str, bool] = {}
        for control_name, value in (
            ("aileron", aileron_cmd),
            ("elevator", elevator_cmd),
            ("rudder", 0.0),
            ("throttle", throttle_cmd),
        ):
            property_name = self._surface_properties.get(control_name)
            if property_name is not None:
                applied[control_name] = _set_property_safe(fdm, property_name, value)

        return {
            "adapter_name": "AirspeedFirstGuidanceAdapter",
            "adapter_class": "AirspeedFirstGuidanceAdapter",
            "airspeed_first_mode": mode,
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "target_pitch_deg": target_pitch_deg,
            "target_bank_deg": float(np.rad2deg(target_bank_rad)),
            "heading_gain_effective": heading_gain,
            "altitude_gain_effective": alt_gain,
            "aileron_cmd": aileron_cmd,
            "elevator_cmd": elevator_cmd,
            "rudder_cmd": 0.0,
            "throttle_cmd": throttle_cmd,
            "recovery_active": recovery_active,
            "recovery_mode": mode,
            "dynamic_max_bank_deg": max_bank_deg,
            "dynamic_max_pitch_deg": abs(target_pitch_deg),
            "surface_applied": applied,
        }


class SafeGuidanceAdapter(GuidanceAdapter):
    """Crash-aware guidance adapter with rate limits and recovery mode."""

    def __init__(
        self, params: SafeGuidanceParams | None = None, **kwargs: float
    ) -> None:
        if params is None:
            valid = {field.name for field in fields(SafeGuidanceParams)}
            params = SafeGuidanceParams(
                **{key: value for key, value in kwargs.items() if key in valid}
            )
        self.params = params
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = params.base_throttle

    def reset(self, fdm: jsbsim.FGFDMExec) -> None:
        self._surface_properties = _resolve_surface_properties(fdm)
        self.prev_aileron_cmd = 0.0
        self.prev_elevator_cmd = 0.0
        self.prev_throttle_cmd = self.params.base_throttle

    def apply_command(
        self, fdm: jsbsim.FGFDMExec, command: GuidanceCommand
    ) -> dict[str, Any]:
        p = self.params
        state = _read_flight_state(fdm)

        heading_error_deg = shortest_heading_error_deg(
            command.target_heading_deg, state["heading_deg"]
        )
        altitude_error_ft = command.target_altitude_ft - state["altitude_ft"]
        speed_error_kts = command.target_speed_kts - state["speed_kts"]

        recovery_mode = (
            state["altitude_ft"] < p.min_safe_altitude_ft
            or state["speed_kts"] < p.stall_speed_kts
        )

        if recovery_mode:
            target_bank_rad = 0.0
            roll_error = target_bank_rad - state["roll_rad"]
            aileron_raw = p.roll_kp * roll_error - p.roll_kd * state["roll_rate_rad_s"]
            pitch_error = p.recovery_pitch_rad - state["pitch_rad"]
            elevator_raw = (
                p.pitch_kp * pitch_error - p.pitch_kd * state["pitch_rate_rad_s"]
            )
            throttle_raw = p.recovery_throttle
            target_pitch_rad = p.recovery_pitch_rad
        else:
            target_bank_rad = float(
                np.clip(
                    heading_error_deg * p.heading_to_bank_gain,
                    -p.max_bank_rad,
                    p.max_bank_rad,
                )
            )
            roll_error = target_bank_rad - state["roll_rad"]
            aileron_raw = p.roll_kp * roll_error - p.roll_kd * state["roll_rate_rad_s"]

            target_pitch_rad = float(
                np.clip(
                    altitude_error_ft * p.altitude_to_pitch_gain,
                    -p.max_pitch_rad,
                    p.max_pitch_rad,
                )
            )
            pitch_error = target_pitch_rad - state["pitch_rad"]
            elevator_raw = (
                p.pitch_kp * pitch_error - p.pitch_kd * state["pitch_rate_rad_s"]
            )
            throttle_raw = p.base_throttle + p.speed_gain * speed_error_kts

        aileron_cmd = _clip_and_rate_limit(
            aileron_raw,
            self.prev_aileron_cmd,
            -0.6,
            0.6,
            p.max_aileron_delta_per_step,
        )
        elevator_cmd = _clip_and_rate_limit(
            elevator_raw,
            self.prev_elevator_cmd,
            -0.6,
            0.6,
            p.max_elevator_delta_per_step,
        )
        throttle_cmd = _clip_and_rate_limit(
            throttle_raw,
            self.prev_throttle_cmd,
            0.35,
            1.0,
            p.max_throttle_delta_per_step,
        )
        rudder_cmd = 0.0

        self.prev_aileron_cmd = aileron_cmd
        self.prev_elevator_cmd = elevator_cmd
        self.prev_throttle_cmd = throttle_cmd

        applied: dict[str, bool] = {}
        for control_name, value in (
            ("aileron", aileron_cmd),
            ("elevator", elevator_cmd),
            ("rudder", rudder_cmd),
            ("throttle", throttle_cmd),
        ):
            property_name = self._surface_properties.get(control_name)
            if property_name is not None:
                applied[control_name] = _set_property_safe(fdm, property_name, value)

        return {
            "adapter_name": "SafeGuidanceAdapter",
            "adapter_status": "active",
            "fdm_command_applied": any(applied.values()),
            "recovery_mode": recovery_mode,
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "target_bank_rad": target_bank_rad,
            "target_pitch_rad": target_pitch_rad,
            "roll_rate_rad_s": state["roll_rate_rad_s"],
            "pitch_rate_rad_s": state["pitch_rate_rad_s"],
            "aileron_cmd": aileron_cmd,
            "elevator_cmd": elevator_cmd,
            "rudder_cmd": rudder_cmd,
            "throttle_cmd": throttle_cmd,
            "current_roll_rad": state["roll_rad"],
            "current_pitch_rad": state["pitch_rad"],
            "current_altitude_ft": state["altitude_ft"],
            "current_speed_kts": state["speed_kts"],
            "surface_properties": dict(self._surface_properties),
            "surface_applied": applied,
            "params": asdict(p),
        }
