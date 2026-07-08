"""Minimal JSBSim + Gymnasium environment with surface and guidance control modes."""

from __future__ import annotations

import warnings
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import jsbsim
import numpy as np
from gymnasium import spaces

from .engine_start import auto_start_engine
from .guidance_adapter import (
    GuidanceAdapter,
    GuidanceCommand,
    GuidanceState,
    PlaceholderGuidanceAdapter,
)


OBSERVATION_KEYS = (
    "position/h-sl-ft",
    "velocities/vc-kts",
    "attitude/phi-rad",
    "attitude/theta-rad",
    "attitude/psi-rad",
    "velocities/p-rad_sec",
    "velocities/q-rad_sec",
    "velocities/r-rad_sec",
)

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

GUIDANCE_DELTA_RANGES = {
    "altitude_ft": 500.0,
    "speed_kts": 20.0,
    "heading_deg": 30.0,
}

POSITION_PROPERTY_CANDIDATES = {
    "lat_deg": ("position/lat-geod-deg",),
    "lon_deg": ("position/long-gc-deg",),
    "local_y_m": ("position/distance-from-start-lat-mt",),
    "local_x_m": ("position/distance-from-start-lon-mt",),
}

INITIAL_CONDITION_PROPERTIES = (
    ("ic/h-sl-ft", "init_altitude_ft"),
    ("ic/vc-kts", "init_speed_kts"),
    ("ic/psi-true-deg", "init_heading_deg"),
    ("ic/theta-deg", "init_pitch_deg"),
    ("ic/phi-deg", "init_roll_deg"),
    ("ic/gamma-deg", "init_gamma_deg"),
)


def shortest_heading_error_deg(target_deg: float, current_deg: float) -> float:
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def compute_tracking_reward(
    target_altitude_ft: float,
    target_speed_kts: float,
    target_heading_deg: float,
    current_altitude_ft: float,
    current_speed_kts: float,
    current_heading_deg: float,
) -> tuple[float, float, float, float]:
    heading_error_deg = shortest_heading_error_deg(
        target_heading_deg, current_heading_deg
    )
    altitude_error_ft = target_altitude_ft - current_altitude_ft
    speed_error_kts = target_speed_kts - current_speed_kts

    heading_penalty = abs(heading_error_deg) / 30.0
    altitude_penalty = abs(altitude_error_ft) / 500.0
    speed_penalty = abs(speed_error_kts) / 20.0
    tracking_reward = -(heading_penalty + altitude_penalty + speed_penalty)
    return (
        tracking_reward,
        heading_error_deg,
        altitude_error_ft,
        speed_error_kts,
    )


class JSBSimGymEnv(gym.Env):
    """Gymnasium wrapper around JSBSim FGFDMExec for benchmark smoke tests."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        control_mode: str = "surface",
        max_steps: int = 100,
        aircraft_model: str = "c172p",
        sim_steps_per_env_step: int = 1,
        guidance_adapter: GuidanceAdapter | None = None,
        target_altitude_ft: float | None = None,
        target_speed_kts: float | None = None,
        target_heading_deg: float | None = None,
        init_altitude_ft: float = 3000.0,
        init_speed_kts: float = 100.0,
        init_heading_deg: float = 0.0,
        init_pitch_deg: float = 0.0,
        init_roll_deg: float = 0.0,
        init_gamma_deg: float = 0.0,
        auto_start_engine: bool = False,
        engine_cruise_throttle: float = 0.8,
    ) -> None:
        super().__init__()

        if control_mode not in {"surface", "guidance"}:
            raise ValueError("control_mode must be 'surface' or 'guidance'")

        self.control_mode = control_mode
        self.max_steps = max_steps
        self.aircraft_model = aircraft_model
        self.sim_steps_per_env_step = sim_steps_per_env_step
        self.package_root = Path(jsbsim.__file__).resolve().parent
        self.property_warnings: list[str] = []
        self._resolved_surface_properties: dict[str, str | None] = {}
        self.step_count = 0
        self.fdm: jsbsim.FGFDMExec | None = None

        self._initial_target_altitude_ft = target_altitude_ft
        self._initial_target_speed_kts = target_speed_kts
        self._initial_target_heading_deg = target_heading_deg
        self.init_altitude_ft = init_altitude_ft
        self.init_speed_kts = init_speed_kts
        self.init_heading_deg = init_heading_deg
        self.init_pitch_deg = init_pitch_deg
        self.init_roll_deg = init_roll_deg
        self.init_gamma_deg = init_gamma_deg
        self.auto_start_engine = auto_start_engine
        self.engine_cruise_throttle = engine_cruise_throttle
        self._origin_lat_deg: float | None = None
        self._origin_lon_deg: float | None = None
        self.target_altitude_ft = 0.0
        self.target_speed_kts = 0.0
        self.target_heading_deg = 0.0

        if control_mode == "guidance":
            self.guidance_adapter = guidance_adapter or PlaceholderGuidanceAdapter()
        else:
            self.guidance_adapter = guidance_adapter

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(OBSERVATION_KEYS),),
            dtype=np.float32,
        )

        if control_mode == "surface":
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )

    def _apply_initial_conditions(self) -> dict[str, Any]:
        assert self.fdm is not None
        values = {
            "init_altitude_ft": self.init_altitude_ft,
            "init_speed_kts": self.init_speed_kts,
            "init_heading_deg": self.init_heading_deg,
            "init_pitch_deg": self.init_pitch_deg,
            "init_roll_deg": self.init_roll_deg,
            "init_gamma_deg": self.init_gamma_deg,
        }
        applied: dict[str, bool] = {}
        for property_name, value_key in INITIAL_CONDITION_PROPERTIES:
            applied[property_name] = self._set_property_safe(
                property_name, values[value_key]
            )
        return {"initial_conditions": values, "ic_properties_applied": applied}

    def _read_property_first(
        self, candidates: tuple[str, ...], default: float = 0.0
    ) -> float:
        assert self.fdm is not None
        for property_name in candidates:
            try:
                return float(self.fdm.get_property_value(property_name))
            except Exception:
                continue
        message = f"No JSBSim property found; tried {candidates}"
        if message not in self.property_warnings:
            self.property_warnings.append(message)
            warnings.warn(message)
        return default

    def _get_position_info(self) -> dict[str, float]:
        assert self.fdm is not None
        lat_deg = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lat_deg"])
        lon_deg = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lon_deg"])

        local_y_m = self._read_property_first(
            POSITION_PROPERTY_CANDIDATES["local_y_m"], default=float("nan")
        )
        local_x_m = self._read_property_first(
            POSITION_PROPERTY_CANDIDATES["local_x_m"], default=float("nan")
        )

        if self._origin_lat_deg is None:
            self._origin_lat_deg = lat_deg
            self._origin_lon_deg = lon_deg

        if np.isnan(local_x_m) or np.isnan(local_y_m):
            lat_scale = 111_320.0
            lon_scale = 111_320.0 * np.cos(np.deg2rad(self._origin_lat_deg or 0.0))
            local_y_m = (lat_deg - (self._origin_lat_deg or 0.0)) * lat_scale
            local_x_m = (lon_deg - (self._origin_lon_deg or 0.0)) * lon_scale

        return {
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
            "local_x_m": float(local_x_m),
            "local_y_m": float(local_y_m),
        }

    def _get_flight_state_info(self) -> dict[str, float]:
        obs = self._get_observation()
        return {
            "altitude_ft": float(obs[0]),
            "speed_kts": float(obs[1]),
            "roll_rad": float(obs[2]),
            "pitch_rad": float(obs[3]),
            "heading_deg": float(np.rad2deg(obs[4]) % 360.0),
            "roll_deg": float(np.rad2deg(obs[2])),
            "pitch_deg": float(np.rad2deg(obs[3])),
        }

    def _get_extended_state_info(self) -> dict[str, float]:
        flight = self._get_flight_state_info()
        position = self._get_position_info()
        sim_time_sec = self._read_property_first(("simulation/sim-time-sec",))
        ground_distance_m_from_start = float(
            math.hypot(position["local_x_m"], position["local_y_m"])
        )
        return {
            **flight,
            **position,
            "sim_time_sec": sim_time_sec,
            "ground_distance_m_from_start": ground_distance_m_from_start,
        }

    def _init_fdm(self) -> dict[str, Any]:
        fdm = jsbsim.FGFDMExec(str(self.package_root))
        fdm.set_debug_level(0)
        if not fdm.load_model(self.aircraft_model):
            raise RuntimeError(f"Failed to load aircraft model: {self.aircraft_model}")
        self.fdm = fdm
        ic_info = self._apply_initial_conditions()
        if not fdm.run_ic():
            raise RuntimeError("FGFDMExec.run_ic() failed during initialization")
        if self.control_mode == "surface":
            self._resolve_surface_properties()
        ic_info["post_ic_state"] = self._get_flight_state_info()
        if self.auto_start_engine:
            ic_info["engine_start"] = self._auto_start_engine()
        return ic_info

    def _auto_start_engine(self) -> dict[str, Any]:
        assert self.fdm is not None
        result = auto_start_engine(
            self.fdm, cruise_throttle=self.engine_cruise_throttle
        )
        return {
            "success": result.success,
            "strategy": result.strategy,
            "rpm_max": result.rpm_max,
            "thrust_max": result.thrust_max,
            "running_final": result.running_final,
            "notes": result.notes,
        }

    def _resolve_surface_properties(self) -> None:
        assert self.fdm is not None
        self._resolved_surface_properties = {}
        for control_name, candidates in SURFACE_PROPERTY_CANDIDATES.items():
            resolved = None
            for property_name in candidates:
                try:
                    self.fdm.get_property_value(property_name)
                    resolved = property_name
                    break
                except Exception:
                    continue
            self._resolved_surface_properties[control_name] = resolved
            if resolved is None:
                message = (
                    f"No JSBSim property found for {control_name}; "
                    f"tried {candidates}"
                )
                self.property_warnings.append(message)
                warnings.warn(message)

    def _get_observation(self) -> np.ndarray:
        assert self.fdm is not None
        values = []
        for key in OBSERVATION_KEYS:
            values.append(float(self.fdm.get_property_value(key)))
        return np.asarray(values, dtype=np.float32)

    def _get_guidance_state(self) -> GuidanceState:
        obs = self._get_observation()
        return GuidanceState(
            altitude_ft=float(obs[0]),
            speed_kts=float(obs[1]),
            heading_deg=float(np.rad2deg(obs[4]) % 360.0),
        )

    def _initialize_targets(self) -> None:
        state = self._get_guidance_state()
        self.target_altitude_ft = (
            self._initial_target_altitude_ft
            if self._initial_target_altitude_ft is not None
            else state.altitude_ft
        )
        self.target_speed_kts = (
            self._initial_target_speed_kts
            if self._initial_target_speed_kts is not None
            else state.speed_kts
        )
        self.target_heading_deg = (
            self._initial_target_heading_deg
            if self._initial_target_heading_deg is not None
            else state.heading_deg
        )

    def set_targets(
        self,
        target_altitude_ft: float,
        target_speed_kts: float,
        target_heading_deg: float,
    ) -> None:
        """Set fixed tracking targets for guidance mode (Task-01)."""
        self.target_altitude_ft = float(target_altitude_ft)
        self.target_speed_kts = max(0.0, float(target_speed_kts))
        self.target_heading_deg = float(target_heading_deg) % 360.0

    def _set_property_safe(self, property_name: str, value: float) -> bool:
        assert self.fdm is not None
        try:
            self.fdm.set_property_value(property_name, float(value))
            return True
        except Exception as exc:
            message = f"Failed to set {property_name}={value}: {exc}"
            if message not in self.property_warnings:
                self.property_warnings.append(message)
                warnings.warn(message)
            return False

    def _apply_surface_action(self, action: np.ndarray) -> None:
        clipped = np.asarray(action, dtype=np.float32).copy()
        clipped[0:3] = np.clip(clipped[0:3], -1.0, 1.0)
        clipped[3] = np.clip(clipped[3], 0.0, 1.0)

        mapping = {
            "aileron": clipped[0],
            "elevator": clipped[1],
            "rudder": clipped[2],
            "throttle": clipped[3],
        }
        for control_name, value in mapping.items():
            property_name = self._resolved_surface_properties.get(control_name)
            if property_name is not None:
                self._set_property_safe(property_name, value)

    def _apply_guidance_action(self, action: np.ndarray) -> dict[str, Any]:
        normalized = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        altitude_delta_ft = float(normalized[0] * GUIDANCE_DELTA_RANGES["altitude_ft"])
        speed_delta_kts = float(normalized[1] * GUIDANCE_DELTA_RANGES["speed_kts"])
        heading_delta_deg = float(normalized[2] * GUIDANCE_DELTA_RANGES["heading_deg"])

        self.target_altitude_ft += altitude_delta_ft
        self.target_speed_kts = max(0.0, self.target_speed_kts + speed_delta_kts)
        self.target_heading_deg = (
            self.target_heading_deg + heading_delta_deg
        ) % 360.0

        command = GuidanceCommand(
            target_altitude_ft=self.target_altitude_ft,
            target_speed_kts=self.target_speed_kts,
            target_heading_deg=self.target_heading_deg,
        )
        assert self.fdm is not None
        assert self.guidance_adapter is not None
        adapter_info = self.guidance_adapter.apply_command(self.fdm, command)
        return adapter_info

    def _build_tracking_info(self) -> dict[str, Any]:
        state = self._get_guidance_state()
        tracking_reward, heading_error_deg, altitude_error_ft, speed_error_kts = (
            compute_tracking_reward(
                self.target_altitude_ft,
                self.target_speed_kts,
                self.target_heading_deg,
                state.altitude_ft,
                state.speed_kts,
                state.heading_deg,
            )
        )
        return {
            "target_altitude_ft": self.target_altitude_ft,
            "target_speed_kts": self.target_speed_kts,
            "target_heading_deg": self.target_heading_deg,
            "current_altitude_ft": state.altitude_ft,
            "current_speed_kts": state.speed_kts,
            "current_heading_deg": state.heading_deg,
            "heading_error_deg": heading_error_deg,
            "altitude_error_ft": altitude_error_ft,
            "speed_error_kts": speed_error_kts,
            "tracking_reward": tracking_reward,
        }

    def _advance_simulation(self) -> None:
        assert self.fdm is not None
        for _ in range(self.sim_steps_per_env_step):
            if not self.fdm.run():
                break

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0
        self.property_warnings = []
        self._origin_lat_deg = None
        self._origin_lon_deg = None
        ic_info = self._init_fdm()

        if self.control_mode == "guidance":
            assert self.guidance_adapter is not None
            assert self.fdm is not None
            self.guidance_adapter.reset(self.fdm)
            self._initialize_targets()

        obs = self._get_observation()
        info: dict[str, Any] = {
            "control_mode": self.control_mode,
            "aircraft_model": self.aircraft_model,
            "property_warnings": list(self.property_warnings),
            **ic_info,
        }
        info.update(self._get_extended_state_info())
        if self.control_mode == "guidance":
            info.update(self._build_tracking_info())
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.fdm is None:
            raise RuntimeError("Environment is not initialized. Call reset() first.")

        info: dict[str, Any] = {"control_mode": self.control_mode}
        guidance_adapter_info: dict[str, Any] | None = None

        if self.control_mode == "surface":
            self._apply_surface_action(action)
        else:
            guidance_adapter_info = self._apply_guidance_action(action)

        self._advance_simulation()
        self.step_count += 1

        obs = self._get_observation()
        if self.control_mode == "surface":
            reward = 0.0
        else:
            tracking_info = self._build_tracking_info()
            reward = float(tracking_info["tracking_reward"])
            info.update(tracking_info)
            info["guidance_adapter_info"] = guidance_adapter_info
        terminated = False
        truncated = self.step_count >= self.max_steps
        info["step_count"] = self.step_count
        info.update(self._get_extended_state_info())
        if self.property_warnings:
            info["property_warnings"] = list(self.property_warnings)
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self.fdm = None
