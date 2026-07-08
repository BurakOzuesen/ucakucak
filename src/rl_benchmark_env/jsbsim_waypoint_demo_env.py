"""JSBSim-backed RL waypoint environment (demo + training campaign)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import jsbsim
import numpy as np
from gymnasium import spaces

from .curriculum_config import CurriculumParams, get_curriculum_params
from .learnability_config import LearnabilityParams
from .strategy_config import (
    ActionStrategyParams,
    DEFAULT_ACTION_STRATEGY,
    DEFAULT_REWARD_STRATEGY,
    RewardStrategyParams,
)
from .engine_start import auto_start_engine, read_rpm, read_thrust
from .guidance_adapter import (
    AirspeedFirstGuidanceAdapter,
    DemoAssistedGuidanceAdapter,
    DemoAssistedParams,
    EnergyAwareDemoGuidanceAdapter,
    GuidanceCommand,
    shortest_heading_error_deg,
)
from .jsbsim_gym_env import (
    INITIAL_CONDITION_PROPERTIES,
    POSITION_PROPERTY_CANDIDATES,
    SURFACE_PROPERTY_CANDIDATES,
)

CurriculumMode = Literal[
    "multi",
    "single_easy",
    "single_medium",
    "random_3wp_easy",
    "random_3wp_medium",
    "random_5wp_stretch",
    "demo_3wp",
    "demo_3wp_randomized",
    "demo_3wp_randomized_easy",
    "demo_3wp_randomized_easy_northbound",
    "demo_3wp_randomized_ultra_easy",
    "demo_3wp_randomized_medium",
    "demo_3wp_randomized_full",
]
RewardMode = Literal["demo", "campaign"]
ObservationMode = Literal["demo", "campaign"]
LearnabilityMode = Literal["off", "teacher", "residual"]

LEGACY_DEMO_ACTION = {"heading_deg": 30.0, "altitude_ft": 300.0, "speed_kts": 15.0}
CAMPAIGN_ACTION = {"heading_deg": 45.0, "altitude_ft": 300.0, "speed_kts": 20.0}

DEMO_OBS_SCALES = {
    "distance_m": 2500.0,
    "bearing_deg": 180.0,
    "altitude_ft": 500.0,
    "speed_kts": 30.0,
    "heading_deg": 360.0,
    "speed_kts_state": 150.0,
    "altitude_ft_state": 10000.0,
    "waypoint_index": 2.0,
    "roll_deg": 90.0,
}


@dataclass
class Waypoint:
    x_m: float
    y_m: float
    captured: bool = False


class JSBSimWaypointDemoEnv(gym.Env):
    """JSBSim-backed assisted waypoint env for demo and RL training campaign."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        curriculum_mode: CurriculumMode = "multi",
        curriculum_params: CurriculumParams | None = None,
        reward_mode: RewardMode | None = None,
        observation_mode: ObservationMode | None = None,
        max_steps: int | None = None,
        sim_steps_per_env_step: int = 5,
        capture_radius_m: float | None = None,
        cruise_altitude_ft: float = 3000.0,
        cruise_speed_kts: float = 100.0,
        min_safe_altitude_ft: float | None = None,
        min_safe_speed_kts: float | None = None,
        max_abs_roll_deg: float | None = None,
        single_easy_waypoint_x_m: float = 300.0,
        single_easy_waypoint_y_range_m: tuple[float, float] = (-50.0, 50.0),
        learnability_mode: LearnabilityMode = "off",
        learnability_params: LearnabilityParams | None = None,
        reward_strategy: RewardStrategyParams | None = None,
        action_strategy: ActionStrategyParams | None = None,
        diagnostic_mode: bool = False,
        diagnostic_heading_audit: bool = False,
    ) -> None:
        super().__init__()
        self.curriculum_mode = curriculum_mode
        self.sim_steps_per_env_step = sim_steps_per_env_step
        self.cruise_altitude_ft = cruise_altitude_ft
        self.cruise_speed_kts = cruise_speed_kts
        self.single_easy_waypoint_x_m = single_easy_waypoint_x_m
        self.single_easy_waypoint_y_range_m = single_easy_waypoint_y_range_m
        self.learnability_mode = learnability_mode
        self.learnability_params = learnability_params or LearnabilityParams()
        self.reward_strategy = reward_strategy or DEFAULT_REWARD_STRATEGY
        self.action_strategy = action_strategy or DEFAULT_ACTION_STRATEGY
        self.diagnostic_mode = diagnostic_mode
        self.diagnostic_heading_audit = diagnostic_heading_audit or diagnostic_mode
        self._commanded_heading_deg = 0.0
        self._recovery_grace_remaining = 0
        self._init_heading_offset_deg = 0.0
        self._post_capture_hold_steps = 0
        self._post_capture_recovery_remaining = 0
        self._defer_mission_termination_steps = 0
        self._defer_termination_remaining = 0
        self._continuation_target_xy: tuple[float, float] | None = None
        self._mission_deferred = False
        self._start_local_x_m = 0.0
        self._start_local_y_m = 0.0
        self._guidance_hold: dict[str, float] | None = None

        campaign_modes = {
            "single_medium",
            "random_3wp_easy",
            "random_3wp_medium",
            "random_5wp_stretch",
            "demo_3wp",
            "demo_3wp_randomized",
            "demo_3wp_randomized_easy",
            "demo_3wp_randomized_easy_northbound",
            "demo_3wp_randomized_medium",
            "demo_3wp_randomized_full",
        }
        is_campaign_mode = curriculum_mode in campaign_modes or (
            curriculum_mode == "single_easy" and curriculum_params is not None
        )

        if curriculum_params is not None:
            self.params = curriculum_params
        elif curriculum_mode in campaign_modes or curriculum_mode == "single_easy":
            try:
                self.params = get_curriculum_params(curriculum_mode)
            except ValueError:
                self.params = None
        else:
            self.params = None

        if reward_mode is not None:
            self.reward_mode = reward_mode
        elif is_campaign_mode and curriculum_params is not None:
            self.reward_mode = "campaign"
        elif curriculum_mode == "single_easy" and curriculum_params is None:
            self.reward_mode = "demo"
        elif curriculum_mode in campaign_modes:
            self.reward_mode = "campaign"
        else:
            self.reward_mode = "demo"

        if observation_mode is not None:
            self.observation_mode = observation_mode
        else:
            self.observation_mode = "campaign" if self.reward_mode == "campaign" else "demo"

        self._configure_from_params_or_legacy(
            max_steps,
            capture_radius_m,
            min_safe_altitude_ft,
            min_safe_speed_kts,
            max_abs_roll_deg,
        )

        self.package_root = Path(jsbsim.__file__).resolve().parent
        self.adapter = self._make_adapter()
        self.fdm: jsbsim.FGFDMExec | None = None
        self._origin_lat_deg: float | None = None
        self._origin_lon_deg: float | None = None
        self._origin_local_x_m = 0.0
        self._origin_local_y_m = 0.0

        self.step_count = 0
        self.waypoints: list[Waypoint] = []
        self.active_waypoint_index = 0
        self.captured_count = 0
        self.prev_distance_m = 0.0
        self.initial_distance_m = 1.0
        self.episode_reward = 0.0
        self.target_altitude_ft = cruise_altitude_ft
        self.target_speed_kts = cruise_speed_kts
        self.target_heading_deg = 0.0

        obs_dim = 11 if self.observation_mode == "campaign" else 8
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _configure_from_params_or_legacy(
        self,
        max_steps: int | None,
        capture_radius_m: float | None,
        min_safe_altitude_ft: float | None,
        min_safe_speed_kts: float | None,
        max_abs_roll_deg: float | None,
    ) -> None:
        if self.params is not None and self.reward_mode == "campaign":
            self.max_steps = max_steps if max_steps is not None else self.params.max_steps
            self.capture_radius_m = (
                capture_radius_m if capture_radius_m is not None else self.params.capture_radius_m
            )
            self.min_safe_altitude_ft = (
                min_safe_altitude_ft
                if min_safe_altitude_ft is not None
                else self.params.min_safe_altitude_ft
            )
            self.min_safe_speed_kts = (
                min_safe_speed_kts
                if min_safe_speed_kts is not None
                else self.params.min_safe_speed_kts
            )
            self.max_abs_roll_deg = (
                max_abs_roll_deg
                if max_abs_roll_deg is not None
                else self.params.max_abs_roll_deg
            )
            self._distance_scale = self.params.distance_scale_m
            self._action_ranges = {
                "heading_deg": self.params.heading_action_deg,
                "altitude_ft": self.params.altitude_action_ft,
                "speed_kts": self.params.speed_action_kts,
            }
            self._wp_index_scale = max(1.0, float(self.params.n_waypoints - 1))
            return

        if self.curriculum_mode == "single_easy":
            self.max_steps = max_steps if max_steps is not None else 500
            self.capture_radius_m = capture_radius_m if capture_radius_m is not None else 250.0
            self.min_safe_altitude_ft = (
                min_safe_altitude_ft if min_safe_altitude_ft is not None else 1200.0
            )
            self.min_safe_speed_kts = (
                min_safe_speed_kts if min_safe_speed_kts is not None else 45.0
            )
            self.max_abs_roll_deg = (
                max_abs_roll_deg if max_abs_roll_deg is not None else 80.0
            )
            self._distance_scale = 600.0
            self._wp_index_scale = 1.0
        else:
            self.max_steps = max_steps if max_steps is not None else 500
            self.capture_radius_m = capture_radius_m if capture_radius_m is not None else 200.0
            self.min_safe_altitude_ft = (
                min_safe_altitude_ft if min_safe_altitude_ft is not None else 1500.0
            )
            self.min_safe_speed_kts = (
                min_safe_speed_kts if min_safe_speed_kts is not None else 55.0
            )
            self.max_abs_roll_deg = (
                max_abs_roll_deg if max_abs_roll_deg is not None else 70.0
            )
            self._distance_scale = DEMO_OBS_SCALES["distance_m"]
            self._wp_index_scale = DEMO_OBS_SCALES["waypoint_index"]

        self._action_ranges = (
            LEGACY_DEMO_ACTION if self.reward_mode == "demo" else CAMPAIGN_ACTION
        )

    def _max_bank_rad(self) -> float:
        lp = self.learnability_params
        if lp.max_bank_deg > 0.0:
            return math.radians(lp.max_bank_deg)
        if self.learnability_mode in ("teacher", "residual"):
            return 0.12
        if self.curriculum_mode == "single_easy" and self.reward_mode == "demo":
            return 0.18
        return 0.20

    def _make_adapter(
        self,
    ) -> DemoAssistedGuidanceAdapter | EnergyAwareDemoGuidanceAdapter | AirspeedFirstGuidanceAdapter:
        max_bank = self._max_bank_rad()
        demo_params = DemoAssistedParams(
            heading_to_bank_gain=0.004 if self.learnability_mode in ("teacher", "residual") else 0.007,
            max_bank_rad=max_bank,
            roll_kp=0.65 if self.learnability_mode in ("teacher", "residual") else 0.75,
            roll_kd=0.40 if self.learnability_mode in ("teacher", "residual") else 0.35,
            altitude_to_pitch_gain=0.00012 if self.learnability_mode in ("teacher", "residual") else 0.00018,
            max_pitch_rad=0.08 if self.learnability_mode in ("teacher", "residual") else 0.10,
            pitch_kp=0.7,
            pitch_kd=0.35,
            base_throttle=0.75 if self.learnability_mode in ("teacher", "residual") else 0.72,
            speed_gain=0.014 if self.learnability_mode in ("teacher", "residual") else 0.012,
            max_aileron_delta_per_step=0.04 if self.learnability_mode in ("teacher", "residual") else 0.06,
            max_elevator_delta_per_step=0.04 if self.learnability_mode in ("teacher", "residual") else 0.06,
        )
        if self.learnability_params.airspeed_first_guidance:
            return AirspeedFirstGuidanceAdapter(
                params=demo_params,
                learnability=self.learnability_params,
            )
        if self.learnability_params.energy_aware_guidance:
            return EnergyAwareDemoGuidanceAdapter(
                params=demo_params,
                learnability=self.learnability_params,
            )
        return DemoAssistedGuidanceAdapter(params=demo_params)

    def _energy_params_snapshot(self) -> dict[str, Any]:
        lp = self.learnability_params
        return {
            "energy_aware_guidance": lp.energy_aware_guidance,
            "airspeed_first_guidance": lp.airspeed_first_guidance,
            "target_cruise_speed_kts": lp.target_cruise_speed_kts,
            "hard_recovery_speed_kts": lp.hard_recovery_speed_kts,
            "soft_recovery_speed_kts": lp.soft_recovery_speed_kts,
            "recovery_exit_speed_kts": lp.recovery_exit_speed_kts,
            "recovery_pitch_deg": lp.recovery_pitch_deg,
            "af_target_speed_kts": lp.af_target_speed_kts,
            "af_hard_floor_speed_kts": lp.af_hard_floor_speed_kts,
            "af_min_operational_speed_kts": lp.af_min_operational_speed_kts,
        }

    def _build_adapter_step_info(
        self, state: dict[str, float], adapter_info: dict[str, Any] | None
    ) -> dict[str, Any]:
        ai = adapter_info or {}
        return {
            "adapter_class": ai.get("adapter_class", ai.get("adapter_name", type(self.adapter).__name__)),
            "energy_aware_enabled": bool(self.learnability_params.energy_aware_guidance),
            "airspeed_first_enabled": bool(self.learnability_params.airspeed_first_guidance),
            "recovery_active": bool(ai.get("recovery_active", False)),
            "recovery_mode": ai.get("recovery_mode", ai.get("airspeed_first_mode", "none")),
            "dynamic_max_bank_deg": float(ai.get("dynamic_max_bank_deg", 0.0)),
            "dynamic_max_pitch_deg": float(ai.get("dynamic_max_pitch_deg", 0.0)),
            "target_pitch_deg": float(ai.get("target_pitch_deg", 0.0)),
            "final_aileron_cmd": float(ai.get("aileron_cmd", 0.0)),
            "final_elevator_cmd": float(ai.get("elevator_cmd", 0.0)),
            "final_throttle_cmd": float(ai.get("throttle_cmd", 0.0)),
            "speed_kts": float(state["speed_kts"]),
            "pitch_deg": float(state["pitch_deg"]),
            "roll_deg": float(state["roll_deg"]),
            "altitude_ft": float(state["altitude_ft"]),
        }

    def apply_learnability_config(
        self,
        curriculum_params: CurriculumParams,
        learnability_params: LearnabilityParams,
        learnability_mode: LearnabilityMode = "teacher",
    ) -> None:
        self.params = curriculum_params
        self.curriculum_mode = curriculum_params.mode  # type: ignore[assignment]
        self.learnability_params = learnability_params
        self.learnability_mode = learnability_mode
        self.reward_mode = "campaign"
        self.observation_mode = "campaign"
        self._configure_from_params_or_legacy(None, None, None, None, None)
        if learnability_mode == "residual":
            self._action_ranges = {
                "heading_deg": learnability_params.residual_heading_deg,
                "altitude_ft": learnability_params.residual_altitude_ft,
                "speed_kts": learnability_params.residual_speed_kts,
            }
        self.adapter = self._make_adapter()

    def update_curriculum_params(self, params: CurriculumParams) -> None:
        self.params = params
        self.curriculum_mode = params.mode  # type: ignore[assignment]
        self._configure_from_params_or_legacy(None, None, None, None, None)

    def _set_property_safe(self, property_name: str, value: float) -> bool:
        assert self.fdm is not None
        try:
            self.fdm.set_property_value(property_name, float(value))
            return True
        except Exception as exc:
            warnings.warn(f"Failed to set {property_name}={value}: {exc}")
            return False

    def _read_property_first(self, candidates: tuple[str, ...], default: float = 0.0) -> float:
        assert self.fdm is not None
        for property_name in candidates:
            try:
                return float(self.fdm.get_property_value(property_name))
            except Exception:
                continue
        return default

    def _resolve_surface_properties(self) -> None:
        assert self.fdm is not None
        self._surface_properties: dict[str, str | None] = {}
        for control_name, candidates in SURFACE_PROPERTY_CANDIDATES.items():
            for property_name in candidates:
                try:
                    self.fdm.get_property_value(property_name)
                    self._surface_properties[control_name] = property_name
                    break
                except Exception:
                    continue

    def _apply_initial_conditions(self, init_heading_deg: float = 0.0) -> None:
        assert self.fdm is not None
        values = {
            "init_altitude_ft": self.cruise_altitude_ft,
            "init_speed_kts": self.cruise_speed_kts,
            "init_heading_deg": init_heading_deg,
            "init_pitch_deg": 0.0,
            "init_roll_deg": 0.0,
            "init_gamma_deg": 0.0,
        }
        for property_name, value_key in INITIAL_CONDITION_PROPERTIES:
            self._set_property_safe(property_name, values[value_key])

    def _initial_heading_deg(self) -> float:
        if not self.waypoints:
            return 0.0
        wp = self.waypoints[0]
        bearing = (math.degrees(math.atan2(wp.x_m, wp.y_m)) + 360.0) % 360.0
        offset = self._init_heading_offset_deg
        if self.params is not None:
            offset += self.params.initial_heading_offset_deg
        elif self.curriculum_mode == "single_easy" and self.reward_mode == "demo":
            return bearing
        if self.params is not None and self.params.align_heading_to_waypoint:
            return (bearing + offset) % 360.0
        return offset % 360.0

    def _rate_limit_heading(self, current_deg: float, target_deg: float, max_delta: float) -> float:
        error = shortest_heading_error_deg(target_deg, current_deg)
        limited = float(np.clip(error, -max_delta, max_delta))
        return (current_deg + limited) % 360.0

    def _capture_stability_ok(self, state: dict[str, float]) -> bool:
        lp = self.learnability_params
        if not lp.capture_requires_stability:
            return True
        return (
            state["speed_kts"] >= lp.capture_min_speed_kts
            and state["altitude_ft"] >= lp.capture_min_altitude_ft
            and abs(state["roll_deg"]) <= lp.capture_max_roll_deg
            and abs(state["pitch_deg"]) <= lp.capture_max_pitch_deg
        )

    def _segment_start_xy(self) -> tuple[float, float]:
        idx = self.active_waypoint_index
        if idx <= 0:
            return (self._start_local_x_m, self._start_local_y_m)
        prev = self.waypoints[idx - 1]
        return (prev.x_m, prev.y_m)

    def _bearing_point_to(self, x_m: float, y_m: float, tx: float, ty: float) -> float:
        return (math.degrees(math.atan2(tx - x_m, ty - y_m)) + 360.0) % 360.0

    def _bearing_with_lookahead(self, x_m: float, y_m: float) -> float:
        lp = self.learnability_params
        wp = self._active_waypoint()
        if lp.lookahead_distance_m <= 0.0:
            return self._bearing_point_to(x_m, y_m, wp.x_m, wp.y_m)
        sx, sy = self._segment_start_xy()
        wx, wy = wp.x_m, wp.y_m
        seg_dx, seg_dy = wx - sx, wy - sy
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len < 1.0:
            return self._bearing_point_to(x_m, y_m, wx, wy)
        rel_x, rel_y = x_m - sx, y_m - sy
        t = max(0.0, min(1.0, (rel_x * seg_dx + rel_y * seg_dy) / (seg_len * seg_len)))
        proj_x = sx + t * seg_dx
        proj_y = sy + t * seg_dy
        remain = seg_len * (1.0 - t)
        la = min(lp.lookahead_distance_m, max(remain, 0.0))
        if la > 0.0:
            la_x = proj_x + (seg_dx / seg_len) * la
            la_y = proj_y + (seg_dy / seg_len) * la
        else:
            la_x, la_y = wx, wy
        return self._bearing_point_to(x_m, y_m, la_x, la_y)

    def _bearing_for_guidance(self, x_m: float, y_m: float) -> float:
        if self._defer_termination_remaining > 0 and self._continuation_target_xy is not None:
            tx, ty = self._continuation_target_xy
            return self._bearing_point_to(x_m, y_m, tx, ty)
        return self._bearing_with_lookahead(x_m, y_m)

    def _compute_guidance_targets(
        self,
        action: np.ndarray,
        bearing_deg: float,
        state: dict[str, float],
        distance_m: float | None = None,
    ) -> tuple[float, float, float]:
        if self._guidance_hold is not None:
            gh = self._guidance_hold
            return (
                float(gh.get("heading_deg", state["heading_deg"])),
                float(gh.get("altitude_ft", self.cruise_altitude_ft)),
                float(gh.get("speed_kts", self.cruise_speed_kts)),
            )
        bearing_error = shortest_heading_error_deg(bearing_deg, state["heading_deg"])
        lp = self.learnability_params

        if self.learnability_mode in ("teacher", "residual"):
            if self._post_capture_hold_steps > 0:
                base_heading = self._commanded_heading_deg
                self._post_capture_hold_steps -= 1
            elif lp.use_pure_pursuit:
                if distance_m is not None and distance_m > self.capture_radius_m * 1.5:
                    base_heading = bearing_deg
                else:
                    clipped = float(
                        np.clip(
                            bearing_error,
                            -lp.pure_pursuit_max_bearing_error_deg,
                            lp.pure_pursuit_max_bearing_error_deg,
                        )
                    )
                    base_heading = (state["heading_deg"] + clipped) % 360.0
            else:
                base_heading = bearing_deg

            h_delta = a_delta = s_delta = 0.0
            if self.learnability_mode == "residual":
                h_delta = float(action[0] * lp.residual_heading_deg)
                a_delta = float(action[1] * lp.residual_altitude_ft)
                s_delta = float(action[2] * lp.residual_speed_kts)

            desired_heading = (base_heading + h_delta) % 360.0
            if lp.max_target_heading_change_deg_per_step > 0:
                desired_heading = self._rate_limit_heading(
                    self._commanded_heading_deg,
                    desired_heading,
                    lp.max_target_heading_change_deg_per_step,
                )
            self._commanded_heading_deg = desired_heading
            alt = lp.teacher_cruise_altitude_ft + a_delta
            if lp.airspeed_first_guidance:
                cruise_spd = lp.af_target_speed_kts
            elif lp.energy_aware_guidance:
                cruise_spd = lp.target_cruise_speed_kts
            else:
                cruise_spd = lp.teacher_cruise_speed_kts
            spd = max(50.0, cruise_spd + s_delta)
            if self._post_capture_recovery_remaining > 0:
                alt = lp.post_capture_recovery_altitude_ft + a_delta
                spd = max(50.0, lp.post_capture_recovery_speed_kts + s_delta)
                self._post_capture_recovery_remaining -= 1
            return desired_heading, alt, spd

        heading_delta = float(action[0] * self._action_ranges["heading_deg"])
        if self.curriculum_mode == "single_easy" and self.reward_mode == "demo":
            heading_delta = float(np.clip(heading_delta, -15.0, 15.0))
        elif self.reward_mode == "campaign" and len(self.waypoints) > 1:
            heading_delta = float(np.clip(heading_delta, -20.0, 20.0))
        altitude_delta = float(action[1] * self._action_ranges["altitude_ft"])
        speed_delta = float(action[2] * self._action_ranges["speed_kts"])
        heading = (bearing_deg + heading_delta) % 360.0
        alt = self.cruise_altitude_ft + altitude_delta
        spd = max(55.0, self.cruise_speed_kts + speed_delta)
        return heading, alt, spd

    def _check_unsafe_termination(self, state: dict[str, float]) -> bool:
        unsafe_now = self._unsafe(state)
        if not unsafe_now:
            self._recovery_grace_remaining = 0
            return False
        if (
            self.learnability_mode != "off"
            and self.learnability_params.recovery_grace_steps > 0
        ):
            if self._recovery_grace_remaining <= 0:
                self._recovery_grace_remaining = self.learnability_params.recovery_grace_steps
            self._recovery_grace_remaining -= 1
            return self._recovery_grace_remaining <= 0
        return True

    def _establish_position_origin(self) -> None:
        assert self.fdm is not None
        lat = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lat_deg"])
        lon = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lon_deg"])
        local_y = self._read_property_first(
            POSITION_PROPERTY_CANDIDATES["local_y_m"], float("nan")
        )
        local_x = self._read_property_first(
            POSITION_PROPERTY_CANDIDATES["local_x_m"], float("nan")
        )
        self._origin_lat_deg = lat
        self._origin_lon_deg = lon
        self._origin_local_x_m = 0.0 if np.isnan(local_x) else float(local_x)
        self._origin_local_y_m = 0.0 if np.isnan(local_y) else float(local_y)

    def _init_fdm(self) -> dict[str, Any]:
        fdm = jsbsim.FGFDMExec(str(self.package_root))
        fdm.set_debug_level(0)
        if not fdm.load_model("c172p"):
            raise RuntimeError("Failed to load c172p")
        self.fdm = fdm
        self._apply_initial_conditions(init_heading_deg=self._initial_heading_deg())
        if not fdm.run_ic():
            raise RuntimeError("run_ic failed")
        self._resolve_surface_properties()
        self.adapter.reset(fdm)
        engine_start = auto_start_engine(
            fdm, cruise_throttle=0.72, starter_steps=250, stabilize_steps=30
        )
        return {
            "engine_start_success": engine_start.success,
            "engine_rpm_max": engine_start.rpm_max,
            "engine_thrust_max": engine_start.thrust_max,
        }

    def _get_position(self) -> tuple[float, float]:
        assert self.fdm is not None
        lat = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lat_deg"])
        lon = self._read_property_first(POSITION_PROPERTY_CANDIDATES["lon_deg"])
        local_y = self._read_property_first(POSITION_PROPERTY_CANDIDATES["local_y_m"], float("nan"))
        local_x = self._read_property_first(POSITION_PROPERTY_CANDIDATES["local_x_m"], float("nan"))
        if not np.isnan(local_x) and not np.isnan(local_y):
            return (
                float(local_x) - self._origin_local_x_m,
                float(local_y) - self._origin_local_y_m,
            )
        if self._origin_lat_deg is None:
            self._origin_lat_deg = lat
            self._origin_lon_deg = lon
        lat_scale = 111_320.0
        lon_scale = 111_320.0 * np.cos(np.deg2rad(self._origin_lat_deg or 0.0))
        local_y = (lat - (self._origin_lat_deg or 0.0)) * lat_scale
        local_x = (lon - (self._origin_lon_deg or 0.0)) * lon_scale
        return float(local_x), float(local_y)

    def _get_flight_state(self) -> dict[str, float]:
        assert self.fdm is not None
        roll_rad = float(self.fdm.get_property_value("attitude/phi-rad"))
        pitch_rad = float(self.fdm.get_property_value("attitude/theta-rad"))
        return {
            "altitude_ft": float(self.fdm.get_property_value("position/h-sl-ft")),
            "speed_kts": float(self.fdm.get_property_value("velocities/vc-kts")),
            "roll_deg": float(np.rad2deg(roll_rad)),
            "pitch_deg": float(np.rad2deg(pitch_rad)),
            "heading_deg": float(
                np.rad2deg(self.fdm.get_property_value("attitude/psi-rad")) % 360.0
            ),
        }

    def _read_extended_telemetry(self) -> dict[str, float]:
        assert self.fdm is not None
        telemetry = {
            "propeller_rpm": float(read_rpm(self.fdm)),
            "thrust_lbs": float(read_thrust(self.fdm)),
            "vertical_speed_fps": self._read_property_first(("velocities/h-dot-fps", "velocities/v-down-fps"), float("nan")),
            "alpha_deg": self._read_property_first(("aero/alpha-deg",), float("nan")),
            "mixture_cmd": self._read_property_first(("fcs/mixture-cmd-norm", "fcs/mixture-pos-norm"), float("nan")),
        }
        return telemetry

    def _bearing_audit(
        self,
        x_m: float,
        y_m: float,
        bearing_deg: float,
        heading_deg: float,
        distance_m: float,
    ) -> dict[str, float]:
        wp = self._active_waypoint()
        dx_m = float(wp.x_m - x_m)
        dy_m = float(wp.y_m - y_m)
        alt_math_bearing = (math.degrees(math.atan2(dy_m, dx_m)) + 360.0) % 360.0
        heading_error = shortest_heading_error_deg(bearing_deg, heading_deg)
        audit = {
            "dx_m": dx_m,
            "dy_m": dy_m,
            "bearing_nav_formula_deg": bearing_deg,
            "bearing_math_atan2_dy_dx_deg": alt_math_bearing,
            "heading_error_deg": heading_error,
        }
        if self.diagnostic_heading_audit:
            if (
                distance_m < self.capture_radius_m * 2.0
                and abs(heading_error) > 90.0
            ):
                warnings.warn(
                    f"Large heading error ({heading_error:.1f}°) within "
                    f"{distance_m:.0f} m of WP — check bearing convention",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return audit

    def _is_demo_mode(self) -> bool:
        return self.curriculum_mode.startswith("demo_3wp")

    def _sample_waypoints(self) -> list[Waypoint]:
        rng = self.np_random
        if self.params is not None and self.reward_mode == "campaign":
            y_ranges = getattr(self.params, "y_ranges_m", None)
            waypoints = []
            for idx, (x_lo, x_hi) in enumerate(self.params.x_ranges_m):
                if y_ranges is not None and idx < len(y_ranges):
                    y_lo, y_hi = y_ranges[idx]
                else:
                    y_lo, y_hi = self.params.y_range_m
                waypoints.append(
                    Waypoint(
                        x_m=float(rng.uniform(x_lo, x_hi)),
                        y_m=float(rng.uniform(y_lo, y_hi)),
                    )
                )
            return waypoints

        if self.curriculum_mode == "single_easy":
            y_min, y_max = self.single_easy_waypoint_y_range_m
            return [
                Waypoint(
                    x_m=self.single_easy_waypoint_x_m,
                    y_m=float(rng.uniform(y_min, y_max)),
                )
            ]
        specs = (
            (600.0, -200.0, 200.0),
            (1200.0, -300.0, 300.0),
            (1800.0, -400.0, 400.0),
        )
        return [
            Waypoint(x_m=x, y_m=float(rng.uniform(y_min, y_max)))
            for x, y_min, y_max in specs
        ]

    def _compute_reward(
        self,
        distance_progress_m: float,
        bearing_error_deg: float,
        altitude_error_ft: float,
        speed_error_kts: float,
        speed_kts: float | None = None,
    ) -> float:
        if self.reward_mode == "campaign":
            rs = self.reward_strategy
            reward = (
                rs.distance_progress_coef * distance_progress_m
                - rs.bearing_penalty_coef * abs(bearing_error_deg)
                - rs.altitude_penalty_coef * abs(altitude_error_ft)
                - rs.speed_penalty_coef * abs(speed_error_kts)
                - rs.step_penalty
            )
            if rs.speed_safety_enabled and speed_kts is not None:
                if speed_kts < rs.speed_critical_kts:
                    reward -= rs.speed_critical_penalty
                elif rs.speed_safe_low_kts <= speed_kts <= rs.speed_safe_high_kts:
                    reward += rs.speed_safe_bonus
            return reward
        if self.curriculum_mode == "single_easy":
            return (
                5.0 * distance_progress_m / 100.0
                - 0.02 * abs(bearing_error_deg)
                - 0.001 * abs(altitude_error_ft)
                - 0.005 * abs(speed_error_kts)
                - 0.001
            )
        return (
            distance_progress_m * 0.05
            - 0.01 * abs(bearing_error_deg)
            - 0.001 * abs(altitude_error_ft)
            - 0.01 * abs(speed_error_kts)
            - 0.001
        )

    def _active_waypoint(self) -> Waypoint:
        idx = min(self.active_waypoint_index, len(self.waypoints) - 1)
        return self.waypoints[idx]

    def _distance_to_active(self, x_m: float, y_m: float) -> float:
        wp = self._active_waypoint()
        return float(math.hypot(wp.x_m - x_m, wp.y_m - y_m))

    def _get_sim_time_sec(self) -> float:
        assert self.fdm is not None
        return float(self.fdm.get_property_value("simulation/sim-time-sec"))

    def _build_capture_event_details(
        self,
        *,
        x_m: float,
        y_m: float,
        distance_m: float,
    ) -> dict[str, float | int | bool]:
        wp = self._active_waypoint()
        radius = float(self.capture_radius_m)
        return {
            "waypoint_index": int(self.active_waypoint_index),
            "step": int(self.step_count),
            "sim_time_sec": self._get_sim_time_sec(),
            "aircraft_local_x_m": float(x_m),
            "aircraft_local_y_m": float(y_m),
            "waypoint_x_m": float(wp.x_m),
            "waypoint_y_m": float(wp.y_m),
            "distance_to_waypoint_m": float(distance_m),
            "capture_radius_m": radius,
            "captured_bool": True,
            "distance_ratio": float(distance_m / radius) if radius > 0.0 else 0.0,
            "strict_valid": bool(distance_m <= radius),
        }

    def _bearing_to_active(self, x_m: float, y_m: float) -> float:
        return self._bearing_for_guidance(x_m, y_m)

    def _build_observation(
        self,
        distance_m: float,
        bearing_deg: float,
        state: dict[str, float],
    ) -> np.ndarray:
        bearing_error = shortest_heading_error_deg(bearing_deg, state["heading_deg"])
        altitude_error = self.target_altitude_ft - state["altitude_ft"]
        speed_error = self.target_speed_kts - state["speed_kts"]
        if self.observation_mode == "campaign":
            remaining = len(self.waypoints) - self.captured_count
            progress = 1.0 - np.clip(distance_m / max(self.initial_distance_m, 1.0), 0.0, 1.0)
            obs = np.array(
                [
                    np.clip(distance_m / self._distance_scale, 0.0, 1.0),
                    np.clip(bearing_error / DEMO_OBS_SCALES["bearing_deg"], -1.0, 1.0),
                    state["heading_deg"] / DEMO_OBS_SCALES["heading_deg"],
                    state["speed_kts"] / DEMO_OBS_SCALES["speed_kts_state"],
                    state["altitude_ft"] / DEMO_OBS_SCALES["altitude_ft_state"],
                    np.clip(altitude_error / DEMO_OBS_SCALES["altitude_ft"], -1.0, 1.0),
                    np.clip(speed_error / DEMO_OBS_SCALES["speed_kts"], -1.0, 1.0),
                    self.active_waypoint_index / self._wp_index_scale,
                    remaining / max(len(self.waypoints), 1),
                    progress,
                    np.clip(state["roll_deg"] / DEMO_OBS_SCALES["roll_deg"], -1.0, 1.0),
                ],
                dtype=np.float32,
            )
            return obs

        obs = np.array(
            [
                np.clip(distance_m / self._distance_scale, 0.0, 1.0),
                np.clip(bearing_error / DEMO_OBS_SCALES["bearing_deg"], -1.0, 1.0),
                np.clip(altitude_error / DEMO_OBS_SCALES["altitude_ft"], -1.0, 1.0),
                np.clip(speed_error / DEMO_OBS_SCALES["speed_kts"], -1.0, 1.0),
                state["heading_deg"] / DEMO_OBS_SCALES["heading_deg"],
                state["speed_kts"] / DEMO_OBS_SCALES["speed_kts_state"],
                state["altitude_ft"] / DEMO_OBS_SCALES["altitude_ft_state"],
                self.active_waypoint_index / self._wp_index_scale,
            ],
            dtype=np.float32,
        )
        return obs

    def _unsafe(self, state: dict[str, float]) -> bool:
        roll_violation = abs(state["roll_deg"]) > self.max_abs_roll_deg
        if self.learnability_mode == "teacher" or (
            self._is_demo_mode() and self.learnability_mode == "residual"
        ):
            return (
                state["altitude_ft"] < self.min_safe_altitude_ft
                or state["speed_kts"] < self.min_safe_speed_kts
            )
        return (
            state["altitude_ft"] < self.min_safe_altitude_ft
            or state["speed_kts"] < self.min_safe_speed_kts
            or roll_violation
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.step_count = 0
        self.active_waypoint_index = 0
        self.captured_count = 0
        self.episode_reward = 0.0
        self._origin_lat_deg = None
        self._origin_lon_deg = None
        self._origin_local_x_m = 0.0
        self._origin_local_y_m = 0.0
        if options and "fixed_waypoints" in options:
            self.waypoints = [
                Waypoint(x_m=float(x), y_m=float(y))
                for x, y in options["fixed_waypoints"]
            ]
        else:
            self.waypoints = self._sample_waypoints()
        for wp in self.waypoints:
            wp.captured = False

        lo, hi = self.learnability_params.initial_heading_offset_range_deg
        if options and "heading_offset_deg" in options:
            self._init_heading_offset_deg = float(options["heading_offset_deg"])
        elif hi > lo and self.learnability_mode != "off":
            self._init_heading_offset_deg = float(self.np_random.uniform(lo, hi))
        else:
            self._init_heading_offset_deg = 0.0
        self._recovery_grace_remaining = 0
        self._post_capture_hold_steps = 0
        self._post_capture_recovery_remaining = 0
        self._defer_mission_termination_steps = 0
        self._defer_termination_remaining = 0
        self._continuation_target_xy = None
        self._mission_deferred = False
        self._guidance_hold = None
        if options:
            if "defer_mission_termination_steps" in options:
                self._defer_mission_termination_steps = int(options["defer_mission_termination_steps"])
            if "continuation_target_xy" in options:
                ct = options["continuation_target_xy"]
                self._continuation_target_xy = (float(ct[0]), float(ct[1]))
            if "guidance_hold" in options:
                gh = options["guidance_hold"]
                self._guidance_hold = {
                    "heading_deg": float(gh.get("heading_deg", 90.0)),
                    "altitude_ft": float(gh.get("altitude_ft", self.cruise_altitude_ft)),
                    "speed_kts": float(gh.get("speed_kts", self.cruise_speed_kts)),
                }

        init_info = self._init_fdm()
        self._establish_position_origin()
        self.target_altitude_ft = self.cruise_altitude_ft
        self.target_speed_kts = self.cruise_speed_kts

        x_m, y_m = self._get_position()
        self._start_local_x_m = x_m
        self._start_local_y_m = y_m
        state = self._get_flight_state()
        bearing = self._bearing_to_active(x_m, y_m)
        self.target_heading_deg = bearing
        self._commanded_heading_deg = bearing
        self.prev_distance_m = self._distance_to_active(x_m, y_m)
        self.initial_distance_m = max(self.prev_distance_m, 1.0)
        obs = self._build_observation(self.prev_distance_m, bearing, state)

        info = {
            "demo_mode": "jsbsim_backed_assisted_guidance",
            "curriculum_mode": self.curriculum_mode,
            "reward_mode": self.reward_mode,
            "waypoints": [(wp.x_m, wp.y_m) for wp in self.waypoints],
            "total_waypoints": len(self.waypoints),
            "local_x_m": x_m,
            "local_y_m": y_m,
            "adapter_class": type(self.adapter).__name__,
            "energy_aware_enabled": bool(self.learnability_params.energy_aware_guidance),
            "airspeed_first_enabled": bool(self.learnability_params.airspeed_first_guidance),
            "energy_params_snapshot": self._energy_params_snapshot(),
            **init_info,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.fdm is not None
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        if self._is_demo_mode() and self.learnability_mode == "residual":
            clip = self.action_strategy.residual_action_clip
            deadband = self.action_strategy.residual_action_deadband
            action = np.clip(action, -clip, clip)
            if float(np.max(np.abs(action))) < deadband:
                action = np.zeros_like(action)

        x_m, y_m = self._get_position()
        bearing = self._bearing_to_active(x_m, y_m)
        distance_pre = self._distance_to_active(x_m, y_m)
        state_pre = self._get_flight_state()
        self.target_heading_deg, self.target_altitude_ft, self.target_speed_kts = (
            self._compute_guidance_targets(action, bearing, state_pre, distance_pre)
        )

        command = GuidanceCommand(
            target_altitude_ft=self.target_altitude_ft,
            target_speed_kts=self.target_speed_kts,
            target_heading_deg=self.target_heading_deg,
        )
        adapter_info = self.adapter.apply_command(self.fdm, command)
        for _ in range(self.sim_steps_per_env_step):
            self.fdm.run()

        self.step_count += 1
        state = self._get_flight_state()
        x_m, y_m = self._get_position()
        distance_m = self._distance_to_active(x_m, y_m)
        bearing = self._bearing_to_active(x_m, y_m)
        bearing_error = shortest_heading_error_deg(bearing, state["heading_deg"])
        bearing_audit = self._bearing_audit(x_m, y_m, bearing, state["heading_deg"], distance_m)
        altitude_error = self.target_altitude_ft - state["altitude_ft"]
        speed_error = self.target_speed_kts - state["speed_kts"]

        distance_progress = self.prev_distance_m - distance_m
        reward = self._compute_reward(
            distance_progress, bearing_error, altitude_error, speed_error, speed_kts=state["speed_kts"]
        )
        terminated = False
        terminate_unsafe = self._check_unsafe_termination(state)
        unsafe = self._unsafe(state)
        capture_event = False
        capture_event_details: dict[str, float | int | bool] | None = None
        mission_complete = False
        rs = self.reward_strategy
        capture_bonus = rs.capture_bonus if self.reward_mode == "campaign" else 50.0
        mission_bonus = rs.mission_bonus if self.reward_mode == "campaign" else 100.0
        unsafe_penalty = rs.unsafe_penalty if self.reward_mode == "campaign" else 100.0

        if distance_m < self.capture_radius_m and not self._active_waypoint().captured:
            if self._capture_stability_ok(state):
                capture_event_details = self._build_capture_event_details(
                    x_m=x_m, y_m=y_m, distance_m=distance_m
                )
                self._active_waypoint().captured = True
                self.captured_count += 1
                capture_event = True
                reward += capture_bonus
                if self.learnability_mode != "off":
                    lp = self.learnability_params
                    if lp.post_capture_recovery_steps > 0:
                        self._post_capture_recovery_remaining = lp.post_capture_recovery_steps
                if self.captured_count >= len(self.waypoints):
                    reward += mission_bonus
                    mission_complete = True
                    if self._defer_mission_termination_steps > 0:
                        self._defer_termination_remaining = self._defer_mission_termination_steps
                        self._mission_deferred = True
                        if self.learnability_mode != "off":
                            self._commanded_heading_deg = state["heading_deg"]
                            self._post_capture_hold_steps = self.learnability_params.post_capture_hold_steps
                    else:
                        terminated = True
                elif self.active_waypoint_index < len(self.waypoints) - 1:
                    self.active_waypoint_index += 1
                    self.prev_distance_m = self._distance_to_active(x_m, y_m)
                    self.initial_distance_m = max(self.prev_distance_m, 1.0)
                    if self.learnability_mode != "off":
                        self._commanded_heading_deg = state["heading_deg"]
                        self._post_capture_hold_steps = self.learnability_params.post_capture_hold_steps

        if self._defer_termination_remaining > 0 and not terminate_unsafe:
            self._defer_termination_remaining -= 1
            if self._defer_termination_remaining <= 0:
                terminated = True
                mission_complete = True

        if terminate_unsafe:
            reward -= unsafe_penalty
            terminated = True

        truncated = self.step_count >= self.max_steps
        if not capture_event:
            self.prev_distance_m = distance_m
        self.episode_reward += reward
        obs = self._build_observation(distance_m, bearing, state)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
            terminated = True
            info_nan_abort = True
        else:
            info_nan_abort = False
        if not np.isfinite(reward):
            reward = 0.0
            terminated = True
            info_nan_abort = True

        info = {
            "local_x_m": x_m,
            "local_y_m": y_m,
            "distance_to_waypoint_m": distance_m,
            "bearing_error_deg": bearing_error,
            "captured_count": self.captured_count,
            "active_waypoint_index": self.active_waypoint_index,
            "capture_event": capture_event,
            "capture_event_details": capture_event_details,
            "capture_radius_m": float(self.capture_radius_m),
            "sim_time_sec": self._get_sim_time_sec(),
            "mission_complete": mission_complete,
            "unsafe_termination": terminate_unsafe,
            "unsafe_state": unsafe,
            "recovery_grace_remaining": self._recovery_grace_remaining,
            "timeout_termination": truncated and not terminated,
            "adapter_info": adapter_info,
            "episode_reward": self.episode_reward,
            "nan_abort": info_nan_abort,
            "mission_deferred": self._mission_deferred,
            "defer_steps_remaining": max(0, self._defer_termination_remaining),
            **self._build_adapter_step_info(state, adapter_info),
        }
        if self.diagnostic_mode:
            wp = self._active_waypoint()
            info.update(
                {
                    "target_bearing_deg": bearing,
                    "target_heading_deg": self.target_heading_deg,
                    "commanded_heading_deg": self._commanded_heading_deg,
                    "current_heading_deg": state["heading_deg"],
                    "wp_x_m": float(wp.x_m),
                    "wp_y_m": float(wp.y_m),
                    "dx_m": bearing_audit["dx_m"],
                    "dy_m": bearing_audit["dy_m"],
                    "bearing_math_atan2_dy_dx_deg": bearing_audit["bearing_math_atan2_dy_dx_deg"],
                    **self._read_extended_telemetry(),
                    "rudder_cmd": float((adapter_info or {}).get("rudder_cmd", 0.0)),
                    "energy_priority_active": bool((adapter_info or {}).get("energy_priority_active", False)),
                    "airspeed_first_mode": (adapter_info or {}).get("airspeed_first_mode", "none"),
                    "heading_gain_effective": float((adapter_info or {}).get("heading_gain_effective", 0.0)),
                    "altitude_gain_effective": float((adapter_info or {}).get("altitude_gain_effective", 0.0)),
                }
            )
            if terminated and mission_complete:
                info["terminated_reason"] = "capture_complete"
            elif terminated and terminate_unsafe:
                info["terminated_reason"] = "unsafe"
            elif info_nan_abort:
                info["terminated_reason"] = "nan_abort"
            elif truncated:
                info["terminated_reason"] = "timeout"
            else:
                info["terminated_reason"] = "none"
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        self.fdm = None
