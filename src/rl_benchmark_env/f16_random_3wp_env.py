"""F-16 random nonlinear 3-waypoint navigation RL environment."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from f16_nav_rl_config import (  # noqa: E402
    config_to_f16_aircraft_config,
    get_action_limits,
    get_initial_condition,
    get_mission_params,
    get_reward_params,
    get_safety_params,
    load_f16_nav_rl_config,
)
from f16_random_3wp_generator import generate_random_3wp_mission  # noqa: E402
from f16_teacher_core import apply_f16_controls_from_targets, compute_f16_teacher_targets  # noqa: E402
from f16_utils import (  # noqa: E402
    F16IC,
    bearing_deg,
    is_unsafe,
    latlon_to_local_m,
    read_telemetry_row,
    setup_f16_airborne,
    shortest_heading_error_deg,
)

OBS_SCALES = {
    "altitude_ft": 15000.0,
    "speed_kts": 350.0,
    "roll_deg": 75.0,
    "pitch_deg": 35.0,
    "distance_m": 15000.0,
    "wp_index": 3.0,
    "captured": 3.0,
    "target_bank_deg": 55.0,
    "target_pitch_deg": 10.0,
    "target_speed_kts": 350.0,
    "path_distance_m": 40000.0,
}


class F16Random3WPEnv(gym.Env):
    """JSBSim F-16 env with random nonlinear 3-waypoint missions."""

    metadata = {"render_modes": []}
    observation_shape = (16,)

    def __init__(
        self,
        config_path: Path | str | None = None,
        config_dict: dict[str, Any] | None = None,
        curriculum: str | None = None,
        fixed_mission_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg_dict = config_dict if config_dict is not None else load_f16_nav_rl_config(config_path)
        self.aircraft_cfg = config_to_f16_aircraft_config(self.cfg_dict)
        self.ic_cfg = get_initial_condition(self.cfg_dict)
        self.mission_cfg = get_mission_params(self.cfg_dict)
        self.reward_params = get_reward_params(self.cfg_dict)
        self.safety_params = get_safety_params(self.cfg_dict)
        self.action_limits = get_action_limits(self.cfg_dict)
        self.curriculum = curriculum or str(self.mission_cfg.get("curriculum", "easy"))
        self.fixed_mission_seed = fixed_mission_seed
        self.capture_radius_m = float(
            self.mission_cfg.get("capture_radius_m", self.aircraft_cfg.capture_radius_m)
        )

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(16,), dtype=np.float32)

        self.fdm = None
        self.lat0 = 0.0
        self.lon0 = 0.0
        self.waypoints: list[tuple[float, float]] = []
        self.mission: dict[str, Any] = {}
        self.active_wp = 0
        self.captured_count = 0
        self.step_count = 0
        self.prev_dist = float("inf")
        self.min_dist_per_wp: list[float] = []
        self.trace: list[dict[str, Any]] = []
        self._rng = np.random.default_rng()
        self._mission_counter = 0

    def _remaining_path_distance(self, x_m: float, y_m: float, dist_active: float) -> float:
        total = dist_active
        if self.active_wp < len(self.waypoints):
            wx, wy = self.waypoints[self.active_wp]
            total += math.hypot(wx - x_m, wy - y_m)
        for i in range(self.active_wp + 1, len(self.waypoints)):
            wx0, wy0 = self.waypoints[i - 1]
            wx1, wy1 = self.waypoints[i]
            total += math.hypot(wx1 - wx0, wy1 - wy0)
        return total

    def _active_wp_state(self) -> tuple[float, float, float, float]:
        x_m, y_m = latlon_to_local_m(
            self.fdm.get_property_value("position/lat-gc-deg"),
            self.fdm.get_property_value("position/long-gc-deg"),
            self.lat0,
            self.lon0,
        )
        if self.active_wp < len(self.waypoints):
            wx, wy = self.waypoints[self.active_wp]
            dist = math.hypot(wx - x_m, wy - y_m)
            brg = bearing_deg(wx - x_m, wy - y_m)
        else:
            dist = 0.0
            brg = math.degrees(self.fdm.get_property_value("attitude/psi-rad"))
        return x_m, y_m, dist, brg

    def _build_obs(self, row: dict[str, Any], dist: float, brg: float, ctrl: dict[str, Any]) -> np.ndarray:
        hdg_err = shortest_heading_error_deg(brg, row["heading_deg"])
        obs = np.array([
            row["altitude_ft"] / OBS_SCALES["altitude_ft"],
            row["speed_kts"] / OBS_SCALES["speed_kts"],
            row["roll_deg"] / OBS_SCALES["roll_deg"],
            row["pitch_deg"] / OBS_SCALES["pitch_deg"],
            math.sin(math.radians(row["heading_deg"])),
            math.cos(math.radians(row["heading_deg"])),
            math.sin(math.radians(hdg_err)),
            math.cos(math.radians(hdg_err)),
            dist / OBS_SCALES["distance_m"],
            math.sin(math.radians(brg)),
            math.cos(math.radians(brg)),
            self.active_wp / OBS_SCALES["wp_index"],
            self.captured_count / OBS_SCALES["captured"],
            ctrl.get("target_bank_deg", 0.0) / OBS_SCALES["target_bank_deg"],
            ctrl.get("target_pitch_deg", 0.0) / OBS_SCALES["target_pitch_deg"],
            ctrl.get("target_speed_kts", 0.0) / OBS_SCALES["target_speed_kts"],
        ], dtype=np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _compute_reward(
        self,
        row: dict[str, Any],
        dist: float,
        brg: float,
        unsafe: bool,
        new_captures: int,
        terminated: bool,
        truncated: bool,
    ) -> tuple[float, dict[str, float]]:
        rp = self.reward_params
        progress = self.prev_dist - dist if math.isfinite(self.prev_dist) else 0.0
        hdg_err = abs(shortest_heading_error_deg(brg, row["heading_deg"]))
        terms = {
            "capture": new_captures * float(rp.get("capture_bonus", 150)),
            "progress": progress * float(rp.get("progress_weight", 2.0)),
            "distance_penalty": -dist * float(rp.get("distance_penalty_weight", 0.0015)),
            "heading_error_penalty": -hdg_err * float(rp.get("heading_error_penalty_weight", 0.01)),
            "roll_penalty": -abs(row["roll_deg"]) * float(rp.get("roll_penalty_weight", 0.01)),
            "altitude_penalty": -abs(row["altitude_ft"] - self.aircraft_cfg.target_altitude_ft)
            * float(rp.get("altitude_penalty_weight", 0.02)) / 1000.0,
            "speed_penalty": -abs(row["speed_kts"] - self.aircraft_cfg.target_speed_kts)
            * float(rp.get("speed_penalty_weight", 0.02)),
            "unsafe_penalty": float(rp.get("unsafe_penalty", -500)) if unsafe else 0.0,
        }
        if (terminated or truncated) and self.captured_count < len(self.waypoints):
            terms["final_distance_penalty"] = (
                -dist * float(rp.get("final_distance_penalty_weight", 0.002))
            )
        return float(sum(terms.values())), terms

    def _info_dict(
        self,
        row: dict[str, Any],
        dist: float,
        brg: float,
        ctrl: dict[str, Any],
        reward_terms: dict[str, float],
        unsafe: bool,
        terminated_reason: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = extra or {}
        hdg_err = shortest_heading_error_deg(brg, row["heading_deg"])
        return {
            "mission_seed": self.mission.get("seed"),
            "curriculum": self.mission.get("curriculum"),
            "waypoints": list(self.mission.get("waypoints", [])),
            "segment_bearings_deg": list(self.mission.get("segment_bearings_deg", [])),
            "turn_angles_deg": list(self.mission.get("turn_angles_deg", [])),
            "path_turn_score": self.mission.get("path_turn_score"),
            "active_waypoint_index": self.active_wp,
            "captured_count": self.captured_count,
            "distance_to_active_wp_m": dist,
            "min_distance_to_each_wp_m": list(self.min_dist_per_wp),
            "altitude_ft": row["altitude_ft"],
            "speed_kts": row["speed_kts"],
            "roll_deg": row["roll_deg"],
            "pitch_deg": row["pitch_deg"],
            "heading_deg": row["heading_deg"],
            "heading_error_deg": hdg_err,
            "teacher_target_bank_deg": ctrl.get("target_bank_deg"),
            "applied_target_bank_deg": ctrl.get("applied_target_bank_deg"),
            "reward_terms": reward_terms,
            "unsafe": unsafe,
            "terminated_reason": terminated_reason,
            "residual_bank_deg": extra.get("residual_bank_deg"),
            "residual_pitch_deg": extra.get("residual_pitch_deg"),
            "residual_speed_kts": extra.get("residual_speed_kts"),
            "action_raw": extra.get("action_raw"),
            "capture_radius_m": self.capture_radius_m,
        }

    def set_curriculum(self, curriculum: str) -> None:
        self.curriculum = curriculum

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}

        mission_seed = options.get("mission_seed")
        if mission_seed is None:
            if self.fixed_mission_seed is not None:
                mission_seed = self.fixed_mission_seed
            else:
                mission_seed = int(self._rng.integers(0, 1_000_000))
                self._mission_counter += 1
                mission_seed = int(mission_seed + self._mission_counter * 9973)

        curriculum = str(options.get("curriculum", self.curriculum))
        self.mission = generate_random_3wp_mission(
            seed=int(mission_seed),
            curriculum=curriculum,
            init_altitude_ft=float(self.ic_cfg.get("altitude_ft", 10000)),
            init_speed_kts=float(self.ic_cfg.get("speed_kts", 275)),
        )
        self.waypoints = [(w["x_m"], w["y_m"]) for w in self.mission["waypoints"]]
        self.min_dist_per_wp = [float("inf")] * len(self.waypoints)
        self.active_wp = 0
        self.captured_count = 0
        self.step_count = 0
        self.prev_dist = float("inf")
        self.trace = []

        ic = F16IC(
            altitude_ft=float(self.mission.get("init_altitude_ft", 10000)),
            speed_kts=float(self.mission.get("init_speed_kts", 275)),
            heading_deg=float(self.mission["init_heading_deg"]),
        )
        self.fdm, self.lat0, self.lon0 = setup_f16_airborne(ic, throttle=self.aircraft_cfg.cruise_throttle)

        row = read_telemetry_row(self.fdm, 0, self.lat0, self.lon0)
        _, _, dist, brg = self._active_wp_state()
        targets = compute_f16_teacher_targets(self.aircraft_cfg, brg, row)
        ctrl = {**targets, "applied_target_bank_deg": targets["target_bank_deg"]}
        obs = self._build_obs(row, dist, brg, ctrl)
        info = self._info_dict(row, dist, brg, ctrl, {}, False, "reset")
        return obs, info

    def step(self, action: np.ndarray):
        assert self.fdm is not None
        action = np.asarray(action, dtype=np.float32).reshape(3)
        limits = self.action_limits
        res_bank = float(action[0] * limits["delta_bank_deg"])
        res_pitch = float(action[1] * limits["delta_pitch_deg"])
        res_speed = float(action[2] * limits["delta_speed_kts"])

        self.step_count += 1
        row = read_telemetry_row(self.fdm, self.step_count, self.lat0, self.lon0)
        x_m, y_m, dist, brg = self._active_wp_state()

        for i, (wx, wy) in enumerate(self.waypoints):
            d_wp = math.hypot(wx - x_m, wy - y_m)
            self.min_dist_per_wp[i] = min(self.min_dist_per_wp[i], d_wp)

        targets = compute_f16_teacher_targets(self.aircraft_cfg, brg, row)
        ctrl = apply_f16_controls_from_targets(
            self.fdm,
            self.aircraft_cfg,
            targets,
            brg,
            row,
            residual_bank_deg=res_bank,
            residual_pitch_deg=res_pitch,
            residual_speed_kts=res_speed,
        )
        self.fdm.run()
        row = read_telemetry_row(self.fdm, self.step_count, self.lat0, self.lon0)
        _, _, dist, brg = self._active_wp_state()

        self.trace.append({
            **row,
            "x_m": x_m,
            "y_m": y_m,
            "dist_m": dist,
            "active_waypoint_index": self.active_wp,
            "captured_count": self.captured_count,
            "distance_to_waypoint_m": dist,
            "step": self.step_count,
            "mission_seed": self.mission.get("seed"),
            "path_turn_score": self.mission.get("path_turn_score"),
            "turn_angles_deg": list(self.mission.get("turn_angles_deg", [])),
        })

        sp = self.safety_params
        unsafe = is_unsafe(
            row,
            min_alt_ft=float(sp.get("min_altitude_ft", 3000)),
            min_speed_kts=float(sp.get("min_speed_kts", 180)),
            max_roll_deg=float(sp.get("max_abs_roll_deg", 75)),
        ) or abs(row["pitch_deg"]) > float(sp.get("max_abs_pitch_deg", 35))

        new_captures = 0
        if self.active_wp < len(self.waypoints) and dist <= self.capture_radius_m:
            new_captures = 1
            self.captured_count += 1
            self.active_wp += 1

        terminated = False
        truncated = False
        terminated_reason = "running"
        if unsafe:
            terminated = True
            terminated_reason = "unsafe"
        elif self.captured_count >= len(self.waypoints):
            terminated = True
            terminated_reason = "captured_all"
        elif self.step_count >= self.aircraft_cfg.max_steps:
            truncated = True
            terminated_reason = "horizon"

        reward, reward_terms = self._compute_reward(
            row, dist, brg, unsafe, new_captures, terminated, truncated
        )
        self.prev_dist = dist

        obs = self._build_obs(row, dist, brg, ctrl)
        info = self._info_dict(
            row,
            dist,
            brg,
            ctrl,
            reward_terms,
            unsafe,
            terminated_reason,
            extra={
                "residual_bank_deg": res_bank,
                "residual_pitch_deg": res_pitch,
                "residual_speed_kts": res_speed,
                "action_raw": action.tolist(),
            },
        )
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self.fdm = None
