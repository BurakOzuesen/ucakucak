"""Load F-16 nav RL spike configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from f16_utils import F16AircraftConfig

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "f16_nav_rl_stage_00_env_spike.yaml"
DEFAULT_STAGE01_CONFIG = ROOT / "configs" / "f16_nav_rl_stage_01_short_ppo.yaml"
DEFAULT_STAGE02_CONFIG = ROOT / "configs" / "f16_nav_rl_stage_02_50k_continue.yaml"
DEFAULT_RANDOM_3WP_GATE_CONFIG = ROOT / "configs" / "f16_random_3wp_stage_00_teacher_gate.yaml"
DEFAULT_RANDOM_3WP_STAGE01_CONFIG = ROOT / "configs" / "f16_random_3wp_stage_01_short_ppo.yaml"


def load_f16_nav_rl_config(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_to_f16_aircraft_config(cfg: dict[str, Any]) -> F16AircraftConfig:
    tc = cfg.get("teacher_config", {})
    mission = cfg.get("mission", {})
    return F16AircraftConfig(
        target_speed_kts=float(tc.get("target_speed_kts", 275)),
        target_altitude_ft=float(tc.get("target_altitude_ft", 15000)),
        capture_radius_m=float(mission.get("capture_radius_m", tc.get("capture_radius_m", 2000))),
        max_bank_deg=float(tc.get("max_bank_deg", 55)),
        max_steps=int(tc.get("max_steps", mission.get("max_steps", 6000))),
        cruise_throttle=float(tc.get("cruise_throttle", 0.8)),
        heading_gain=float(tc.get("heading_gain", 2.0)),
        waypoint_scale_m=float(tc["waypoint_scale_m"]) if tc.get("waypoint_scale_m") else None,
        unsafe_max_roll_deg=float(tc.get("unsafe_max_roll_deg", 75)),
    )


def get_initial_condition(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("initial_condition", {}))


def get_mission_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("mission", {}))


def get_reward_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("reward", {}))


def get_safety_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("safety", {}))


def get_action_limits(cfg: dict[str, Any]) -> dict[str, float]:
    limits = cfg.get("rl", {}).get("action_limits", {})
    return {
        "delta_bank_deg": float(limits.get("delta_bank_deg", 10)),
        "delta_pitch_deg": float(limits.get("delta_pitch_deg", 5)),
        "delta_speed_kts": float(limits.get("delta_speed_kts", 25)),
    }


def get_rl_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("rl", {}))


def get_ppo_smoke_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("ppo_smoke", {"total_timesteps": 5000, "eval_episodes": 20}))


def get_training_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("training", {}))


def get_warm_start_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("warm_start", {}))


def get_curriculum_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("curriculum", {}))


def get_scenario_sampling(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("scenario_sampling", {}))


def sample_scenario(cfg: dict[str, Any], rng: np.random.Generator) -> str:
    sampling = get_scenario_sampling(cfg)
    scenarios = list(sampling.get("scenarios") or cfg.get("mission", {}).get("scenarios", []))
    if not scenarios:
        raise ValueError("No scenarios configured")
    weights = sampling.get("weights")
    if weights:
        probs = np.array([float(weights.get(s, 1.0)) for s in scenarios], dtype=float)
        probs = probs / probs.sum()
        return str(rng.choice(scenarios, p=probs))
    return str(rng.choice(scenarios))
