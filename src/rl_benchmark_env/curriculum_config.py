"""Curriculum stage definitions for random waypoint RL training campaign."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass
class CurriculumParams:
    mode: str
    n_waypoints: int = 1
    x_ranges_m: tuple[tuple[float, float], ...] = ((250.0, 350.0),)
    y_range_m: tuple[float, float] = (-50.0, 50.0)
    y_ranges_m: tuple[tuple[float, float], ...] | None = None
    capture_radius_m: float = 250.0
    max_steps: int = 400
    min_safe_altitude_ft: float = 1200.0
    min_safe_speed_kts: float = 45.0
    max_abs_roll_deg: float = 80.0
    initial_heading_offset_deg: float = 0.0
    align_heading_to_waypoint: bool = True
    distance_scale_m: float = 600.0
    heading_action_deg: float = 45.0
    altitude_action_ft: float = 300.0
    speed_action_kts: float = 20.0
    difficulty_multiplier: float = 1.0

    def with_overrides(self, **kwargs: Any) -> CurriculumParams:
        return replace(self, **kwargs)


def _scale_x_ranges(
    ranges: tuple[tuple[float, float], ...], multiplier: float
) -> tuple[tuple[float, float], ...]:
    return tuple((lo * multiplier, hi * multiplier) for lo, hi in ranges)


STAGE_DEFINITIONS: dict[str, CurriculumParams] = {
    "single_easy": CurriculumParams(
        mode="single_easy",
        n_waypoints=1,
        x_ranges_m=((250.0, 350.0),),
        y_range_m=(-50.0, 50.0),
        capture_radius_m=250.0,
        max_steps=400,
        distance_scale_m=600.0,
    ),
    "single_medium": CurriculumParams(
        mode="single_medium",
        n_waypoints=1,
        x_ranges_m=((700.0, 1000.0),),
        y_range_m=(-300.0, 300.0),
        capture_radius_m=150.0,
        max_steps=800,
        distance_scale_m=1200.0,
    ),
    "random_3wp_easy": CurriculumParams(
        mode="random_3wp_easy",
        n_waypoints=3,
        x_ranges_m=((400.0, 600.0), (800.0, 1100.0), (1200.0, 1600.0)),
        y_range_m=(-300.0, 300.0),
        capture_radius_m=220.0,
        max_steps=1800,
        min_safe_speed_kts=42.0,
        max_abs_roll_deg=85.0,
        distance_scale_m=2000.0,
    ),
    "random_3wp_medium": CurriculumParams(
        mode="random_3wp_medium",
        n_waypoints=3,
        x_ranges_m=((700.0, 1000.0), (1400.0, 2000.0), (2200.0, 3000.0)),
        y_range_m=(-500.0, 500.0),
        capture_radius_m=150.0,
        max_steps=2500,
        distance_scale_m=3500.0,
    ),
    "random_5wp_stretch": CurriculumParams(
        mode="random_5wp_stretch",
        n_waypoints=5,
        x_ranges_m=(
            (500.0, 800.0),
            (1000.0, 1500.0),
            (1800.0, 2500.0),
            (2600.0, 3500.0),
            (3800.0, 5000.0),
        ),
        y_range_m=(-600.0, 600.0),
        capture_radius_m=175.0,
        max_steps=4000,
        distance_scale_m=5500.0,
    ),
    "demo_3wp": CurriculumParams(
        mode="demo_3wp",
        n_waypoints=3,
        x_ranges_m=((250.0, 350.0), (550.0, 700.0), (850.0, 1050.0)),
        y_range_m=(-150.0, 150.0),
        capture_radius_m=200.0,
        max_steps=3500,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized_easy": CurriculumParams(
        mode="demo_3wp_randomized_easy",
        n_waypoints=3,
        x_ranges_m=((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
        y_range_m=(-25.0, 25.0),
        y_ranges_m=((-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)),
        capture_radius_m=220.0,
        max_steps=4000,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized_easy_northbound": CurriculumParams(
        mode="demo_3wp_randomized_easy_northbound",
        n_waypoints=3,
        x_ranges_m=((-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)),
        y_range_m=(-25.0, 25.0),
        y_ranges_m=((280.0, 320.0), (580.0, 620.0), (880.0, 920.0)),
        capture_radius_m=220.0,
        max_steps=4000,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized_ultra_easy": CurriculumParams(
        mode="demo_3wp_randomized_ultra_easy",
        n_waypoints=3,
        x_ranges_m=((290.0, 310.0), (590.0, 610.0), (890.0, 910.0)),
        y_range_m=(-10.0, 10.0),
        y_ranges_m=((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
        capture_radius_m=220.0,
        max_steps=4500,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized_medium": CurriculumParams(
        mode="demo_3wp_randomized_medium",
        n_waypoints=3,
        x_ranges_m=((250.0, 380.0), (550.0, 700.0), (850.0, 1050.0)),
        y_range_m=(-100.0, 100.0),
        y_ranges_m=((-60.0, 60.0), (-80.0, 80.0), (-100.0, 100.0)),
        capture_radius_m=220.0,
        max_steps=3500,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized_full": CurriculumParams(
        mode="demo_3wp_randomized_full",
        n_waypoints=3,
        x_ranges_m=((250.0, 380.0), (550.0, 760.0), (850.0, 1150.0)),
        y_range_m=(-180.0, 180.0),
        y_ranges_m=((-80.0, 80.0), (-140.0, 140.0), (-180.0, 180.0)),
        capture_radius_m=220.0,
        max_steps=3500,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
    "demo_3wp_randomized": CurriculumParams(
        mode="demo_3wp_randomized",
        n_waypoints=3,
        x_ranges_m=((250.0, 380.0), (550.0, 760.0), (850.0, 1150.0)),
        y_range_m=(-180.0, 180.0),
        y_ranges_m=((-80.0, 80.0), (-140.0, 140.0), (-180.0, 180.0)),
        capture_radius_m=220.0,
        max_steps=3500,
        min_safe_altitude_ft=800.0,
        min_safe_speed_kts=35.0,
        max_abs_roll_deg=90.0,
        align_heading_to_waypoint=True,
        distance_scale_m=1200.0,
    ),
}

RANDOMIZED_3WP_STAGE_ORDER: tuple[str, ...] = (
    "demo_3wp_randomized_easy",
    "demo_3wp_randomized_easy_northbound",
    "demo_3wp_randomized_medium",
    "demo_3wp_randomized_full",
)

STAGE_ALIAS: dict[str, str] = {
    "easy": "demo_3wp_randomized_easy",
    "easy_northbound": "demo_3wp_randomized_easy_northbound",
    "ultra_easy": "demo_3wp_randomized_ultra_easy",
    "medium": "demo_3wp_randomized_medium",
    "full": "demo_3wp_randomized_full",
    "demo_3wp_randomized": "demo_3wp_randomized_full",
}


def resolve_randomized_stage(stage: str) -> str:
    if stage in STAGE_DEFINITIONS:
        return stage
    if stage in STAGE_ALIAS:
        return STAGE_ALIAS[stage]
    raise ValueError(f"Unknown randomized stage: {stage}")


TEACHER_GATE_CRITERIA: dict[str, dict[str, float]] = {
    "demo_3wp_randomized_easy": {
        "min_mean_captured": 2.5,
        "max_crash_rate": 0.20,
        "require_3of3": 1.0,
    },
    "demo_3wp_randomized_easy_northbound": {
        "min_mean_captured": 2.5,
        "max_crash_rate": 0.20,
        "require_3of3": 1.0,
    },
    "demo_3wp_randomized_ultra_easy": {
        "min_mean_captured": 2.5,
        "max_crash_rate": 0.20,
        "require_3of3": 1.0,
    },
    "demo_3wp_randomized_medium": {
        "min_mean_captured": 2.5,
        "max_crash_rate": 0.20,
        "require_3of3": 1.0,
    },
    "demo_3wp_randomized_full": {
        "min_mean_captured": 2.0,
        "max_crash_rate": 0.30,
        "require_3of3": 1.0,
    },
}

PPO_STAGE_GATE: dict[str, dict[str, float]] = {
    "demo_3wp_randomized_easy": {
        "min_mean_captured": 2.0,
        "max_crash_rate": 0.50,
        "min_replay_3of3": 1.0,
    },
    "demo_3wp_randomized_medium": {
        "min_mean_captured": 2.0,
        "max_crash_rate": 0.50,
        "min_replay_3of3": 1.0,
        "require_ppo_ge_random": 1.0,
    },
}

CAMPAIGN_STAGE_ORDER: tuple[str, ...] = (
    "single_easy",
    "single_medium",
    "random_3wp_easy",
    "random_3wp_medium",
    "random_5wp_stretch",
)


@dataclass
class StageSuccessCriteria:
    min_ppo_success_rate: float | None = None
    min_ppo_mean_captured: float | None = None
    min_ppo_vs_random_captured_delta: float | None = None
    ppo_final_distance_ratio_vs_random: float | None = None
    min_success_rate_all_waypoints: float | None = None
    require_ppo_better_than_random: bool = False


STAGE_SUCCESS: dict[str, StageSuccessCriteria] = {
    "single_easy": StageSuccessCriteria(min_ppo_success_rate=0.90),
    "single_medium": StageSuccessCriteria(
        min_ppo_success_rate=0.60,
        ppo_final_distance_ratio_vs_random=0.80,
    ),
    "random_3wp_easy": StageSuccessCriteria(
        min_ppo_mean_captured=1.5,
        min_ppo_vs_random_captured_delta=0.5,
    ),
    "random_3wp_medium": StageSuccessCriteria(
        min_ppo_mean_captured=2.0,
        min_success_rate_all_waypoints=0.30,
    ),
    "random_5wp_stretch": StageSuccessCriteria(min_ppo_mean_captured=3.0),
}


def get_curriculum_params(mode: str, overrides: dict[str, Any] | None = None) -> CurriculumParams:
    if mode not in STAGE_DEFINITIONS:
        raise ValueError(f"Unknown curriculum mode: {mode}")
    params = STAGE_DEFINITIONS[mode]
    if overrides:
        params = params.with_overrides(**overrides)
    if params.difficulty_multiplier != 1.0:
        params = params.with_overrides(
            x_ranges_m=_scale_x_ranges(params.x_ranges_m, params.difficulty_multiplier),
            capture_radius_m=max(80.0, params.capture_radius_m / params.difficulty_multiplier),
        )
    return params


def increase_difficulty(params: CurriculumParams) -> CurriculumParams:
    return params.with_overrides(
        difficulty_multiplier=params.difficulty_multiplier * 1.15,
        initial_heading_offset_deg=min(45.0, params.initial_heading_offset_deg + 10.0),
        y_range_m=(
            params.y_range_m[0] * 1.2,
            params.y_range_m[1] * 1.2,
        ),
    )


def decrease_difficulty(params: CurriculumParams) -> CurriculumParams:
    return params.with_overrides(
        capture_radius_m=min(400.0, params.capture_radius_m * 1.15),
        max_steps=int(params.max_steps * 1.2),
        initial_heading_offset_deg=max(0.0, params.initial_heading_offset_deg - 5.0),
    )
