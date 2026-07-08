"""Learnability tuning for random 3WP missions (TASK-RL-02)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from .curriculum_config import CurriculumParams, get_curriculum_params


@dataclass
class LearnabilityParams:
    teacher_cruise_altitude_ft: float = 3100.0
    teacher_cruise_speed_kts: float = 105.0
    pure_pursuit_max_bearing_error_deg: float = 45.0
    max_target_heading_change_deg_per_step: float = 3.0
    recovery_grace_steps: int = 100
    post_capture_hold_steps: int = 0
    initial_heading_offset_range_deg: tuple[float, float] = (0.0, 0.0)
    use_pure_pursuit: bool = True
    residual_heading_deg: float = 20.0
    residual_altitude_ft: float = 150.0
    residual_speed_kts: float = 10.0
    capture_requires_stability: bool = False
    capture_min_speed_kts: float = 65.0
    capture_min_altitude_ft: float = 1200.0
    capture_max_roll_deg: float = 45.0
    capture_max_pitch_deg: float = 20.0
    lookahead_distance_m: float = 0.0
    post_capture_recovery_steps: int = 0
    post_capture_recovery_speed_kts: float = 95.0
    post_capture_recovery_altitude_ft: float = 3000.0
    max_bank_deg: float = 0.0
    energy_aware_guidance: bool = False
    target_cruise_speed_kts: float = 100.0
    hard_recovery_speed_kts: float = 65.0
    soft_recovery_speed_kts: float = 80.0
    recovery_exit_speed_kts: float = 90.0
    max_bank_normal_deg: float = 15.0
    max_bank_slow_deg: float = 8.0
    max_bank_recovery_deg: float = 5.0
    max_pitch_normal_deg: float = 8.0
    max_pitch_slow_deg: float = 3.0
    recovery_pitch_deg: float = -2.0
    recovery_throttle: float = 1.0
    cruise_throttle_base: float = 0.85
    speed_throttle_gain: float = 0.025
    normal_min_throttle: float = 0.75
    heading_error_gain_slow_multiplier: float = 0.3
    altitude_error_pitch_gain_slow_multiplier: float = 0.0
    altitude_hold_enabled_below_speed_kts: float = 80.0
    airspeed_first_guidance: bool = False
    af_target_speed_kts: float = 105.0
    af_min_operational_speed_kts: float = 85.0
    af_hard_floor_speed_kts: float = 70.0
    af_absolute_floor_speed_kts: float = 60.0
    af_normal_max_bank_deg: float = 12.0
    af_speed_build_max_bank_deg: float = 8.0
    af_soft_max_bank_deg: float = 5.0
    af_hard_max_bank_deg: float = 2.0
    af_hard_recovery_pitch_deg: float = -5.0
    af_soft_recovery_pitch_deg: float = -3.0
    af_speed_build_pitch_up_limit_deg: float = 2.0
    af_normal_pitch_up_limit_deg: float = 5.0
    af_cruise_throttle_base: float = 0.9
    af_speed_gain: float = 0.02
    af_heading_gain_speed_build: float = 0.5
    af_low_altitude_floor_ft: float = 1000.0

    def with_overrides(self, **kwargs: Any) -> LearnabilityParams:
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["initial_heading_offset_range_deg"] = list(self.initial_heading_offset_range_deg)
        return d


def learnability_from_dict(data: dict[str, Any]) -> LearnabilityParams:
    rng = data.get("initial_heading_offset_range_deg", (0.0, 0.0))
    return LearnabilityParams(
        **{k: v for k, v in data.items() if k != "initial_heading_offset_range_deg"},
        initial_heading_offset_range_deg=(float(rng[0]), float(rng[1])),
    )


def curriculum_from_dict(data: dict[str, Any]) -> CurriculumParams:
    x_ranges = tuple(tuple(r) for r in data["x_ranges_m"])
    y_range = tuple(data["y_range_m"])
    y_ranges_raw = data.get("y_ranges_m")
    y_ranges = tuple(tuple(r) for r in y_ranges_raw) if y_ranges_raw else None
    skip = {"x_ranges_m", "y_range_m", "y_ranges_m"}
    return CurriculumParams(
        **{k: v for k, v in data.items() if k not in skip},
        x_ranges_m=x_ranges,
        y_range_m=y_range,  # type: ignore[arg-type]
        y_ranges_m=y_ranges,
    )


def curriculum_to_dict(params: CurriculumParams) -> dict[str, Any]:
    d = asdict(params)
    d["x_ranges_m"] = [list(r) for r in params.x_ranges_m]
    d["y_range_m"] = list(params.y_range_m)
    if params.y_ranges_m is not None:
        d["y_ranges_m"] = [list(r) for r in params.y_ranges_m]
    else:
        d.pop("y_ranges_m", None)
    return d


DEMO_3WP_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=35.0,
    max_target_heading_change_deg_per_step=1.0,
    recovery_grace_steps=600,
    post_capture_hold_steps=0,
    initial_heading_offset_range_deg=(-3.0, 3.0),
    use_pure_pursuit=False,
    residual_heading_deg=15.0,
    residual_altitude_ft=100.0,
    residual_speed_kts=8.0,
)


def get_demo_3wp_learnability(**overrides: Any) -> LearnabilityParams:
    if overrides:
        return DEMO_3WP_LEARNABILITY.with_overrides(**overrides)
    return DEMO_3WP_LEARNABILITY


DEMO_3WP_RANDOMIZED_EASY_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=35.0,
    max_target_heading_change_deg_per_step=1.0,
    recovery_grace_steps=600,
    post_capture_hold_steps=5,
    initial_heading_offset_range_deg=(-3.0, 3.0),
    use_pure_pursuit=False,
    residual_heading_deg=15.0,
    residual_altitude_ft=100.0,
    residual_speed_kts=8.0,
)

DEMO_3WP_RANDOMIZED_MEDIUM_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=35.0,
    max_target_heading_change_deg_per_step=1.0,
    recovery_grace_steps=600,
    post_capture_hold_steps=5,
    initial_heading_offset_range_deg=(-5.0, 5.0),
    use_pure_pursuit=False,
    residual_heading_deg=15.0,
    residual_altitude_ft=100.0,
    residual_speed_kts=8.0,
)

DEMO_3WP_RANDOMIZED_FULL_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=35.0,
    max_target_heading_change_deg_per_step=1.0,
    recovery_grace_steps=600,
    post_capture_hold_steps=10,
    initial_heading_offset_range_deg=(-8.0, 8.0),
    use_pure_pursuit=False,
    residual_heading_deg=15.0,
    residual_altitude_ft=100.0,
    residual_speed_kts=8.0,
)

DEMO_3WP_RANDOMIZED_EASY_NORTHBOUND_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=35.0,
    max_target_heading_change_deg_per_step=1.0,
    recovery_grace_steps=600,
    post_capture_hold_steps=10,
    initial_heading_offset_range_deg=(-3.0, 3.0),
    use_pure_pursuit=False,
    residual_heading_deg=15.0,
    residual_altitude_ft=100.0,
    residual_speed_kts=8.0,
)

DEMO_3WP_RANDOMIZED_ULTRA_EASY_LEARNABILITY = LearnabilityParams(
    teacher_cruise_altitude_ft=3000.0,
    teacher_cruise_speed_kts=90.0,
    pure_pursuit_max_bearing_error_deg=25.0,
    max_target_heading_change_deg_per_step=0.5,
    recovery_grace_steps=600,
    post_capture_hold_steps=15,
    initial_heading_offset_range_deg=(-1.0, 1.0),
    use_pure_pursuit=True,
    residual_heading_deg=8.0,
    residual_altitude_ft=50.0,
    residual_speed_kts=5.0,
)

RANDOMIZED_STAGE_LEARNABILITY: dict[str, LearnabilityParams] = {
    "demo_3wp_randomized_easy": DEMO_3WP_RANDOMIZED_EASY_LEARNABILITY,
    "demo_3wp_randomized_easy_northbound": DEMO_3WP_RANDOMIZED_EASY_NORTHBOUND_LEARNABILITY,
    "demo_3wp_randomized_ultra_easy": DEMO_3WP_RANDOMIZED_ULTRA_EASY_LEARNABILITY,
    "demo_3wp_randomized_medium": DEMO_3WP_RANDOMIZED_MEDIUM_LEARNABILITY,
    "demo_3wp_randomized_full": DEMO_3WP_RANDOMIZED_FULL_LEARNABILITY,
    "demo_3wp_randomized": DEMO_3WP_RANDOMIZED_FULL_LEARNABILITY,
}


def get_randomized_stage_learnability(stage: str, **overrides: Any) -> LearnabilityParams:
    from .curriculum_config import resolve_randomized_stage

    mode = resolve_randomized_stage(stage)
    base = RANDOMIZED_STAGE_LEARNABILITY.get(mode, DEMO_3WP_RANDOMIZED_FULL_LEARNABILITY)
    if overrides:
        return base.with_overrides(**overrides)
    return base


def get_demo_3wp_randomized_learnability(**overrides: Any) -> LearnabilityParams:
    return get_randomized_stage_learnability("full", **overrides)


def make_learnable_attempts() -> list[tuple[int, CurriculumParams, LearnabilityParams, str]]:
    """Up to 5 progressive learnability attempts for teacher baseline."""
    base = get_curriculum_params("random_3wp_easy")
    return [
        (
            0,
            base,
            LearnabilityParams(
                use_pure_pursuit=True, max_target_heading_change_deg_per_step=3.0
            ),
            "baseline_pure_pursuit_rate_limit",
        ),
        (
            1,
            base.with_overrides(max_steps=3500, capture_radius_m=250.0),
            LearnabilityParams(
                use_pure_pursuit=True, max_target_heading_change_deg_per_step=3.0
            ),
            "horizon_3500_capture_250",
        ),
        (
            2,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=250.0,
                x_ranges_m=((300.0, 500.0), (700.0, 1000.0), (1100.0, 1500.0)),
                y_range_m=(-250.0, 250.0),
            ),
            LearnabilityParams(
                use_pure_pursuit=True, max_target_heading_change_deg_per_step=3.0
            ),
            "closer_waypoints",
        ),
        (
            3,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=250.0,
                x_ranges_m=((300.0, 500.0), (700.0, 1000.0), (1100.0, 1500.0)),
                y_range_m=(-250.0, 250.0),
                min_safe_altitude_ft=1000.0,
                min_safe_speed_kts=45.0,
                max_abs_roll_deg=85.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=2.5,
                initial_heading_offset_range_deg=(-30.0, 30.0),
                recovery_grace_steps=100,
            ),
            "safety_recovery_heading_offset",
        ),
        (
            4,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=250.0,
                x_ranges_m=((300.0, 500.0), (700.0, 1000.0), (1100.0, 1500.0)),
                y_range_m=(-250.0, 250.0),
                min_safe_altitude_ft=1000.0,
                min_safe_speed_kts=42.0,
                max_abs_roll_deg=85.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=2.0,
                pure_pursuit_max_bearing_error_deg=35.0,
                initial_heading_offset_range_deg=(-20.0, 20.0),
                recovery_grace_steps=120,
            ),
            "full_learnable_tuned",
        ),
        (
            5,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=280.0,
                x_ranges_m=((250.0, 400.0), (550.0, 800.0), (900.0, 1200.0)),
                y_range_m=(-200.0, 200.0),
                min_safe_altitude_ft=900.0,
                min_safe_speed_kts=38.0,
                max_abs_roll_deg=100.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=1.5,
                pure_pursuit_max_bearing_error_deg=18.0,
                initial_heading_offset_range_deg=(-15.0, 15.0),
                recovery_grace_steps=150,
                teacher_cruise_altitude_ft=3000.0,
                teacher_cruise_speed_kts=102.0,
            ),
            "gentle_pursuit_close_wps",
        ),
        (
            6,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=300.0,
                x_ranges_m=((280.0, 380.0), (500.0, 700.0), (750.0, 1000.0)),
                y_range_m=(-150.0, 150.0),
                min_safe_altitude_ft=850.0,
                min_safe_speed_kts=35.0,
                max_abs_roll_deg=120.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=1.5,
                pure_pursuit_max_bearing_error_deg=15.0,
                initial_heading_offset_range_deg=(-10.0, 10.0),
                recovery_grace_steps=200,
                teacher_cruise_altitude_ft=3000.0,
                teacher_cruise_speed_kts=100.0,
            ),
            "sequential_close_wps_no_roll_term",
        ),
        (
            7,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=320.0,
                x_ranges_m=((300.0, 400.0), (520.0, 620.0), (740.0, 840.0)),
                y_range_m=(-80.0, 80.0),
                min_safe_altitude_ft=600.0,
                min_safe_speed_kts=32.0,
                max_abs_roll_deg=120.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=1.2,
                pure_pursuit_max_bearing_error_deg=12.0,
                initial_heading_offset_range_deg=(-8.0, 8.0),
                recovery_grace_steps=250,
                post_capture_hold_steps=35,
                teacher_cruise_altitude_ft=3020.0,
                teacher_cruise_speed_kts=98.0,
            ),
            "collinear_close_path",
        ),
        (
            8,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=400.0,
                x_ranges_m=((340.0, 380.0), (480.0, 520.0), (630.0, 670.0)),
                y_range_m=(-25.0, 25.0),
                min_safe_altitude_ft=400.0,
                min_safe_speed_kts=28.0,
                max_abs_roll_deg=120.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=1.0,
                pure_pursuit_max_bearing_error_deg=10.0,
                initial_heading_offset_range_deg=(-5.0, 5.0),
                recovery_grace_steps=300,
                post_capture_hold_steps=50,
                teacher_cruise_altitude_ft=3000.0,
                teacher_cruise_speed_kts=95.0,
            ),
            "ultra_collinear_wide_capture",
        ),
        (
            9,
            base.with_overrides(
                max_steps=4000,
                capture_radius_m=450.0,
                x_ranges_m=((340.0, 380.0), (480.0, 520.0), (630.0, 670.0)),
                y_range_m=(-25.0, 25.0),
                min_safe_altitude_ft=400.0,
                min_safe_speed_kts=28.0,
                max_abs_roll_deg=120.0,
            ),
            LearnabilityParams(
                use_pure_pursuit=True,
                max_target_heading_change_deg_per_step=1.0,
                pure_pursuit_max_bearing_error_deg=10.0,
                initial_heading_offset_range_deg=(-5.0, 5.0),
                recovery_grace_steps=300,
                post_capture_hold_steps=60,
                teacher_cruise_altitude_ft=3000.0,
                teacher_cruise_speed_kts=95.0,
            ),
            "ultra_collinear_capture_450",
        ),
    ]


TEACHER_SUCCESS_MIN_CAPTURED = 2.0
TEACHER_SUCCESS_MAX_CRASH_RATE = 0.30
