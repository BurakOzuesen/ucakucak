"""RL benchmark environments for JSBSim + Gymnasium."""

from .guidance_adapter import (
    GuidanceAdapter,
    GuidanceCommand,
    GuidanceState,
    PlaceholderGuidanceAdapter,
    SafeGuidanceAdapter,
    SafeGuidanceParams,
    SimplePIDGuidanceAdapter,
    SimplePIDParams,
    DemoAssistedGuidanceAdapter,
    DemoAssistedParams,
)
from .jsbsim_gym_env import JSBSimGymEnv
from .curriculum_config import (
    CAMPAIGN_STAGE_ORDER,
    CurriculumParams,
    STAGE_SUCCESS,
    decrease_difficulty,
    get_curriculum_params,
    increase_difficulty,
)
from .f16_nav_rl_env import F16NavRLEnv
from .f16_random_3wp_env import F16Random3WPEnv
from .jsbsim_waypoint_demo_env import JSBSimWaypointDemoEnv

__all__ = [
    "F16NavRLEnv",
    "F16Random3WPEnv",
    "JSBSimGymEnv",
    "JSBSimWaypointDemoEnv",
    "CurriculumParams",
    "CAMPAIGN_STAGE_ORDER",
    "STAGE_SUCCESS",
    "get_curriculum_params",
    "increase_difficulty",
    "decrease_difficulty",
    "GuidanceAdapter",
    "GuidanceCommand",
    "GuidanceState",
    "PlaceholderGuidanceAdapter",
    "SafeGuidanceAdapter",
    "SafeGuidanceParams",
    "SimplePIDGuidanceAdapter",
    "SimplePIDParams",
    "DemoAssistedGuidanceAdapter",
    "DemoAssistedParams",
]
