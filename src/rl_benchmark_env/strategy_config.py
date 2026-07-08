"""Reward and action strategy parameters for randomized 3WP (TASK-RL-RANDOMIZED-STRATEGY)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass
class RewardStrategyParams:
    distance_progress_coef: float = 0.08
    bearing_penalty_coef: float = 0.01
    altitude_penalty_coef: float = 0.0005
    speed_penalty_coef: float = 0.005
    step_penalty: float = 0.001
    capture_bonus: float = 250.0
    mission_bonus: float = 600.0
    unsafe_penalty: float = 200.0
    speed_safety_enabled: bool = False
    speed_critical_kts: float = 70.0
    speed_critical_penalty: float = 5.0
    speed_safe_low_kts: float = 85.0
    speed_safe_high_kts: float = 115.0
    speed_safe_bonus: float = 0.05

    def with_overrides(self, **kwargs: Any) -> RewardStrategyParams:
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActionStrategyParams:
    residual_action_clip: float = 0.12
    residual_action_deadband: float = 0.01

    def with_overrides(self, **kwargs: Any) -> ActionStrategyParams:
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_REWARD_STRATEGY = RewardStrategyParams()
DEFAULT_ACTION_STRATEGY = ActionStrategyParams()


def reward_strategy_from_dict(data: dict[str, Any]) -> RewardStrategyParams:
    return RewardStrategyParams(**data)


def action_strategy_from_dict(data: dict[str, Any]) -> ActionStrategyParams:
    return ActionStrategyParams(**data)


def strategy_bundle_to_dict(
    reward: RewardStrategyParams,
    action: ActionStrategyParams,
) -> dict[str, Any]:
    return {
        "reward": reward.to_dict(),
        "action": action.to_dict(),
    }
