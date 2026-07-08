"""Shared env + episode helpers for TASK-DEMO-FINAL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rl_benchmark_env import JSBSimWaypointDemoEnv
from rl_benchmark_env.curriculum_config import (
    CurriculumParams,
    PPO_STAGE_GATE,
    TEACHER_GATE_CRITERIA,
    get_curriculum_params,
    resolve_randomized_stage,
)
from rl_benchmark_env.learnability_config import (
    LearnabilityParams,
    curriculum_from_dict,
    curriculum_to_dict,
    get_demo_3wp_learnability,
    get_demo_3wp_randomized_learnability,
    get_randomized_stage_learnability,
    learnability_from_dict,
)
from rl_benchmark_env.strategy_config import (
    ActionStrategyParams,
    DEFAULT_ACTION_STRATEGY,
    DEFAULT_REWARD_STRATEGY,
    RewardStrategyParams,
    action_strategy_from_dict,
    reward_strategy_from_dict,
    strategy_bundle_to_dict,
)

RandomizedStage = Literal["easy", "easy_northbound", "medium", "full", "ultra_easy"]
DemoCurriculumMode = Literal[
    "demo_3wp",
    "demo_3wp_randomized",
    "demo_3wp_randomized_easy",
    "demo_3wp_randomized_easy_northbound",
    "demo_3wp_randomized_ultra_easy",
    "demo_3wp_randomized_medium",
    "demo_3wp_randomized_full",
]
DemoPolicy = Literal["teacher", "residual", "random"]


class FixedDemoResetWrapper(gym.Wrapper):
    """Force reproducible demo scene (fixed WPs + heading) on every reset."""

    def __init__(self, env: gym.Env, reset_options: dict[str, Any], seed: int) -> None:
        super().__init__(env)
        self._reset_options = reset_options
        self._seed = seed

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        return self.env.reset(seed=self._seed, options=self._reset_options)


def wrap_demo_env_for_training(
    env: JSBSimWaypointDemoEnv,
    cfg_meta: dict[str, Any],
) -> gym.Env:
    reset_options = get_demo_reset_options(cfg_meta) or {}
    demo_seed = int(cfg_meta.get("demo_seed", 0))
    return FixedDemoResetWrapper(env, reset_options, demo_seed)


def default_demo_curriculum(**overrides: Any) -> CurriculumParams:
    params = get_curriculum_params("demo_3wp")
    if overrides:
        return params.with_overrides(**overrides)
    return params


def get_randomized_stage_curriculum(stage: RandomizedStage | str, **overrides: Any) -> CurriculumParams:
    mode = resolve_randomized_stage(str(stage))
    params = get_curriculum_params(mode)
    if overrides:
        return params.with_overrides(**overrides)
    return params


def load_stage_strategy_config(path: Path) -> tuple[CurriculumParams, LearnabilityParams, RewardStrategyParams, ActionStrategyParams, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    curriculum = curriculum_from_dict(data["curriculum"])
    learnability = learnability_from_dict(data["learnability"])
    reward = reward_strategy_from_dict(data.get("reward", DEFAULT_REWARD_STRATEGY.to_dict()))
    action = action_strategy_from_dict(data.get("action", DEFAULT_ACTION_STRATEGY.to_dict()))
    return curriculum, learnability, reward, action, data


def save_stage_strategy_config(
    path: Path,
    *,
    stage: str,
    curriculum: CurriculumParams,
    learnability: LearnabilityParams,
    reward: RewardStrategyParams,
    action: ActionStrategyParams,
    teacher_passed: bool,
    teacher_metrics: dict[str, Any] | None = None,
    ease_notes: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "curriculum_mode": resolve_randomized_stage(stage),
        "teacher_passed": teacher_passed,
        "curriculum": curriculum_to_dict(curriculum),
        "learnability": learnability.to_dict(),
        **strategy_bundle_to_dict(reward, action),
        "teacher_metrics": teacher_metrics or {},
        "ease_notes": ease_notes or [],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def make_randomized_stage_env(
    stage: RandomizedStage | str,
    *,
    mode: DemoPolicy = "residual",
    curriculum: CurriculumParams | None = None,
    learnability: LearnabilityParams | None = None,
    reward_strategy: RewardStrategyParams | None = None,
    action_strategy: ActionStrategyParams | None = None,
    diagnostic_mode: bool = False,
    energy_aware: bool = False,
    airspeed_first: bool = False,
) -> JSBSimWaypointDemoEnv:
    curriculum_mode = resolve_randomized_stage(str(stage))  # type: ignore[assignment]
    learn = learnability or get_randomized_stage_learnability(str(stage))
    if airspeed_first:
        learn = learn.with_overrides(airspeed_first_guidance=True)
    elif energy_aware:
        learn = learn.with_overrides(energy_aware_guidance=True)
    return JSBSimWaypointDemoEnv(
        curriculum_mode=curriculum_mode,  # type: ignore[arg-type]
        curriculum_params=curriculum or get_randomized_stage_curriculum(stage),
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode="teacher" if mode == "teacher" else "residual",
        learnability_params=learn,
        reward_strategy=reward_strategy or DEFAULT_REWARD_STRATEGY,
        action_strategy=action_strategy or DEFAULT_ACTION_STRATEGY,
        diagnostic_mode=diagnostic_mode,
        diagnostic_heading_audit=diagnostic_mode,
    )


def compute_path_length_m(result: dict[str, Any]) -> float:
    xs = result.get("trajectory_x", [])
    ys = result.get("trajectory_y", [])
    if len(xs) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(xs)):
        total += float(np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
    return total


def mean_capture_distance_m(result: dict[str, Any]) -> float:
    events = result.get("capture_events", [])
    if not events:
        return float("nan")
    return float(np.mean([float(e["distance_to_waypoint_m"]) for e in events]))


def check_teacher_gate(stage: str, metrics: dict[str, float]) -> bool:
    mode = resolve_randomized_stage(stage)
    gate = TEACHER_GATE_CRITERIA.get(mode, {})
    if not gate:
        return True
    if metrics.get("mean_captured", 0.0) < gate.get("min_mean_captured", 0.0):
        return False
    if metrics.get("crash_rate", 1.0) > gate.get("max_crash_rate", 1.0):
        return False
    if gate.get("require_3of3", 0.0) > 0 and metrics.get("max_captured", 0.0) < 3.0:
        return False
    return True


def check_ppo_stage_gate(stage: str, ppo: dict[str, float], random: dict[str, float] | None = None, n_3of3: int = 0) -> bool:
    mode = resolve_randomized_stage(stage)
    gate = PPO_STAGE_GATE.get(mode, {})
    if not gate:
        return True
    if ppo.get("mean_captured", 0.0) < gate.get("min_mean_captured", 0.0):
        return False
    if ppo.get("crash_rate", 1.0) > gate.get("max_crash_rate", 1.0):
        return False
    if n_3of3 < int(gate.get("min_replay_3of3", 0)):
        return False
    if gate.get("require_ppo_ge_random", 0.0) > 0 and random is not None:
        if ppo.get("mean_captured", 0.0) < random.get("mean_captured", 0.0):
            return False
    return True
def get_demo_randomized_curriculum(**overrides: Any) -> CurriculumParams:
    return get_randomized_stage_curriculum("full", **overrides)


def get_demo_randomized_learnability(**overrides: Any) -> LearnabilityParams:
    return get_demo_3wp_randomized_learnability(**overrides)


def make_demo_env(
    curriculum: CurriculumParams,
    learnability: LearnabilityParams,
    *,
    mode: DemoPolicy = "residual",
    curriculum_mode: DemoCurriculumMode = "demo_3wp",
) -> JSBSimWaypointDemoEnv:
    learnability_mode = "teacher" if mode == "teacher" else "residual"
    if mode == "random":
        learnability_mode = "residual"
    return JSBSimWaypointDemoEnv(
        curriculum_mode=curriculum_mode,  # type: ignore[arg-type]
        curriculum_params=curriculum,
        reward_mode="campaign",
        observation_mode="campaign",
        learnability_mode=learnability_mode,  # type: ignore[arg-type]
        learnability_params=learnability,
    )


def make_randomized_demo_env(mode: DemoPolicy = "residual") -> JSBSimWaypointDemoEnv:
    return make_demo_env(
        get_demo_randomized_curriculum(),
        get_demo_randomized_learnability(),
        mode=mode,
        curriculum_mode="demo_3wp_randomized",
    )


def waypoint_trace_fields(waypoints: list[tuple[float, float]]) -> dict[str, float]:
    fields: dict[str, float] = {}
    for idx, (x, y) in enumerate(waypoints[:3], start=1):
        fields[f"wp{idx}_x_m"] = float(x)
        fields[f"wp{idx}_y_m"] = float(y)
    return fields


def load_demo_config(path: Path) -> tuple[CurriculumParams, LearnabilityParams, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    fixed = data.get("fixed_waypoints")
    if fixed:
        data["_fixed_waypoints_tuples"] = [(float(x), float(y)) for x, y in fixed]
    return (
        curriculum_from_dict(data["curriculum"]),
        learnability_from_dict(data["learnability"]),
        data,
    )


def get_fixed_waypoints(cfg_meta: dict[str, Any]) -> list[tuple[float, float]] | None:
    raw = cfg_meta.get("_fixed_waypoints_tuples") or cfg_meta.get("fixed_waypoints")
    if not raw:
        return None
    return [(float(x), float(y)) for x, y in raw]


def get_demo_reset_options(cfg_meta: dict[str, Any]) -> dict[str, Any] | None:
    options: dict[str, Any] = {}
    fixed = get_fixed_waypoints(cfg_meta)
    if fixed:
        options["fixed_waypoints"] = fixed
    if "demo_heading_offset_deg" in cfg_meta:
        options["heading_offset_deg"] = float(cfg_meta["demo_heading_offset_deg"])
    return options or None


def save_demo_config(
    path: Path,
    curriculum: CurriculumParams,
    learnability: LearnabilityParams,
    *,
    demo_seed: int,
    teacher_success: bool,
    ease_notes: list[str] | None = None,
    fixed_waypoints: list[tuple[float, float]] | None = None,
    demo_heading_offset_deg: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "demo_mode": "demo_3wp",
        "teacher_success": teacher_success,
        "demo_seed": demo_seed,
        "curriculum": curriculum_to_dict(curriculum),
        "learnability": learnability.to_dict(),
        "ease_notes": ease_notes or [],
    }
    if fixed_waypoints:
        payload["fixed_waypoints"] = [[float(x), float(y)] for x, y in fixed_waypoints]
    if demo_heading_offset_deg is not None:
        payload["demo_heading_offset_deg"] = float(demo_heading_offset_deg)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_demo_episode(
    env: JSBSimWaypointDemoEnv,
    seed: int,
    *,
    model: PPO | None = None,
    policy: DemoPolicy = "residual",
    episode_index: int = 0,
    trace_rows: list[dict[str, Any]] | None = None,
    deterministic: bool = True,
    fixed_waypoints: list[tuple[float, float]] | None = None,
    reset_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    options = dict(reset_options or {})
    if fixed_waypoints:
        options["fixed_waypoints"] = fixed_waypoints
    obs, info = env.reset(seed=seed, options=options or None)
    heading_offset_deg = float(env._init_heading_offset_deg)
    waypoints = list(info["waypoints"])
    wp_fields = waypoint_trace_fields(waypoints)
    total_wp = int(info["total_waypoints"])
    trajectory_x = [float(info["local_x_m"])]
    trajectory_y = [float(info["local_y_m"])]
    distances: list[float] = []
    rewards: list[float] = []
    capture_events: list[dict[str, Any]] = []
    zero = np.zeros(3, dtype=np.float32)

    terminated = truncated = False
    unsafe = False
    step_idx = 0
    min_speed_kts = float("inf")
    min_altitude_ft = float("inf")
    while not (terminated or truncated):
        if policy == "teacher":
            action = zero
        elif model is None or policy == "random":
            action = env.action_space.sample()
        else:
            try:
                action, _ = model.predict(obs, deterministic=deterministic)
                action = np.asarray(action, dtype=np.float32)
                if not np.all(np.isfinite(action)):
                    action = zero
            except (ValueError, RuntimeError):
                action = zero

        obs, reward, terminated, truncated, info = env.step(action)
        step_idx += 1
        trajectory_x.append(float(info["local_x_m"]))
        trajectory_y.append(float(info["local_y_m"]))
        distances.append(float(info["distance_to_waypoint_m"]))
        rewards.append(float(reward))
        unsafe = unsafe or bool(info.get("unsafe_termination", False))
        min_speed_kts = min(min_speed_kts, float(info.get("speed_kts", 0.0)))
        min_altitude_ft = min(min_altitude_ft, float(info.get("altitude_ft", 0.0)))

        if trace_rows is not None:
            trace_rows.append(
                {
                    "episode": episode_index,
                    "step": step_idx,
                    "sim_time_sec": float(info.get("sim_time_sec", 0.0)),
                    "local_x_m": float(info["local_x_m"]),
                    "local_y_m": float(info["local_y_m"]),
                    "distance_to_waypoint_m": float(info["distance_to_waypoint_m"]),
                    "active_waypoint_index": int(info["active_waypoint_index"]),
                    "captured_count": int(info["captured_count"]),
                    "capture_event": int(bool(info.get("capture_event", False))),
                    "heading_offset_deg": heading_offset_deg,
                    **wp_fields,
                }
            )

        if info.get("capture_event") and info.get("capture_event_details"):
            event = dict(info["capture_event_details"])
            event["episode"] = episode_index
            capture_events.append(event)

    final_wp_idx = min(int(info["active_waypoint_index"]), len(waypoints) - 1)
    final_wp = waypoints[final_wp_idx]
    final_distance = float(
        np.hypot(float(info["local_x_m"]) - final_wp[0], float(info["local_y_m"]) - final_wp[1])
    )
    return {
        "seed": seed,
        "episode_index": episode_index,
        "captured_count": int(info["captured_count"]),
        "all_captured": int(info["captured_count"]) >= total_wp,
        "total_waypoints": total_wp,
        "final_distance": final_distance,
        "total_reward": float(sum(rewards)),
        "episode_length": len(rewards),
        "unsafe_termination": int(unsafe),
        "timeout_termination": int(info.get("timeout_termination", False)),
        "trajectory_x": trajectory_x,
        "trajectory_y": trajectory_y,
        "distances": distances,
        "waypoints": waypoints,
        "end_x": float(info["local_x_m"]),
        "end_y": float(info["local_y_m"]),
        "capture_events": capture_events,
        "capture_radius_m": float(env.capture_radius_m),
        "heading_offset_deg": heading_offset_deg,
        "path_length_m": compute_path_length_m(
            {"trajectory_x": trajectory_x, "trajectory_y": trajectory_y}
        ),
        "mean_capture_distance_m": mean_capture_distance_m(
            {"capture_events": capture_events}
        ),
        "min_speed_kts": float(min_speed_kts if min_speed_kts != float("inf") else 0.0),
        "min_altitude_ft": float(min_altitude_ft if min_altitude_ft != float("inf") else 0.0),
        "terminated_reason": str(info.get("terminated_reason", "none")),
        "policy_source": "ppo_residual" if (model is not None and policy == "residual") else str(policy),
        **wp_fields,
    }
