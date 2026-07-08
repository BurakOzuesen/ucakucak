"""Random nonlinear 3-waypoint mission generator for F-16 nav RL."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

CURRICULUM_PARAMS: dict[str, dict[str, tuple[float, float]]] = {
    "easy": {
        "segment_distance_m": (5000.0, 8000.0),
        "turn_angle_deg": (25.0, 75.0),
    },
    "medium": {
        "segment_distance_m": (7000.0, 11000.0),
        "turn_angle_deg": (35.0, 110.0),
    },
    "full": {
        "segment_distance_m": (8000.0, 14000.0),
        "turn_angle_deg": (45.0, 140.0),
    },
}

DEFAULT_ALTITUDE_FT = 10000.0
MIN_BEARING_DELTA_DEG = 25.0
MAX_TURN_ABS_DEG = 150.0
MIN_WP_SEPARATION_M = 3500.0
MAX_TOTAL_PATH_M = 40000.0
MAX_GENERATION_ATTEMPTS = 200


def _bearing_delta_deg(b1: float, b2: float) -> float:
    return abs((b2 - b1 + 180.0) % 360.0 - 180.0)


def _point_from_bearing(x: float, y: float, bearing_deg: float, dist_m: float) -> tuple[float, float]:
    rad = math.radians(bearing_deg)
    return x + dist_m * math.sin(rad), y + dist_m * math.cos(rad)


def _min_pairwise_distance(waypoints: list[tuple[float, float]]) -> float:
    best = float("inf")
    for i in range(len(waypoints)):
        for j in range(i + 1, len(waypoints)):
            wx1, wy1 = waypoints[i]
            wx2, wy2 = waypoints[j]
            best = min(best, math.hypot(wx2 - wx1, wy2 - wy1))
    return best


def _collinearity_score(
    waypoints: list[tuple[float, float]],
    bearings: list[float],
) -> float:
    if len(bearings) < 2:
        return 0.0
    d12 = _bearing_delta_deg(bearings[0], bearings[1])
    d23 = _bearing_delta_deg(bearings[1], bearings[2]) if len(bearings) > 2 else d12
    return min(d12, d23)


def generate_random_3wp_mission(
    seed: int,
    curriculum: str = "easy",
    init_altitude_ft: float = DEFAULT_ALTITUDE_FT,
    init_speed_kts: float = 275.0,
    num_waypoints: int = 3,
    altitude_jitter_ft: float = 200.0,
) -> dict[str, Any]:
    if num_waypoints != 3:
        raise ValueError("Only 3-waypoint missions supported")
    if curriculum not in CURRICULUM_PARAMS:
        raise ValueError(f"Unknown curriculum: {curriculum}")

    params = CURRICULUM_PARAMS[curriculum]
    dist_lo, dist_hi = params["segment_distance_m"]
    turn_lo, turn_hi = params["turn_angle_deg"]
    rng = np.random.default_rng(seed)

    for _ in range(MAX_GENERATION_ATTEMPTS):
        init_heading_deg = float(rng.uniform(0.0, 360.0))
        distances = [float(rng.uniform(dist_lo, dist_hi)) for _ in range(3)]
        turns = []
        for _ in range(2):
            mag = float(rng.uniform(turn_lo, turn_hi))
            sign = float(rng.choice([-1.0, 1.0]))
            turns.append(sign * mag)

        if any(abs(t) > MAX_TURN_ABS_DEG for t in turns):
            continue

        bearings: list[float] = [init_heading_deg]
        bearings.append((bearings[-1] + turns[0]) % 360.0)
        bearings.append((bearings[-1] + turns[1]) % 360.0)

        if _bearing_delta_deg(bearings[0], bearings[1]) < MIN_BEARING_DELTA_DEG:
            continue
        if _bearing_delta_deg(bearings[1], bearings[2]) < MIN_BEARING_DELTA_DEG:
            continue

        x, y = 0.0, 0.0
        wp_coords: list[tuple[float, float]] = []
        for dist, brg in zip(distances, bearings):
            x, y = _point_from_bearing(x, y, brg, dist)
            wp_coords.append((x, y))

        if sum(distances) > MAX_TOTAL_PATH_M:
            continue
        if _min_pairwise_distance(wp_coords) < MIN_WP_SEPARATION_M:
            continue
        if _collinearity_score(wp_coords, bearings) < MIN_BEARING_DELTA_DEG:
            continue

        alt_base = init_altitude_ft
        waypoints = [
            {
                "x_m": wx,
                "y_m": wy,
                "altitude_ft": alt_base + float(rng.uniform(-altitude_jitter_ft, altitude_jitter_ft)),
            }
            for wx, wy in wp_coords
        ]
        path_turn_score = float(abs(turns[0]) + abs(turns[1]))

        return {
            "seed": seed,
            "curriculum": curriculum,
            "init_heading_deg": init_heading_deg,
            "init_altitude_ft": init_altitude_ft,
            "init_speed_kts": init_speed_kts,
            "num_waypoints": num_waypoints,
            "waypoints": waypoints,
            "segment_bearings_deg": bearings,
            "segment_distances_m": distances,
            "turn_angles_deg": turns,
            "path_turn_score": path_turn_score,
            "valid": True,
        }

    raise RuntimeError(f"Failed to generate valid mission for seed={seed} curriculum={curriculum}")


def validate_mission(mission: dict[str, Any]) -> dict[str, Any]:
    wps = [(w["x_m"], w["y_m"]) for w in mission["waypoints"]]
    bearings = list(mission["segment_bearings_deg"])
    turns = list(mission["turn_angles_deg"])
    checks = {
        "non_collinear": _collinearity_score(wps, bearings) >= MIN_BEARING_DELTA_DEG,
        "bearing_delta_12": _bearing_delta_deg(bearings[0], bearings[1]) >= MIN_BEARING_DELTA_DEG,
        "bearing_delta_23": _bearing_delta_deg(bearings[1], bearings[2]) >= MIN_BEARING_DELTA_DEG,
        "turn_within_limit": all(abs(t) <= MAX_TURN_ABS_DEG for t in turns),
        "min_separation": _min_pairwise_distance(wps) >= MIN_WP_SEPARATION_M,
        "max_path_length": sum(mission["segment_distances_m"]) <= MAX_TOTAL_PATH_M,
    }
    checks["valid"] = all(checks.values())
    return checks
