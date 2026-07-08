"""Audit TASK-RL-03 claimed 3/3 capture with event logging and audited plot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capture_audit_utils import (  # noqa: E402
    make_env_from_cfg,
    plot_audited_trajectory,
    run_episode_with_capture_log,
    summarize_capture_events,
    write_capture_events_csv,
)
from stable_baselines3 import PPO  # noqa: E402

SUMMARY_JSON = OUTPUT_DIR / "logs" / "random_3wp_until_3of3_summary.json"
MODEL_PATH = OUTPUT_DIR / "models" / "random_3wp_until_3of3" / "checkpoint_100k.zip"
CAPTURE_EVENTS_CSV = OUTPUT_DIR / "logs" / "random_3wp_capture_events_audit.csv"
AUDITED_PLOT = OUTPUT_DIR / "plots" / "random_3wp_3of3_success_trajectory_audited.png"
AUDIT_REPORT_JSON = OUTPUT_DIR / "logs" / "random_3wp_capture_audit_report.json"
STRICT_DISPLAY_RADIUS_M = 150.0


def find_claimed_3of3_episode(model: PPO, cfg: dict, base_seed: int, episodes: int) -> dict:
    env = make_env_from_cfg(cfg, "residual")
    best: dict | None = None
    try:
        for ep in range(episodes):
            result = run_episode_with_capture_log(env, model, base_seed + ep, episode_index=ep)
            if result["captured_count"] < 3:
                continue
            if best is None or result["final_distance"] < best["final_distance"]:
                best = result
    finally:
        env.close()
    if best is None:
        raise RuntimeError("No 3/3 episode found during audit replay.")
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit RL-03 3/3 capture claim")
    parser.add_argument("--base-seed", type=int, default=50000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with SUMMARY_JSON.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    cfg = summary["final_env_config"]
    original_radius = float(cfg["curriculum"]["capture_radius_m"])

    model = PPO.load(str(MODEL_PATH), device=args.device)
    result = find_claimed_3of3_episode(model, cfg, args.base_seed, args.episodes)
    events = result["capture_events"]

    write_capture_events_csv(CAPTURE_EVENTS_CSV, events)
    plot_audited_trajectory(
        result,
        AUDITED_PLOT,
        title="RL-03 Claimed 3/3 (audited)",
        plot_capture_radius_m=STRICT_DISPLAY_RADIUS_M,
    )

    path_length = 0.0
    xs = result["trajectory_x"]
    ys = result["trajectory_y"]
    for i in range(1, len(xs)):
        path_length += float(((xs[i] - xs[i - 1]) ** 2 + (ys[i] - ys[i - 1]) ** 2) ** 0.5)

    max_wp_dist = max(
        float(((wx - xs[0]) ** 2 + (wy - ys[0]) ** 2) ** 0.5)
        for wx, wy in result["waypoints"]
    )
    min_capture_dist = min(float(e["distance_to_waypoint_m"]) for e in events) if events else 0.0
    max_capture_dist = max(float(e["distance_to_waypoint_m"]) for e in events) if events else 0.0

    # Previous claim invalid if captures happened far from WPs under strict 150m display
    # or aircraft barely moved while claiming all WPs.
    strict_150_valid = all(
        float(e["distance_to_waypoint_m"]) <= STRICT_DISPLAY_RADIUS_M for e in events
    )
    physically_visited = path_length >= 0.5 * max_wp_dist
    previous_claim_valid = bool(
        result["captured_count"] == 3
        and strict_150_valid
        and physically_visited
    )

    report = {
        "previous_3of3_claim_valid": previous_claim_valid,
        "original_capture_radius_m": original_radius,
        "strict_display_radius_m": STRICT_DISPLAY_RADIUS_M,
        "episode_seed": result["seed"],
        "captured_count": result["captured_count"],
        "path_length_m": path_length,
        "max_waypoint_distance_from_start_m": max_wp_dist,
        "min_capture_distance_m": min_capture_dist,
        "max_capture_distance_m": max_capture_dist,
        "capture_event_summary": summarize_capture_events(events),
        "strict_150_all_valid": strict_150_valid,
        "physically_visited_waypoints": physically_visited,
        "audited_plot": str(AUDITED_PLOT),
        "capture_events_csv": str(CAPTURE_EVENTS_CSV),
    }
    AUDIT_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_REPORT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("=== RL-03 Capture Audit ===")
    print(f"Previous 3/3 claim valid: {'yes' if previous_claim_valid else 'no'}")
    print(f"Original capture_radius_m: {original_radius:.1f}")
    print(f"Path length: {path_length:.1f} m")
    print(f"Max WP distance from start: {max_wp_dist:.1f} m")
    for line in summarize_capture_events(events):
        print(f"  {line}")
    print(f"Strict 150m all valid: {strict_150_valid}")
    print(f"Capture events CSV: {CAPTURE_EVENTS_CSV}")
    print(f"Audited plot: {AUDITED_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
