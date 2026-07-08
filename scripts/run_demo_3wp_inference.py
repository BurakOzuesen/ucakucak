"""Single-command inference + replay for demo_3wp agent (TASK-DEMO-FINAL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from capture_audit_utils import write_trace_csv  # noqa: E402
from demo_env_utils import get_demo_reset_options, get_fixed_waypoints, load_demo_config, make_demo_env, run_demo_episode  # noqa: E402
from demo_viz_utils import (  # noqa: E402
    generate_replay_gif,
    plot_demo_annotated,
    plot_demo_distance,
    plot_demo_trajectory,
)

CONFIG_JSON = OUTPUT_DIR / "logs" / "demo_3wp_env_config.json"
MODEL_PATH = OUTPUT_DIR / "models" / "demo_3wp_agent.zip"
TRACE_CSV = OUTPUT_DIR / "logs" / "demo_3wp_inference_trace.csv"
TRAJ_PLOT = OUTPUT_DIR / "plots" / "demo_3wp_inference_trajectory.png"
DIST_PLOT = OUTPUT_DIR / "plots" / "demo_3wp_inference_distance.png"
REPLAY_GIF = OUTPUT_DIR / "plots" / "demo_3wp_inference_replay.gif"
ANNOTATED_PLOT = OUTPUT_DIR / "plots" / "demo_3wp_success_annotated.png"
SUMMARY_JSON = OUTPUT_DIR / "logs" / "demo_3wp_inference_summary.json"


def select_best_episode(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda d: (d["captured_count"], -d["final_distance"], d["total_reward"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run demo_3wp inference + replay")
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not CONFIG_JSON.exists():
        raise FileNotFoundError(f"Missing {CONFIG_JSON}. Run teacher search first.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run train_demo_3wp_agent.py first.")

    curriculum, learnability, cfg_meta = load_demo_config(CONFIG_JSON)
    base_seed = int(cfg_meta.get("demo_seed", 42))
    fixed_waypoints = get_fixed_waypoints(cfg_meta)
    reset_options = get_demo_reset_options(cfg_meta)
    model = PPO.load(str(MODEL_PATH), device=args.device)

    env = make_demo_env(curriculum, learnability, mode="residual")
    results: list[dict[str, Any]] = []
    try:
        for ep in range(args.max_episodes):
            trace_rows: list[dict[str, Any]] = []
            result = run_demo_episode(
                env,
                base_seed + ep,
                model=model,
                policy="residual",
                episode_index=ep,
                trace_rows=trace_rows,
                fixed_waypoints=fixed_waypoints,
                reset_options=reset_options,
            )
            result["trace_rows"] = trace_rows
            results.append(result)
            if result["captured_count"] >= 3:
                break
    finally:
        env.close()

    chosen = next((r for r in results if r["captured_count"] >= 3), select_best_episode(results))
    trace_rows = chosen.pop("trace_rows")

    write_trace_csv(TRACE_CSV, trace_rows)
    plot_demo_trajectory(chosen, TRAJ_PLOT, title="Inference Demo Episode", trace_rows=trace_rows)
    plot_demo_distance(chosen, DIST_PLOT, title="Inference Distance Profile")
    generate_replay_gif(chosen, trace_rows, REPLAY_GIF)
    plot_demo_annotated(chosen, ANNOTATED_PLOT, title="JSBSim 3-Waypoint Demo")

    summary = {
        "episodes_tried": len(results),
        "chosen_seed": chosen["seed"],
        "captured_count": chosen["captured_count"],
        "all_captured": bool(chosen["all_captured"]),
        "final_distance_m": chosen["final_distance"],
        "episode_length": chosen["episode_length"],
        "model_path": str(MODEL_PATH),
        "trace_csv": str(TRACE_CSV),
        "trajectory_plot": str(TRAJ_PLOT),
        "distance_plot": str(DIST_PLOT),
        "replay_gif": str(REPLAY_GIF),
        "annotated_plot": str(ANNOTATED_PLOT),
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("=== Demo 3WP Inference ===")
    print(f"Episodes tried: {len(results)}")
    print(f"Chosen seed: {chosen['seed']}")
    print(f"Captured: {chosen['captured_count']}/3")
    print(f"Final distance: {chosen['final_distance']:.1f} m")
    print(f"Trajectory: {TRAJ_PLOT}")
    print(f"Replay GIF: {REPLAY_GIF}")
    print(f"Annotated: {ANNOTATED_PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
