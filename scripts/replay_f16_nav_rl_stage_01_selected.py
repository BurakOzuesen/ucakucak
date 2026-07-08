"""Replay selected Stage01 PPO model across 4 scenarios."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402

from f16_nav_rl_config import DEFAULT_STAGE01_CONFIG, load_f16_nav_rl_config  # noqa: E402
from f16_teacher_core import plot_trajectory_2d, plot_trajectory_3d, write_trace_csv  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]
SELECTED_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_selected_agent.zip"
SELECTION_SUMMARY = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_selected_model_summary.json"
MANIFEST_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_selected_replay_manifest.json"
COMBINED_SA = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_robust_selected_speed_altitude.png"
COMBINED_PR = ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_robust_selected_pitch_roll.png"
HEADING = 90.0


def plot_combined_speed_alt(traces: dict[str, list[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, scene in zip(axes.flat, SCENES):
        trace = traces.get(scene, [])
        steps = list(range(len(trace)))
        speed = [r.get("speed_kts", 0) for r in trace]
        alt = [r.get("altitude_ft", 0) for r in trace]
        ax.plot(steps, speed, label="speed_kts")
        ax.plot(steps, alt, label="altitude_ft", alpha=0.7)
        ax.set_title(scene)
        ax.legend(fontsize=8)
    fig.suptitle("F-16 Nav RL Stage01 Robust Selected Speed/Altitude")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_combined_pitch_roll(traces: dict[str, list[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, scene in zip(axes.flat, SCENES):
        trace = traces.get(scene, [])
        steps = list(range(len(trace)))
        pitch = [r.get("pitch_deg", 0) for r in trace]
        roll = [r.get("roll_deg", 0) for r in trace]
        ax.plot(steps, pitch, label="pitch")
        ax.plot(steps, roll, label="roll", alpha=0.7)
        ax.set_title(scene)
        ax.legend(fontsize=8)
    fig.suptitle("F-16 Nav RL Stage01 Robust Selected Pitch/Roll")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> int:
    model_path = SELECTED_MODEL
    if SELECTION_SUMMARY.exists():
        with SELECTION_SUMMARY.open(encoding="utf-8") as handle:
            sel = json.load(handle)
        model_path = Path(sel.get("selected_model_path", SELECTED_MODEL))

    if not model_path.exists():
        print(f"Missing selected model: {model_path}")
        return 1

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE01_CONFIG)
    model = PPO.load(str(model_path))
    env = F16NavRLEnv(config_dict=cfg, fixed_heading_deg=HEADING)
    manifest: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "scenarios": {},
    }
    all_traces: dict[str, list[dict]] = {}

    try:
        for i, scene in enumerate(SCENES):
            obs, info = env.reset(seed=i, options={"scenario": scene, "heading_deg": HEADING})
            total_reward = 0.0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break

            trace_csv = ROOT / "outputs" / "logs" / f"f16_nav_rl_stage_01_robust_selected_trace_{scene}.csv"
            plot_2d = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_robust_selected_{scene}_trajectory_2d.png"
            plot_3d = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_robust_selected_{scene}_trajectory_3d.png"

            write_trace_csv(trace_csv, env.trace)
            plot_trajectory_2d(env.trace, env.waypoints, plot_2d, f"Robust Selected {scene}")
            plot_trajectory_3d(env.trace, plot_3d, f"Robust Selected {scene} 3D")
            all_traces[scene] = list(env.trace)

            manifest["scenarios"][scene] = {
                "captured_count": info.get("captured_count"),
                "total_waypoints": len(env.waypoints),
                "total_reward": total_reward,
                "terminated_reason": info.get("terminated_reason"),
                "trace_csv": str(trace_csv),
                "plots": [str(plot_2d), str(plot_3d)],
            }
            print(f"  {scene}: {info.get('captured_count')}/{len(env.waypoints)}")
    finally:
        env.close()

    plot_combined_speed_alt(all_traces, COMBINED_SA)
    plot_combined_pitch_roll(all_traces, COMBINED_PR)
    manifest["combined_plots"] = [str(COMBINED_SA), str(COMBINED_PR)]

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"=== F-16 Nav RL Stage01 Selected Replay ===\nManifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
