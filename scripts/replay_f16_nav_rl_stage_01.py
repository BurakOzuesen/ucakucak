"""Replay best PPO model across 4 scenarios (1 episode each)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
BEST_MODEL = ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"
MANIFEST_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_replay_manifest.json"
HEADING = 90.0


def plot_combined_speed_alt(trace: list[dict], out_path: Path, title: str) -> None:
    steps = list(range(len(trace)))
    speed = [r.get("speed_kts", 0) for r in trace]
    alt = [r.get("altitude_ft", 0) for r in trace]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(steps, speed, color="tab:blue", label="speed_kts")
    ax1.set_xlabel("step")
    ax1.set_ylabel("speed_kts", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(steps, alt, color="tab:orange", label="altitude_ft")
    ax2.set_ylabel("altitude_ft", color="tab:orange")
    ax1.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_pitch_roll(trace: list[dict], out_path: Path, title: str) -> None:
    steps = list(range(len(trace)))
    pitch = [r.get("pitch_deg", 0) for r in trace]
    roll = [r.get("roll_deg", 0) for r in trace]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, pitch, label="pitch_deg")
    ax.plot(steps, roll, label="roll_deg")
    ax.set_xlabel("step")
    ax.set_ylabel("deg")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> int:
    if not BEST_MODEL.exists():
        print(f"Missing best model: {BEST_MODEL}")
        return 1

    cfg = load_f16_nav_rl_config(DEFAULT_STAGE01_CONFIG)
    model = PPO.load(str(BEST_MODEL))
    env = F16NavRLEnv(config_dict=cfg, fixed_heading_deg=HEADING)
    manifest: dict = {"generated_at": datetime.now(timezone.utc).isoformat(), "scenarios": {}}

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

            prefix = f"f16_nav_rl_stage_01_replay_trace_{scene}"
            trace_csv = ROOT / "outputs" / "logs" / f"{prefix}.csv"
            plot_2d = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_trajectory_2d.png"
            plot_3d = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_trajectory_3d.png"
            plot_sa = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_speed_altitude.png"
            plot_pr = ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_pitch_roll.png"

            write_trace_csv(trace_csv, env.trace)
            plot_trajectory_2d(env.trace, env.waypoints, plot_2d, f"Stage01 Replay {scene}")
            plot_trajectory_3d(env.trace, plot_3d, f"Stage01 Replay {scene} 3D")
            plot_combined_speed_alt(env.trace, plot_sa, f"Stage01 Replay {scene} speed/alt")
            plot_pitch_roll(env.trace, plot_pr, f"Stage01 Replay {scene} pitch/roll")

            manifest["scenarios"][scene] = {
                "captured_count": info.get("captured_count"),
                "total_waypoints": len(env.waypoints),
                "total_reward": total_reward,
                "terminated_reason": info.get("terminated_reason"),
                "trace_csv": str(trace_csv),
                "plots": [str(plot_2d), str(plot_3d), str(plot_sa), str(plot_pr)],
            }
            print(f"  {scene}: {info.get('captured_count')}/{len(env.waypoints)}")
    finally:
        env.close()

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"=== F-16 Nav RL Stage01 Replay ===\nManifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
