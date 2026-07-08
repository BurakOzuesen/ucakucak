"""Teacher baseline evaluation through F-16 nav RL env (zero residual)."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import F16NavRLEnv  # noqa: E402

OUT_CSV = ROOT / "outputs" / "logs" / "f16_nav_rl_teacher_baseline.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_teacher_baseline_summary.json"
PLOT_2D = ROOT / "outputs" / "plots" / "f16_nav_rl_teacher_baseline_trajectory_2d.png"
PLOT_3D = ROOT / "outputs" / "plots" / "f16_nav_rl_teacher_baseline_trajectory_3d.png"

SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]
EPISODES_PER_SCENE = 3


def main() -> int:
    env = F16NavRLEnv(fixed_heading_deg=90.0)
    rows: list[dict] = []
    best_trace: list[dict] = []
    best_captured = -1

    for scene in SCENES:
        for ep in range(EPISODES_PER_SCENE):
            obs, info = env.reset(seed=ep, options={"scenario": scene, "heading_deg": 90.0})
            total_reward = 0.0
            crash = False
            while True:
                obs, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
                total_reward += reward
                if info.get("unsafe"):
                    crash = True
                if terminated or truncated:
                    break
            row = {
                "scenario": scene,
                "episode": ep,
                "captured_count": info.get("captured_count", 0),
                "total_waypoints": len(env.waypoints),
                "crash": crash,
                "total_reward": total_reward,
                "terminated_reason": info.get("terminated_reason"),
                "final_distance_m": info.get("distance_to_active_wp_m"),
            }
            rows.append(row)
            if row["captured_count"] > best_captured:
                best_captured = row["captured_count"]
                best_trace = list(env.trace)
            print(f"  {scene} ep{ep}: {row['captured_count']}/{row['total_waypoints']} crash={crash}")

    env.close()

    crash_rate = sum(1 for r in rows if r["crash"]) / len(rows)
    by_scene: dict[str, list] = {}
    for r in rows:
        by_scene.setdefault(r["scenario"], []).append(r)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episodes": len(rows),
        "crash_rate": crash_rate,
        "scene_means": {
            s: {
                "mean_captured": float(np.mean([r["captured_count"] for r in rs])),
                "crash_rate": sum(1 for r in rs if r["crash"]) / len(rs),
            }
            for s, rs in by_scene.items()
        },
        "rows": rows,
        "pass": crash_rate == 0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if best_trace:
        PLOT_2D.parent.mkdir(parents=True, exist_ok=True)
        x = [r.get("x_m", 0) for r in best_trace]
        y = [r.get("y_m", 0) for r in best_trace]
        z = [r.get("altitude_ft", 0) for r in best_trace]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(x, y)
        ax.set_title("F-16 Nav RL Teacher Baseline (best episode)")
        ax.axis("equal")
        fig.savefig(PLOT_2D, dpi=120)
        plt.close(fig)

        fig = plt.figure(figsize=(10, 8))
        ax3 = fig.add_subplot(111, projection="3d")
        ax3.plot(x, y, z)
        ax3.set_title("F-16 Nav RL Teacher Baseline 3D")
        fig.savefig(PLOT_3D, dpi=120)
        plt.close(fig)

    print("=== F-16 Nav RL Teacher Baseline ===")
    print(f"Crash rate: {crash_rate:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
