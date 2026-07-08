"""Plot best north recovery config trajectories."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import (  # noqa: E402
    config_from_dict,
    plot_trajectory_2d,
    plot_trajectory_3d,
    run_f16_teacher_scene,
)

BEST_JSON = ROOT / "outputs" / "logs" / "f16_north_recovery_best_config.json"
PLOT_DIR = ROOT / "outputs" / "plots"
SCENES = ["long_wp_north", "three_wp_north"]


def main() -> int:
    if not BEST_JSON.exists():
        print(f"Missing {BEST_JSON}")
        return 1

    with BEST_JSON.open(encoding="utf-8") as handle:
        best = json.load(handle)

    totals = best.get("scene_totals", {})
    north_captured = sum(t.get("captured", 0) for t in totals.values())
    if north_captured == 0:
        print("No north improvement — skipping plots")
        return 0

    cfg = config_from_dict(best["config"])
    all_traces: list[dict] = []

    for scene in SCENES:
        res = run_f16_teacher_scene(scene, cfg, init_heading_deg=90.0, collect_trace=True)
        trace = res["trace"]
        all_traces.extend(trace)
        plot_trajectory_2d(
            trace, res["waypoints"],
            PLOT_DIR / f"f16_north_recovery_{scene}_trajectory_2d.png",
            f"North Recovery {scene} ({res['captured_count']}/{res['total_waypoints']})",
        )
        plot_trajectory_3d(
            trace,
            PLOT_DIR / f"f16_north_recovery_{scene}_trajectory_3d.png",
            f"North Recovery {scene} (3D)",
        )
        print(f"  {scene}: {res['captured_count']}/{res['total_waypoints']}")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for scene in SCENES:
        st = [r for r in all_traces if r.get("scenario") == scene]
        if st:
            ts = [r["sim_time_sec"] for r in st]
            axes[0].plot(ts, [r["speed_kts"] for r in st], label=scene)
            axes[1].plot(ts, [r["altitude_ft"] for r in st], label=scene)
    axes[0].set_ylabel("speed_kts")
    axes[1].set_ylabel("altitude_ft")
    axes[0].legend()
    axes[0].set_title("F-16 North Recovery Speed & Altitude")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "f16_north_recovery_speed_altitude.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for scene in SCENES:
        st = [r for r in all_traces if r.get("scenario") == scene]
        if st:
            ax.plot([r["sim_time_sec"] for r in st], [r["pitch_deg"] for r in st], label=f"{scene} pitch")
            ax.plot([r["sim_time_sec"] for r in st], [r["roll_deg"] for r in st], linestyle="--", label=f"{scene} roll")
    ax.legend(fontsize=8)
    ax.set_title("F-16 North Recovery Pitch/Roll")
    fig.savefig(PLOT_DIR / "f16_north_recovery_pitch_roll.png", dpi=120)
    plt.close(fig)

    print("=== F-16 North Recovery Plots ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
