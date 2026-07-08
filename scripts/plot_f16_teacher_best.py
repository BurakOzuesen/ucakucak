"""Replay best F-16 teacher config and generate plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_teacher_core import (  # noqa: E402
    SCENE_TEMPLATES,
    config_from_dict,
    plot_trajectory_2d,
    plot_trajectory_3d,
    run_f16_teacher_scene,
)

BEST_JSON = ROOT / "outputs" / "logs" / "f16_teacher_best_config.json"
PLOT_DIR = ROOT / "outputs" / "plots"


def main() -> int:
    if not BEST_JSON.exists():
        print(f"Missing {BEST_JSON} — run sweep first")
        return 1

    with BEST_JSON.open(encoding="utf-8") as handle:
        best = json.load(handle)
    cfg = config_from_dict(best["config"])
    all_traces: list[dict] = []

    for scene in SCENE_TEMPLATES:
        res = run_f16_teacher_scene(scene, cfg, collect_trace=True)
        trace = res["trace"]
        all_traces.extend(trace)
        plot_trajectory_2d(
            trace, res["waypoints"],
            PLOT_DIR / f"f16_teacher_best_{scene}_trajectory_2d.png",
            f"F-16 Best {scene} (2D) — {res['captured_count']}/{res['total_waypoints']}",
        )
        plot_trajectory_3d(
            trace,
            PLOT_DIR / f"f16_teacher_best_{scene}_trajectory_3d.png",
            f"F-16 Best {scene} (3D)",
        )
        print(f"  {scene}: {res['captured_count']}/{res['total_waypoints']} captured")

    t = [r["sim_time_sec"] for r in all_traces]
    fig, ax1 = plt.subplots(figsize=(12, 5))
    for scene in SCENE_TEMPLATES:
        st = [r for r in all_traces if r.get("scenario") == scene]
        if st:
            ax1.plot([r["sim_time_sec"] for r in st], [r["speed_kts"] for r in st], label=scene)
    ax1.set_ylabel("speed_kts")
    ax1.legend()
    ax1.set_title("F-16 Best Config: Speed")
    fig.savefig(PLOT_DIR / "f16_teacher_best_speed_altitude.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for scene in SCENE_TEMPLATES:
        st = [r for r in all_traces if r.get("scenario") == scene]
        if st:
            ts = [r["sim_time_sec"] for r in st]
            axes[0].plot(ts, [r["speed_kts"] for r in st], label=scene)
            axes[1].plot(ts, [r["altitude_ft"] for r in st], label=scene)
    axes[0].set_ylabel("speed_kts")
    axes[1].set_ylabel("altitude_ft")
    axes[1].set_xlabel("sim_time_sec")
    axes[0].legend()
    axes[0].set_title("F-16 Best Config: Speed & Altitude")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "f16_teacher_best_speed_altitude.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for scene in SCENE_TEMPLATES:
        st = [r for r in all_traces if r.get("scenario") == scene]
        if st:
            ax.plot([r["sim_time_sec"] for r in st], [r["pitch_deg"] for r in st], label=f"{scene} pitch")
            ax.plot([r["sim_time_sec"] for r in st], [r["roll_deg"] for r in st], linestyle="--", label=f"{scene} roll")
    ax.legend(fontsize=7)
    ax.set_title("F-16 Best Config: Pitch/Roll")
    fig.savefig(PLOT_DIR / "f16_teacher_best_pitch_roll.png", dpi=120)
    plt.close(fig)

    print("=== F-16 Teacher Best Plots ===")
    print(f"Config: {best['config']}")
    print(f"Verdict: {best.get('verdict', 'n/a')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
