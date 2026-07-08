"""Validate F-16 random nonlinear 3WP mission generator."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from f16_random_3wp_generator import CURRICULUM_PARAMS, generate_random_3wp_mission, validate_mission  # noqa: E402

OUT_JSON = ROOT / "outputs" / "logs" / "f16_random_3wp_generator_summary.json"
OUT_CSV = ROOT / "outputs" / "logs" / "f16_random_3wp_generator_samples.csv"
OUT_PLOT = ROOT / "outputs" / "plots" / "f16_random_3wp_generator_samples.png"
N_SAMPLES = 1000


def main() -> int:
    rows: list[dict] = []
    invalid = 0
    for seed in range(N_SAMPLES):
        try:
            m = generate_random_3wp_mission(seed=seed, curriculum="easy")
            checks = validate_mission(m)
            if not checks["valid"]:
                invalid += 1
            rows.append({
                "seed": seed,
                "path_turn_score": m["path_turn_score"],
                "turn1_deg": m["turn_angles_deg"][0],
                "turn2_deg": m["turn_angles_deg"][1],
                "seg1_m": m["segment_distances_m"][0],
                "seg2_m": m["segment_distances_m"][1],
                "seg3_m": m["segment_distances_m"][2],
                "total_path_m": sum(m["segment_distances_m"]),
                "valid": checks["valid"],
            })
        except RuntimeError:
            invalid += 1

    non_collinear_rate = float(np.mean([r["valid"] for r in rows])) if rows else 0.0
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "samples": N_SAMPLES,
        "valid_count": sum(1 for r in rows if r["valid"]),
        "invalid_count": invalid,
        "non_collinear_rate": non_collinear_rate,
        "segment_distance_min": float(np.min([r["seg1_m"] for r in rows] + [r["seg2_m"] for r in rows] + [r["seg3_m"] for r in rows])) if rows else 0,
        "segment_distance_max": float(np.max([r["seg1_m"] for r in rows] + [r["seg2_m"] for r in rows] + [r["seg3_m"] for r in rows])) if rows else 0,
        "turn_angle_mean": float(np.mean([abs(r["turn1_deg"]) + abs(r["turn2_deg"]) for r in rows])) if rows else 0,
        "path_turn_score_mean": float(np.mean([r["path_turn_score"] for r in rows])) if rows else 0,
        "curriculum_easy_params": CURRICULUM_PARAMS["easy"],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["seed"])
        writer.writeheader()
        writer.writerows(rows[:100])

    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        turns = [abs(r["turn1_deg"]) for r in rows] + [abs(r["turn2_deg"]) for r in rows]
        axes[0].hist(turns, bins=30)
        axes[0].set_title("Turn angle distribution")
        axes[1].scatter([r["path_turn_score"] for r in rows], [r["total_path_m"] for r in rows], alpha=0.4)
        axes[1].set_xlabel("path_turn_score")
        axes[1].set_ylabel("total_path_m")
        fig.suptitle("F-16 Random 3WP Generator Samples")
        fig.tight_layout()
        fig.savefig(OUT_PLOT, dpi=120)
        plt.close(fig)

    print(f"=== F-16 Random 3WP Generator Test ===")
    print(f"Valid rate: {non_collinear_rate:.3f} ({summary['valid_count']}/{N_SAMPLES})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
