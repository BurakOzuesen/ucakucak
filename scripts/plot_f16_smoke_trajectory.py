"""Plot 2D/3D trajectory from F-16 smoke test log."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CSV = ROOT / "outputs" / "logs" / "f16_smoke_test.csv"
PLOT_2D = ROOT / "outputs" / "plots" / "f16_smoke_trajectory_2d.png"
PLOT_3D = ROOT / "outputs" / "plots" / "f16_smoke_trajectory_3d.png"


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    smoke = ROOT / "outputs" / "logs" / "f16_smoke_summary.json"
    if smoke.exists():
        with smoke.open(encoding="utf-8") as handle:
            if json.load(handle).get("verdict") != "F16_SMOKE_PASS":
                print("Smoke not PASS — skipping trajectory plots")
                return 1
    if not SMOKE_CSV.exists():
        print(f"Missing {SMOKE_CSV}")
        return 1

    rows = load_csv(SMOKE_CSV)
    x = [float(r["x_m"]) for r in rows]
    y = [float(r["y_m"]) for r in rows]
    z = [float(r["altitude_ft"]) for r in rows]

    PLOT_2D.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, linewidth=1.5)
    ax.scatter([x[0]], [y[0]], color="green", label="start")
    ax.scatter([x[-1]], [y[-1]], color="red", label="end")
    ax.set_xlabel("x_m (east)")
    ax.set_ylabel("y_m (north)")
    ax.set_title("F-16 Smoke Trajectory (2D)")
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_2D, dpi=120)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 8))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.plot(x, y, z, linewidth=1.5)
    ax3.scatter([x[0]], [y[0]], [z[0]], color="green")
    ax3.scatter([x[-1]], [y[-1]], [z[-1]], color="red")
    ax3.set_xlabel("x_m")
    ax3.set_ylabel("y_m")
    ax3.set_zlabel("altitude_ft")
    ax3.set_title("F-16 Smoke Trajectory (3D)")
    fig.tight_layout()
    fig.savefig(PLOT_3D, dpi=120)
    plt.close(fig)

    print(f"=== F-16 Trajectory Plots ===")
    print(f"2D: {PLOT_2D}")
    print(f"3D: {PLOT_3D}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
