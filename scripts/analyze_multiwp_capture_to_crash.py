"""Forensic analysis: WP1 capture to crash (TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
LOGS = OUTPUT_DIR / "logs"
PLOTS = OUTPUT_DIR / "plots"

TRACE_GLOBS = [
    "teacher_guidance_trace_three_wp_north_*.csv",
    "teacher_guidance_trace_three_wp_east_*.csv",
    "teacher_guidance_trace_randomized_easy_x_current_*.csv",
    "teacher_guidance_trace_randomized_easy_y_northbound_*.csv",
]

ANALYSIS_CSV = LOGS / "multiwp_capture_to_crash_analysis.csv"
SUMMARY_JSON = LOGS / "multiwp_capture_to_crash_summary.json"

PRE_STEPS = 200
POST_STEPS = 500


def load_trace(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def scene_from_path(path: Path) -> str:
    name = path.stem.replace("teacher_guidance_trace_", "")
    parts = name.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else name


def find_wp1_capture_step(rows: list[dict[str, Any]]) -> int | None:
    for i, row in enumerate(rows):
        cap = int(float(row.get("captured_count", 0)))
        if cap >= 1:
            return int(row["step"])
    for i, row in enumerate(rows):
        dist = float(row.get("distance_to_wp", 9999))
        if dist < 220.0 and i > 0:
            prev = float(rows[i - 1].get("distance_to_wp", 9999))
            if prev >= 220.0:
                return int(row["step"])
    return None


def find_crash_step(rows: list[dict[str, Any]], after_step: int) -> int | None:
    for row in rows:
        step = int(row["step"])
        if step < after_step:
            continue
        if int(float(row.get("unsafe", 0))) == 1:
            return step
        reason = row.get("terminated_reason", "")
        if reason in ("unsafe", "nan_abort"):
            return step
    return None


def row_at_step(rows: list[dict[str, Any]], step: int) -> dict[str, Any] | None:
    for row in rows:
        if int(row["step"]) == step:
            return row
    return None


def classify_crash(row: dict[str, Any], post_rows: list[dict[str, Any]]) -> str:
    speed = float(row.get("speed_kts", 0))
    alt = float(row.get("altitude_ft", 0))
    roll = abs(float(row.get("roll_deg", 0)))
    pitch = abs(float(row.get("pitch_deg", 0)))
    if speed < 35:
        return "low_speed"
    if alt < 800:
        return "low_altitude"
    if roll > 60:
        return "excessive_roll"
    if pitch > 25:
        return "pitch_dive_climb"
    for pr in post_rows[:5]:
        delta = abs(float(pr.get("commanded_heading_delta_deg", 0)))
        if delta > 15:
            return "heading_command_jump"
    return "unknown"


def capture_stable(row: dict[str, Any]) -> dict[str, bool]:
    return {
        "speed_ok": float(row.get("speed_kts", 0)) > 60,
        "altitude_ok": float(row.get("altitude_ft", 0)) > 1000,
        "roll_ok": abs(float(row.get("roll_deg", 0))) < 45,
        "pitch_ok": abs(float(row.get("pitch_deg", 0))) < 20,
    }


def analyze_episode(path: Path) -> dict[str, Any] | None:
    rows = load_trace(path)
    if not rows:
        return None
    cap_step = find_wp1_capture_step(rows)
    if cap_step is None:
        return None
    cap_row = row_at_step(rows, cap_step) or rows[0]
    crash_step = find_crash_step(rows, cap_step)
    crash_row = row_at_step(rows, crash_step) if crash_step else None
    post = [r for r in rows if cap_step < int(r["step"]) <= cap_step + 10]
    post500 = [r for r in rows if cap_step <= int(r["step"]) <= cap_step + POST_STEPS]
    stab = capture_stable(cap_row)
    bearing_jumps = [
        abs(float(r.get("target_bearing_deg", 0)) - float(cap_row.get("target_bearing_deg", 0)))
        for r in post
    ]
    cmd_jumps = [abs(float(r.get("commanded_heading_delta_deg", 0))) for r in post]
    crash_cause = "none"
    if crash_row:
        crash_cause = classify_crash(crash_row, post500)
    return {
        "trace_file": str(path.name),
        "scene": scene_from_path(path),
        "seed": path.stem.rsplit("_", 1)[-1],
        "wp1_capture_step": cap_step,
        "crash_step": crash_step or -1,
        "steps_after_capture_to_crash": (crash_step - cap_step) if crash_step else -1,
        "capture_speed_kts": float(cap_row.get("speed_kts", 0)),
        "capture_altitude_ft": float(cap_row.get("altitude_ft", 0)),
        "capture_roll_deg": float(cap_row.get("roll_deg", 0)),
        "capture_pitch_deg": float(cap_row.get("pitch_deg", 0)),
        "capture_stable_all": all(stab.values()),
        "capture_speed_ok": stab["speed_ok"],
        "capture_altitude_ok": stab["altitude_ok"],
        "capture_roll_ok": stab["roll_ok"],
        "capture_pitch_ok": stab["pitch_ok"],
        "max_target_bearing_jump_10step": float(max(bearing_jumps)) if bearing_jumps else 0.0,
        "mean_target_bearing_jump_10step": float(np.mean(bearing_jumps)) if bearing_jumps else 0.0,
        "max_commanded_heading_jump_10step": float(max(cmd_jumps)) if cmd_jumps else 0.0,
        "mean_commanded_heading_jump_10step": float(np.mean(cmd_jumps)) if cmd_jumps else 0.0,
        "crash_cause": crash_cause,
        "crashed": int(crash_step is not None),
    }


def aligned_series(rows: list[dict[str, Any]], cap_step: int, field: str, window: tuple[int, int]) -> tuple[list[int], list[float]]:
    lo, hi = window
    rel_steps: list[int] = []
    values: list[float] = []
    for row in rows:
        step = int(row["step"])
        rel = step - cap_step
        if lo <= rel <= hi:
            rel_steps.append(rel)
            values.append(float(row.get(field, 0)))
    return rel_steps, values


def plot_overlays(episodes: list[tuple[list[dict[str, Any]], int]], out_path: Path, field: str, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for rows, cap_step in episodes:
        rel, vals = aligned_series(rows, cap_step, field, (-PRE_STEPS, POST_STEPS))
        if rel:
            ax.plot(rel, vals, alpha=0.4, linewidth=1)
    ax.axvline(0, color="red", linestyle="--", label="WP1 capture")
    ax.set_title(title)
    ax.set_xlabel("Steps relative to WP1 capture")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_commands(episodes: list[tuple[list[dict[str, Any]], int]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    fields = [("aileron_cmd", "Aileron"), ("elevator_cmd", "Elevator"), ("throttle_cmd", "Throttle")]
    for ax, (field, label) in zip(axes, fields):
        for rows, cap_step in episodes:
            rel, vals = aligned_series(rows, cap_step, field, (-PRE_STEPS, POST_STEPS))
            if rel:
                ax.plot(rel, vals, alpha=0.35, linewidth=1)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Steps relative to WP1 capture")
    fig.suptitle("Control commands around WP1 capture")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze WP1 capture to crash from traces")
    parser.add_argument("--capture-radius", type=float, default=220.0)
    args = parser.parse_args()

    trace_paths: list[Path] = []
    for pattern in TRACE_GLOBS:
        trace_paths.extend(sorted(LOGS.glob(pattern)))
    if not trace_paths:
        print("No trace files found.")
        return 1

    results: list[dict[str, Any]] = []
    plot_data: list[tuple[list[dict[str, Any]], int]] = []
    for path in trace_paths:
        ep = analyze_episode(path)
        if ep is None:
            continue
        results.append(ep)
        rows = load_trace(path)
        plot_data.append((rows, ep["wp1_capture_step"]))

    if not results:
        print("No analyzable episodes.")
        return 1

    ANALYSIS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ANALYSIS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    n = len(results)
    stable_rate = float(np.mean([r["capture_stable_all"] for r in results]))
    crash_rate = float(np.mean([r["crashed"] for r in results]))
    cause_counts = Counter(r["crash_cause"] for r in results if r["crashed"])
    bearing_jump_rate = float(np.mean([r["max_target_bearing_jump_10step"] > 30 for r in results]))
    cmd_jump_rate = float(np.mean([r["max_commanded_heading_jump_10step"] > 15 for r in results]))

    summary = {
        "episodes_analyzed": n,
        "wp1_capture_stable_at_capture": {
            "all_criteria_met_rate": stable_rate,
            "speed_gt_60_rate": float(np.mean([r["capture_speed_ok"] for r in results])),
            "altitude_gt_1000_rate": float(np.mean([r["capture_altitude_ok"] for r in results])),
            "roll_lt_45_rate": float(np.mean([r["capture_roll_ok"] for r in results])),
            "pitch_lt_20_rate": float(np.mean([r["capture_pitch_ok"] for r in results])),
        },
        "post_capture_bearing_jump_gt_30deg_rate": bearing_jump_rate,
        "post_capture_commanded_heading_jump_gt_15deg_rate": cmd_jump_rate,
        "crash_rate_after_wp1": crash_rate,
        "mean_steps_capture_to_crash": float(
            np.mean([r["steps_after_capture_to_crash"] for r in results if r["crashed"]])
        ) if any(r["crashed"] for r in results) else -1,
        "crash_cause_distribution": dict(cause_counts),
        "primary_crash_cause": cause_counts.most_common(1)[0][0] if cause_counts else "none",
        "answers": {
            "wp1_stable_at_capture": stable_rate >= 0.5,
            "bearing_jump_after_capture": bearing_jump_rate >= 0.3,
            "commanded_heading_jump_after_capture": cmd_jump_rate >= 0.3,
        },
    }
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_overlays(plot_data, PLOTS / "multiwp_capture_to_crash_altitude.png", "altitude_ft", "Altitude around WP1 capture", "Altitude (ft)")
    plot_overlays(plot_data, PLOTS / "multiwp_capture_to_crash_speed.png", "speed_kts", "Speed around WP1 capture", "Speed (kts)")
    plot_overlays(plot_data, PLOTS / "multiwp_capture_to_crash_roll.png", "roll_deg", "Roll around WP1 capture", "Roll (deg)")
    plot_overlays(plot_data, PLOTS / "multiwp_capture_to_crash_heading_error.png", "heading_error_deg", "Heading error around WP1 capture", "Heading error (deg)")
    plot_commands(plot_data, PLOTS / "multiwp_capture_to_crash_commands.png")

    print(f"Analyzed {n} episodes -> {ANALYSIS_CSV}")
    print(f"Primary crash cause: {summary['primary_crash_cause']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
