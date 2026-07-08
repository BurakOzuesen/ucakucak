"""GIF replay generation for F-16 random nonlinear 3WP missions."""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402

from f16_nav_rl_config import DEFAULT_RANDOM_3WP_STAGE01_CONFIG, load_f16_nav_rl_config  # noqa: E402
from f16_random_3wp_eval_utils import run_episode  # noqa: E402
from f16_teacher_core import plot_trajectory_2d, plot_trajectory_3d, write_trace_csv  # noqa: E402
from rl_benchmark_env import F16Random3WPEnv  # noqa: E402

SELECTED_MODEL = ROOT / "outputs" / "models" / "f16_random_3wp_stage_01_selected_agent.zip"
WARM_START = ROOT / "outputs" / "models" / "f16_nav_rl_stage_02_selected_agent.zip"
EVAL_SUMMARY = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_eval_summary.json"
GATE_SUMMARY = ROOT / "outputs" / "logs" / "f16_random_3wp_teacher_gate_summary.json"
MANIFEST = ROOT / "outputs" / "logs" / "f16_random_3wp_replay_manifest.json"
GIF_BEST = ROOT / "outputs" / "plots" / "f16_random_3wp_best_replay.gif"
GIF_TYPICAL = ROOT / "outputs" / "plots" / "f16_random_3wp_typical_replay.gif"
GIF_HARD = ROOT / "outputs" / "plots" / "f16_random_3wp_hard_turn_replay.gif"
FPS = 15
FRAME_STRIDE = 3


def _load_eval_rows(policy: str) -> list[dict]:
    path = ROOT / "outputs" / "logs" / f"f16_random_3wp_stage_01_eval_{policy}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pick_replay_seeds(rows: list[dict]) -> dict[str, dict | None]:
    if not rows:
        return {"best_success": None, "typical": None, "hard_turn": None}
    best_3 = [r for r in rows if int(float(r.get("captured_count", 0))) >= 3]
    best_2 = [r for r in rows if int(float(r.get("captured_count", 0))) >= 2]
    best_success = max(best_3, key=lambda r: float(r.get("path_turn_score", 0)), default=None) if best_3 else None
    typical_pool = best_2 if best_2 else rows
    typical = min(
        typical_pool,
        key=lambda r: (abs(int(float(r.get("captured_count", 0))) - 2), float(r.get("final_distance_m", 1e9))),
        default=None,
    )
    hard_turn = max(rows, key=lambda r: float(r.get("path_turn_score", 0)), default=None)
    return {"best_success": best_success, "typical": typical, "hard_turn": hard_turn}


def render_gif(
    trace: list[dict],
    waypoints: list[tuple[float, float]],
    capture_radius: float,
    out_path: Path,
    title: str,
    overlay: dict[str, Any],
    verdict: str,
) -> None:
    if not trace:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [r.get("x_m", 0) for r in trace]
    ys = [r.get("y_m", 0) for r in trace]
    indices = list(range(0, len(trace), FRAME_STRIDE))
    if indices[-1] != len(trace) - 1:
        indices.append(len(trace) - 1)

    margin = 1500
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.set_xlabel("x_m (east)")
    ax.set_ylabel("y_m (north)")
    ax.set_xlim(min(xs + [w[0] for w in waypoints]) - margin, max(xs + [w[0] for w in waypoints]) + margin)
    ax.set_ylim(min(ys + [w[1] for w in waypoints]) - margin, max(ys + [w[1] for w in waypoints]) + margin)

    for i, (wx, wy) in enumerate(waypoints):
        circ = plt.Circle((wx, wy), capture_radius, fill=False, linestyle="--", color="gray", alpha=0.5)
        ax.add_patch(circ)
        ax.plot(wx, wy, "s", color="orange", markersize=8)
        ax.annotate(f"WP{i+1}", (wx, wy), xytext=(5, 5), textcoords="offset points")

    path_line, = ax.plot([], [], "-b", linewidth=2)
    aircraft, = ax.plot([], [], "^", color="cyan", markersize=12)
    heading_line, = ax.plot([], [], "-r", linewidth=1.5)
    text_box = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9,
                       bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set_title(title)

    def update(frame_i: int):
        i = indices[frame_i]
        row = trace[i]
        path_line.set_data(xs[: i + 1], ys[: i + 1])
        x, y = xs[i], ys[i]
        aircraft.set_data([x], [y])
        hdg = math.radians(row.get("heading_deg", 0))
        heading_line.set_data([x, x + 800 * math.sin(hdg)], [y, y + 800 * math.cos(hdg)])
        turns = overlay.get("turn_angles_deg", [])
        text_box.set_text(
            f"seed={overlay.get('mission_seed')} | step={row.get('step', i)}\n"
            f"captured {row.get('captured_count', 0)}/3 | "
            f"spd={row.get('speed_kts', 0):.0f}kts alt={row.get('altitude_ft', 0):.0f}ft\n"
            f"turns={turns} | verdict={verdict}"
        )
        return path_line, aircraft, heading_line, text_box

    anim = FuncAnimation(fig, update, frames=len(indices), interval=1000 // FPS, blit=False)
    anim.save(str(out_path), writer=PillowWriter(fps=FPS))
    plt.close(fig)


def run_replay_episode(
    cfg: dict,
    model: PPO | None,
    mission_seed: int,
    policy: str,
) -> dict[str, Any]:
    env = F16Random3WPEnv(config_dict=cfg)

    def policy_fn(obs, e):
        if model is None:
            return np.zeros(3, dtype=np.float32)
        action, _ = model.predict(obs, deterministic=True)
        return action

    try:
        row = run_episode(
            env,
            policy_fn,
            seed=mission_seed,
            curriculum="easy",
            mission_seed=mission_seed,
        )
        row["waypoints_tuples"] = [(w["x_m"], w["y_m"]) for w in (row.get("waypoints") or [])]
        row["policy"] = policy
        return row
    finally:
        env.close()


def main() -> int:
    cfg = load_f16_nav_rl_config(DEFAULT_RANDOM_3WP_STAGE01_CONFIG)
    eval_summary = {}
    if EVAL_SUMMARY.exists():
        with EVAL_SUMMARY.open(encoding="utf-8") as handle:
            eval_summary = json.load(handle)

    verdict = eval_summary.get("verdict", "F16_RANDOM_3WP_GIF_READY")
    gate = {}
    if GATE_SUMMARY.exists():
        with GATE_SUMMARY.open(encoding="utf-8") as handle:
            gate = json.load(handle)

    use_ppo = gate.get("ppo_training_allowed", True) and SELECTED_MODEL.exists()
    model_path = SELECTED_MODEL if use_ppo else WARM_START
    policy_label = "ppo_selected" if use_ppo else "teacher_diagnostic"
    model = PPO.load(str(model_path)) if model_path.exists() else None
    if model is None and not use_ppo:
        model = None

    ppo_policy = eval_summary.get("selected", "ppo_best")
    rows = _load_eval_rows(ppo_policy) if use_ppo else _load_eval_rows("teacher")
    picks = pick_replay_seeds(rows)

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": policy_label,
        "model_path": str(model_path) if model_path.exists() else None,
        "diagnostic_mode": not use_ppo,
        "replays": {},
    }

    gif_map = {
        "best_success": GIF_BEST,
        "typical": GIF_TYPICAL,
        "hard_turn": GIF_HARD,
    }

    for label, pick in picks.items():
        if pick is None:
            mission_seed = 100 + {"best_success": 0, "typical": 1, "hard_turn": 2}[label]
        else:
            mission_seed = int(float(pick.get("mission_seed", pick.get("seed", 100))))

        row = run_replay_episode(cfg, model, mission_seed, policy_label)
        trace = row.get("trace", [])
        wps = row.get("waypoints_tuples", [])
        capture_r = float(row.get("capture_radius_m") or 2000)

        trace_path = ROOT / "outputs" / "logs" / f"f16_random_3wp_replay_trace_{label}.csv"
        write_trace_csv(trace_path, trace)

        gif_path = gif_map[label]
        render_gif(
            trace,
            wps,
            capture_r,
            gif_path,
            f"F-16 Random 3WP {label} ({policy_label})",
            {
                "mission_seed": row.get("mission_seed"),
                "turn_angles_deg": row.get("turn_angles_deg"),
            },
            verdict,
        )

        if label == "best_success":
            plot_trajectory_2d(trace, wps, ROOT / "outputs/plots/f16_random_3wp_best_replay_trajectory_2d.png", "Best Replay 2D")
            plot_trajectory_3d(trace, ROOT / "outputs/plots/f16_random_3wp_best_replay_trajectory_3d.png", "Best Replay 3D")

        manifest["replays"][label] = {
            "mission_seed": row.get("mission_seed"),
            "captured_count": row.get("captured_count"),
            "gif": str(gif_path),
            "trace_csv": str(trace_path),
        }
        print(f"  {label}: captured={row.get('captured_count')}/3 -> {gif_path.name}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"=== F-16 Random 3WP GIF Replay ===\nBest GIF: {GIF_BEST}")
    return 0 if GIF_BEST.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
