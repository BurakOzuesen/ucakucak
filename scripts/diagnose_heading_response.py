"""Heading response and sim-time horizon diagnostics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv, SimplePIDGuidanceAdapter

AIRBORNE = {
    "init_altitude_ft": 3000.0,
    "init_speed_kts": 100.0,
    "init_heading_deg": 0.0,
}
SIM_STEPS_PER_ENV_STEP = 10


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_heading_roll(
    rows: list[dict],
    path: Path,
    title: str,
    command_key: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    times = [row["sim_time_sec"] for row in rows]
    headings = [row.get("heading_deg", row.get("current_heading_deg", 0.0)) for row in rows]
    rolls = [row["roll_deg"] for row in rows]

    if command_key:
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        ax_hdg, ax_roll, ax_cmd = axes
        ax_hdg.plot(times, headings, "-b")
        ax_hdg.set_ylabel("Heading (deg)")
        ax_hdg.set_title(title)
        ax_hdg.grid(True, alpha=0.3)
        ax_roll.plot(times, rolls, "-r")
        ax_roll.set_ylabel("Roll (deg)")
        ax_roll.grid(True, alpha=0.3)
        ax_cmd.plot(times, [row[command_key] for row in rows], "-g")
        ax_cmd.set_ylabel(command_key)
        ax_cmd.set_xlabel("Sim time (sec)")
        ax_cmd.grid(True, alpha=0.3)
    else:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(times, headings, "-b", label="Heading (deg)")
        ax.plot(times, rolls, "-r", label="Roll (deg)")
        ax.set_xlabel("Sim time (sec)")
        ax.set_ylabel("Angle (deg)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_aileron_test(aileron: float, csv_name: str, plot_name: str) -> dict:
    label = "positive" if aileron > 0 else "negative"
    print(f"=== A) Constant Aileron {label} Test ===")

    env = JSBSimGymEnv(
        control_mode="surface",
        max_steps=300,
        sim_steps_per_env_step=SIM_STEPS_PER_ENV_STEP,
        **AIRBORNE,
    )
    action = np.array([aileron, 0.0, 0.0, 0.6], dtype=np.float32)
    rows: list[dict] = []

    try:
        _, info = env.reset()
        rows.append(
            {
                "step": 0,
                "sim_time_sec": info["sim_time_sec"],
                "heading_deg": info["heading_deg"],
                "roll_deg": info["roll_deg"],
                "speed_kts": info["speed_kts"],
                "altitude_ft": info["altitude_ft"],
                "aileron_cmd": aileron,
            }
        )

        for step_idx in range(1, env.max_steps + 1):
            _, _, terminated, truncated, info = env.step(action)
            rows.append(
                {
                    "step": step_idx,
                    "sim_time_sec": info["sim_time_sec"],
                    "heading_deg": info["heading_deg"],
                    "roll_deg": info["roll_deg"],
                    "speed_kts": info["speed_kts"],
                    "altitude_ft": info["altitude_ft"],
                    "aileron_cmd": aileron,
                }
            )
            if step_idx % 25 == 0:
                print(
                    f"[step {step_idx}] t={info['sim_time_sec']:.2f}s "
                    f"hdg={info['heading_deg']:.2f} roll={info['roll_deg']:.2f} "
                    f"spd={info['speed_kts']:.2f} alt={info['altitude_ft']:.1f}"
                )
            if terminated or truncated:
                break
    finally:
        env.close()

    csv_path = OUTPUT_DIR / "logs" / csv_name
    write_csv(csv_path, rows)
    plot_path = OUTPUT_DIR / "plots" / plot_name
    plot_heading_roll(
        rows,
        plot_path,
        f"Constant Aileron {label} — Heading & Roll vs Time",
    )

    first = rows[0]
    last = rows[-1]
    return {
        "label": label,
        "csv_path": csv_path,
        "plot_path": plot_path,
        "total_sim_time_sec": last["sim_time_sec"],
        "heading_delta": last["heading_deg"] - first["heading_deg"],
        "roll_delta": last["roll_deg"] - first["roll_deg"],
        "final_heading": last["heading_deg"],
        "final_roll": last["roll_deg"],
    }


def run_simple_pid_heading_test() -> dict:
    print("=== C) SimplePID Heading Target Test ===")

    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SimplePIDGuidanceAdapter(),
        max_steps=500,
        sim_steps_per_env_step=SIM_STEPS_PER_ENV_STEP,
        **AIRBORNE,
    )
    zero_action = np.zeros(3, dtype=np.float32)
    rows: list[dict] = []

    try:
        _, info = env.reset()
        target_heading = (info["heading_deg"] + 30.0) % 360.0
        env.set_targets(info["altitude_ft"], info["speed_kts"], target_heading)
        print(
            f"[reset] target_heading={target_heading:.2f} "
            f"current_heading={info['heading_deg']:.2f}"
        )

        for step_idx in range(1, env.max_steps + 1):
            _, _, terminated, truncated, info = env.step(zero_action)
            adapter = info["guidance_adapter_info"]
            rows.append(
                {
                    "step": step_idx,
                    "sim_time_sec": info["sim_time_sec"],
                    "target_heading_deg": info["target_heading_deg"],
                    "current_heading_deg": info["current_heading_deg"],
                    "heading_error_deg": info["heading_error_deg"],
                    "roll_deg": info["roll_deg"],
                    "aileron_cmd": adapter["aileron_cmd"],
                    "speed_kts": info["current_speed_kts"],
                    "altitude_ft": info["current_altitude_ft"],
                }
            )
            if step_idx % 25 == 0:
                print(
                    f"[step {step_idx}] t={info['sim_time_sec']:.2f}s "
                    f"target={info['target_heading_deg']:.1f} "
                    f"hdg={info['current_heading_deg']:.2f} "
                    f"err={info['heading_error_deg']:.2f} "
                    f"roll={info['roll_deg']:.2f} ail={adapter['aileron_cmd']:.3f}"
                )
            if terminated or truncated:
                break
    finally:
        env.close()

    csv_path = OUTPUT_DIR / "logs" / "diagnose_simple_pid_heading.csv"
    write_csv(csv_path, rows)
    plot_path = OUTPUT_DIR / "plots" / "diagnose_simple_pid_heading_response.png"
    plot_heading_roll(
        rows,
        plot_path,
        "SimplePID Heading Target (+30 deg) — Response",
        command_key="aileron_cmd",
    )

    last = rows[-1]
    return {
        "csv_path": csv_path,
        "plot_path": plot_path,
        "total_sim_time_sec": last["sim_time_sec"],
        "final_heading_error": last["heading_error_deg"],
        "final_heading": last["current_heading_deg"],
        "final_roll": last["roll_deg"],
        "target_heading": last["target_heading_deg"],
    }


def main() -> int:
    print("=== Heading Response Diagnosis ===")
    print(f"[config] sim_steps_per_env_step={SIM_STEPS_PER_ENV_STEP}")

    pos = run_aileron_test(
        0.5,
        "diagnose_aileron_positive.csv",
        "diagnose_aileron_positive_heading_roll.png",
    )
    neg = run_aileron_test(
        -0.5,
        "diagnose_aileron_negative.csv",
        "diagnose_aileron_negative_heading_roll.png",
    )
    pid = run_simple_pid_heading_test()

    print("\n=== Summary ===")
    print(f"[+aileron] sim_time={pos['total_sim_time_sec']:.2f}s "
          f"heading_delta={pos['heading_delta']:.2f} roll_delta={pos['roll_delta']:.2f}")
    print(f"[-aileron] sim_time={neg['total_sim_time_sec']:.2f}s "
          f"heading_delta={neg['heading_delta']:.2f} roll_delta={neg['roll_delta']:.2f}")
    print(
        f"[SimplePID] sim_time={pid['total_sim_time_sec']:.2f}s "
        f"final_heading_error={pid['final_heading_error']:.2f} "
        f"final_heading={pid['final_heading']:.2f}"
    )
    print("Heading response diagnosis completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
