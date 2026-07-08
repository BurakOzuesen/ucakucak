"""Task-02C: Energy / propulsion / straight-level flight diagnosis for c172p."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv
from rl_benchmark_env.engine_start import NA, read_rpm, read_thrust, safe_read

READ_PROPERTIES = (
    "propulsion/engine[0]/rpm",
    "propulsion/engine[0]/thrust-lbs",
    "propulsion/engine[0]/power-hp",
    "propulsion/engine[0]/set-running",
    "fcs/throttle-cmd-norm",
    "fcs/throttle-pos-norm",
    "velocities/vc-kts",
    "position/h-sl-ft",
    "aero/alpha-deg",
    "flight-path/gamma-deg",
)

ENGINE_PRIMING_CANDIDATES = (
    ("propulsion/engine[0]/set-running", 1.0),
    ("fcs/mixture-cmd-norm", 1.0),
    ("fcs/propeller-cmd-norm", 1.0),
)

ENV_KWARGS = {
    "control_mode": "surface",
    "init_altitude_ft": 3000.0,
    "init_speed_kts": 100.0,
    "init_heading_deg": 0.0,
    "init_pitch_deg": 0.0,
    "init_roll_deg": 0.0,
    "sim_steps_per_env_step": 10,
    "max_steps": 1200,
    "auto_start_engine": True,
}


@dataclass(frozen=True)
class Scenario:
    name: str
    throttle: float
    elevator: float
    aileron: float = 0.0
    rudder: float = 0.0


SCENARIOS = (
    Scenario("A", throttle=0.0, elevator=0.0),
    Scenario("B", throttle=0.5, elevator=0.0),
    Scenario("C", throttle=0.8, elevator=0.0),
    Scenario("D", throttle=1.0, elevator=0.0),
    Scenario("E", throttle=0.8, elevator=0.05),
    Scenario("F", throttle=0.8, elevator=-0.05),
)

SCENARIO_COLORS = {
    "A": "#1f77b4",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#d62728",
    "E": "#9467bd",
    "F": "#8c564b",
}


def safe_read(fdm: Any, property_name: str) -> float | str:
    try:
        return float(fdm.get_property_value(property_name))
    except Exception:
        return NA


def safe_set(fdm: Any, property_name: str, value: float) -> bool:
    try:
        fdm.set_property_value(property_name, float(value))
        return True
    except Exception:
        return False


def prime_engine(fdm: Any, throttle: float) -> list[str]:
    logs: list[str] = []
    for property_name, value in ENGINE_PRIMING_CANDIDATES:
        ok = safe_set(fdm, property_name, value)
        logs.append(f"{'OK' if ok else 'FAIL'} set {property_name}={value}")
    for candidate in (
        "fcs/throttle-cmd-norm",
        "fcs/throttle-cmd-norm[0]",
        "propulsion/engine[0]/throttle-cmd-norm",
    ):
        if safe_set(fdm, candidate, throttle):
            logs.append(f"OK set {candidate}={throttle}")
            break
    return logs


def discover_readable_properties(fdm: Any) -> dict[str, float | str]:
    return {name: safe_read(fdm, name) for name in READ_PROPERTIES}


def run_scenario(scenario: Scenario) -> tuple[list[dict], list[str], dict[str, float | str]]:
    env = JSBSimGymEnv(**ENV_KWARGS)
    action = np.array(
        [scenario.aileron, scenario.elevator, scenario.rudder, scenario.throttle],
        dtype=np.float32,
    )
    rows: list[dict] = []
    priming_logs: list[str] = ["auto_start_engine=True via JSBSimGymEnv.reset()"]

    try:
        _, info = env.reset()
        assert env.fdm is not None
        if info.get("engine_start"):
            es = info["engine_start"]
            priming_logs.append(
                f"engine_start success={es['success']} rpm_max={es['rpm_max']:.1f} "
                f"thrust_max={es['thrust_max']:.1f}"
            )
        discovery = discover_readable_properties(env.fdm)

        rows.append(
            {
                "step": 0,
                "sim_time_sec": info["sim_time_sec"],
                "altitude_ft": info["altitude_ft"],
                "speed_kts": info["speed_kts"],
                "pitch_deg": info["pitch_deg"],
                "roll_deg": info["roll_deg"],
                "heading_deg": info["heading_deg"],
                "throttle_cmd": scenario.throttle,
                "elevator_cmd": scenario.elevator,
                "engine_rpm": read_rpm(env.fdm),
                "thrust_lbs": read_thrust(env.fdm),
                "power_hp": safe_read(env.fdm, "propulsion/engine[0]/power-hp"),
                "alpha_deg": safe_read(env.fdm, "aero/alpha-deg"),
                "gamma_deg": safe_read(env.fdm, "flight-path/gamma-deg"),
                "throttle_cmd_norm": safe_read(env.fdm, "fcs/throttle-cmd-norm"),
                "throttle_pos_norm": safe_read(env.fdm, "fcs/throttle-pos-norm"),
            }
        )

        for step_idx in range(1, ENV_KWARGS["max_steps"] + 1):
            _, _, terminated, truncated, info = env.step(action)
            assert env.fdm is not None
            rows.append(
                {
                    "step": step_idx,
                    "sim_time_sec": info["sim_time_sec"],
                    "altitude_ft": info["altitude_ft"],
                    "speed_kts": info["speed_kts"],
                    "pitch_deg": info["pitch_deg"],
                    "roll_deg": info["roll_deg"],
                    "heading_deg": info["heading_deg"],
                    "throttle_cmd": scenario.throttle,
                    "elevator_cmd": scenario.elevator,
                    "engine_rpm": read_rpm(env.fdm),
                    "thrust_lbs": read_thrust(env.fdm),
                    "power_hp": safe_read(env.fdm, "propulsion/engine[0]/power-hp"),
                    "alpha_deg": safe_read(env.fdm, "aero/alpha-deg"),
                    "gamma_deg": safe_read(env.fdm, "flight-path/gamma-deg"),
                    "throttle_cmd_norm": safe_read(env.fdm, "fcs/throttle-cmd-norm"),
                    "throttle_pos_norm": safe_read(env.fdm, "fcs/throttle-pos-norm"),
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    return rows, priming_logs, discovery


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def numeric_values(rows: list[dict], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        val = row[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            values.append(float(val))
    return values


def final_or_na(rows: list[dict], key: str) -> float | str:
    if not rows:
        return NA
    val = rows[-1].get(key, NA)
    return val if val != "" else NA


def summarize_scenario(scenario: Scenario, rows: list[dict]) -> dict:
    altitudes = numeric_values(rows, "altitude_ft")
    speeds = numeric_values(rows, "speed_kts")
    pitches = numeric_values(rows, "pitch_deg")
    min_alt = min(altitudes) if altitudes else float("nan")
    min_speed = min(speeds) if speeds else float("nan")
    return {
        "scenario": scenario.name,
        "throttle": scenario.throttle,
        "elevator": scenario.elevator,
        "final_altitude_ft": rows[-1]["altitude_ft"] if rows else NA,
        "min_altitude_ft": min_alt,
        "final_speed_kts": rows[-1]["speed_kts"] if rows else NA,
        "min_speed_kts": min_speed,
        "max_pitch_deg": max(pitches) if pitches else NA,
        "min_pitch_deg": min(pitches) if pitches else NA,
        "rpm_final_or_na": final_or_na(rows, "engine_rpm"),
        "thrust_final_or_na": final_or_na(rows, "thrust_lbs"),
        "sustained_flight_bool": bool(min_alt > 1000 and min_speed > 60),
    }


def plot_comparison(
    all_rows: dict[str, list[dict]],
    value_key: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    has_data = False
    for scenario_name, rows in all_rows.items():
        times = numeric_values(rows, "sim_time_sec")
        values: list[float] = []
        for row in rows:
            val = row[value_key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                values.append(float(val))
            else:
                values.append(float("nan"))
        if times and any(np.isfinite(v) for v in values):
            has_data = True
            ax.plot(
                times,
                values,
                label=f"Scenario {scenario_name}",
                color=SCENARIO_COLORS.get(scenario_name),
                linewidth=1.8,
            )
    ax.set_title(title)
    ax.set_xlabel("Sim time (sec)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if has_data:
        ax.legend(loc="best", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No readable data", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engine(all_rows: dict[str, list[dict]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for scenario_name, rows in all_rows.items():
        times = numeric_values(rows, "sim_time_sec")
        rpm_vals: list[float] = []
        thrust_vals: list[float] = []
        for row in rows:
            rpm = row["engine_rpm"]
            thrust = row["thrust_lbs"]
            rpm_vals.append(float(rpm) if isinstance(rpm, (int, float)) else float("nan"))
            thrust_vals.append(
                float(thrust) if isinstance(thrust, (int, float)) else float("nan")
            )
        color = SCENARIO_COLORS.get(scenario_name)
        if any(np.isfinite(v) for v in rpm_vals):
            axes[0].plot(times, rpm_vals, label=f"Scenario {scenario_name}", color=color)
        if any(np.isfinite(v) for v in thrust_vals):
            axes[1].plot(times, thrust_vals, label=f"Scenario {scenario_name}", color=color)

    axes[0].set_ylabel("Engine RPM")
    axes[0].set_title("Engine RPM and Thrust by Scenario")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].set_ylabel("Thrust (lbs)")
    axes[1].set_xlabel("Sim time (sec)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def assess_diagnosis(summary_rows: list[dict], discovery: dict[str, float | str]) -> dict[str, Any]:
    rpm_readable = discovery.get("propulsion/engine[0]/rpm") != NA
    thrust_readable = discovery.get("propulsion/engine[0]/thrust-lbs") != NA
    throttle_pos_readable = discovery.get("fcs/throttle-pos-norm") != NA

    sustained = [row for row in summary_rows if row["sustained_flight_bool"]]
    speed_by_throttle: list[tuple[float, float]] = []
    for row in summary_rows:
        if row["elevator"] == 0.0 and isinstance(row["final_speed_kts"], (int, float)):
            speed_by_throttle.append((float(row["throttle"]), float(row["final_speed_kts"])))
    speed_by_throttle.sort()

    throttle_effective = False
    if len(speed_by_throttle) >= 2:
        throttle_effective = speed_by_throttle[-1][1] > speed_by_throttle[0][1]

    straight_level_ok = any(
        row["sustained_flight_bool"] and row["elevator"] == 0.0 and row["throttle"] >= 0.5
        for row in summary_rows
    )

    pitch_scenarios = [row for row in summary_rows if row["elevator"] != 0.0]
    neutral_scenarios = [row for row in summary_rows if row["elevator"] == 0.0 and row["throttle"] == 0.8]
    pitch_bleed = False
    if pitch_scenarios and neutral_scenarios:
        neutral_min_speed = min(float(r["min_speed_kts"]) for r in neutral_scenarios)
        pitch_min_speed = min(float(r["min_speed_kts"]) for r in pitch_scenarios)
        pitch_bleed = pitch_min_speed < neutral_min_speed - 5

    if not rpm_readable and not thrust_readable and not throttle_pos_readable:
        root_cause = "A"
    elif not straight_level_ok and not throttle_effective:
        root_cause = "A"
    elif pitch_bleed and straight_level_ok:
        root_cause = "B"
    elif straight_level_ok:
        root_cause = "C"
    else:
        root_cause = "D"

    if straight_level_ok and throttle_effective:
        status = "PASS"
    elif throttle_effective or sustained:
        status = "PARTIAL"
    else:
        status = "FAIL"

    return {
        "rpm_readable": rpm_readable,
        "thrust_readable": thrust_readable,
        "throttle_effective": throttle_effective,
        "straight_level_ok": straight_level_ok,
        "pitch_bleed": pitch_bleed,
        "root_cause": root_cause,
        "status": status,
        "sustained_scenarios": [row["scenario"] for row in sustained],
        "speed_by_throttle": speed_by_throttle,
    }


def main() -> int:
    print("=== Task-02C: Energy / Propulsion / Straight-Level Diagnosis ===")
    print("[config] auto_start_engine=True (magneto+starter via JSBSimGymEnv)")
    all_rows: dict[str, list[dict]] = {}
    summary_rows: list[dict] = []
    discovery: dict[str, float | str] = {}

    for scenario in SCENARIOS:
        print(f"\n--- Scenario {scenario.name}: throttle={scenario.throttle}, elevator={scenario.elevator} ---")
        rows, priming_logs, discovery = run_scenario(scenario)
        all_rows[scenario.name] = rows
        summary = summarize_scenario(scenario, rows)
        summary_rows.append(summary)

        csv_path = OUTPUT_DIR / "logs" / f"energy_propulsion_scenario_{scenario.name}.csv"
        write_csv(csv_path, rows)
        print(f"[output] {csv_path}")
        print(f"[priming] {', '.join(priming_logs)}")
        print(
            f"[metrics] final_speed={summary['final_speed_kts']} min_speed={summary['min_speed_kts']} "
            f"min_alt={summary['min_altitude_ft']} sustained={summary['sustained_flight_bool']}"
        )

    summary_path = OUTPUT_DIR / "logs" / "energy_propulsion_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    plot_comparison(
        all_rows,
        "speed_kts",
        "Speed (kts)",
        "Speed vs Sim Time (All Scenarios)",
        OUTPUT_DIR / "plots" / "energy_propulsion_speed.png",
    )
    plot_comparison(
        all_rows,
        "altitude_ft",
        "Altitude (ft)",
        "Altitude vs Sim Time (All Scenarios)",
        OUTPUT_DIR / "plots" / "energy_propulsion_altitude.png",
    )
    plot_comparison(
        all_rows,
        "pitch_deg",
        "Pitch (deg)",
        "Pitch vs Sim Time (All Scenarios)",
        OUTPUT_DIR / "plots" / "energy_propulsion_pitch.png",
    )
    plot_engine(all_rows, OUTPUT_DIR / "plots" / "energy_propulsion_engine.png")

    diagnosis = assess_diagnosis(summary_rows, discovery)
    root_cause_map = {
        "A": "engine/throttle mapping sorunu",
        "B": "pitch/trim sorunu",
        "C": "guidance controller sorunu",
        "D": "horizon/IC sorunu",
    }

    print("\n=== Property Discovery (post-reset sample) ===")
    for name, value in discovery.items():
        print(f"  {name}: {value}")

    print("\n=== Summary ===")
    for row in summary_rows:
        print(
            f"Scenario {row['scenario']}: throttle={row['throttle']} elevator={row['elevator']} "
            f"min_alt={row['min_altitude_ft']:.1f} min_speed={row['min_speed_kts']:.1f} "
            f"sustained={row['sustained_flight_bool']}"
        )

    print(f"\nThrottle effective on speed: {diagnosis['throttle_effective']}")
    print(f"Sustained flight scenarios: {diagnosis['sustained_scenarios'] or 'none'}")
    print(f"Engine RPM readable: {diagnosis['rpm_readable']}")
    print(f"Thrust readable: {diagnosis['thrust_readable']}")
    print(f"Root cause hypothesis: {diagnosis['root_cause']} — {root_cause_map[diagnosis['root_cause']]}")
    print(f"Overall: {diagnosis['status']}")
    print(f"[output] summary: {summary_path}")
    print("Energy / propulsion diagnosis completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
