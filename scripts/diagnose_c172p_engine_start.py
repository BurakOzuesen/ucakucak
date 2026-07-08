"""Diagnose c172p engine start strategies and propulsion property mapping."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Any, Callable

import jsbsim
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env.engine_start import (
    NA,
    READ_PROPERTIES,
    apply_magneto_start_commands,
    apply_priming,
    auto_start_engine,
    discover_properties,
    is_engine_running,
    read_rpm,
    read_running,
    read_thrust,
    run_internal_steps,
    safe_read,
    safe_set,
    set_first_available,
)

PACKAGE_ROOT = Path(jsbsim.__file__).resolve().parent
AIRCRAFT_DIR = PACKAGE_ROOT / "aircraft" / "c172p"
KEYWORDS = (
    "engine",
    "propulsion",
    "magneto",
    "starter",
    "mixture",
    "throttle",
    "fuel",
    "running",
    "rpm",
    "propeller",
)

IC = {
    "ic/h-sl-ft": 3000.0,
    "ic/vc-kts": 100.0,
    "ic/psi-true-deg": 0.0,
    "ic/theta-deg": 0.0,
    "ic/phi-deg": 0.0,
}


def discover_c172p_files() -> list[Path]:
    files: list[Path] = []
    for pattern in ("**/*",):
        if AIRCRAFT_DIR.exists():
            files.extend(sorted(AIRCRAFT_DIR.glob(pattern)))
    engine_ref = "eng_io320"
    for folder in ("engine", "systems"):
        folder_path = PACKAGE_ROOT / folder
        if folder_path.exists():
            for path in folder_path.glob("**/*"):
                if path.is_file() and (
                    "io320" in path.name.lower() or "prop_75" in path.name.lower()
                ):
                    files.append(path)
    scripts = sorted(PACKAGE_ROOT.glob("scripts/c172*.xml"))
    files.extend(scripts)
    return sorted({path.resolve() for path in files if path.is_file()})


def scan_xml_keywords(path: Path) -> dict[str, list[str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    findings: dict[str, list[str]] = {}
    for keyword in KEYWORDS:
        matches = []
        for idx, line in enumerate(text.splitlines(), start=1):
            if re.search(keyword, line, re.IGNORECASE):
                matches.append(f"L{idx}: {line.strip()[:120]}")
        if matches:
            findings[keyword] = matches[:8]
    return findings


def make_fdm() -> Any:
    fdm = jsbsim.FGFDMExec(str(PACKAGE_ROOT))
    fdm.set_debug_level(0)
    if not fdm.load_model("c172p"):
        raise RuntimeError("Failed to load c172p")
    for property_name, value in IC.items():
        safe_set(fdm, property_name, value)
    if not fdm.run_ic():
        raise RuntimeError("run_ic failed")
    return fdm


def snapshot_row(fdm: Any, step: int, throttle_cmd: float) -> dict:
    return {
        "step": step,
        "sim_time_sec": safe_read(fdm, "simulation/sim-time-sec"),
        "rpm": read_rpm(fdm),
        "thrust_lbs": read_thrust(fdm),
        "power_hp": safe_read(fdm, "propulsion/engine[0]/power-hp"),
        "running": read_running(fdm),
        "throttle_cmd": throttle_cmd,
        "throttle_pos": safe_read(fdm, "fcs/throttle-pos-norm"),
        "mixture_cmd": safe_read(fdm, "fcs/mixture-cmd-norm"),
        "mixture_pos": safe_read(fdm, "fcs/mixture-pos-norm"),
        "speed_kts": safe_read(fdm, "velocities/vc-kts"),
        "altitude_ft": safe_read(fdm, "position/h-sl-ft"),
    }


def summarize_rows(strategy: str, rows: list[dict], notes: str) -> dict:
    rpms = [float(r["rpm"]) for r in rows if isinstance(r["rpm"], (int, float))]
    thrusts = [float(r["thrust_lbs"]) for r in rows if isinstance(r["thrust_lbs"], (int, float))]
    rpm_max = max(rpms) if rpms else 0.0
    thrust_max = max(thrusts) if thrusts else 0.0
    rpm_final = rows[-1]["rpm"] if rows else NA
    thrust_final = rows[-1]["thrust_lbs"] if rows else NA
    running_final = rows[-1]["running"] if rows else NA
    return {
        "strategy": strategy,
        "rpm_max": rpm_max,
        "rpm_final": rpm_final,
        "thrust_max": thrust_max,
        "thrust_final": thrust_final,
        "running_final": running_final,
        "success_bool": bool(rpm_max > 500.0 or thrust_max > 10.0),
        "notes": notes,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_strategy_a() -> tuple[list[dict], str]:
    fdm = make_fdm()
    rows: list[dict] = []
    apply_priming(fdm, throttle=0.8)
    rows.append(snapshot_row(fdm, 0, 0.8))
    for step in range(1, 201):
        safe_set(fdm, "propulsion/engine[0]/set-running", 1.0)
        set_first_available(fdm, ("fcs/throttle-cmd-norm",), 0.8)
        safe_set(fdm, "fcs/mixture-cmd-norm", 1.0)
        fdm.run()
        rows.append(snapshot_row(fdm, step, 0.8))
    return rows, "set-running + throttle/mixture priming only"


def run_strategy_b() -> tuple[list[dict], str]:
    fdm = make_fdm()
    rows: list[dict] = []
    rows.append(snapshot_row(fdm, 0, 0.8))
    for step in range(1, 101):
        safe_set(fdm, "propulsion/engine[0]/set-running", 1.0)
        set_first_available(fdm, ("fcs/throttle-cmd-norm",), 0.8)
        safe_set(fdm, "fcs/mixture-cmd-norm", 1.0)
        fdm.run()
        rows.append(snapshot_row(fdm, step, 0.8))
    return rows, "repeated set-running for 100 internal steps"


def run_strategy_c() -> tuple[list[dict], str]:
    fdm = make_fdm()
    rows: list[dict] = []
    apply_magneto_start_commands(fdm, throttle=0.2, include_electrical=True)
    rows.append(snapshot_row(fdm, 0, 0.2))
    for step in range(1, 401):
        fdm.run()
        rows.append(snapshot_row(fdm, step, 0.2))
        if step == 350:
            safe_set(fdm, "propulsion/starter_cmd", 0.0)
            set_first_available(fdm, ("fcs/throttle-cmd-norm",), 0.8)
    for step in range(401, 501):
        fdm.run()
        rows.append(snapshot_row(fdm, step, 0.8))
    return rows, "magneto_cmd=3 + starter_cmd=1 + throttle ramp 0.2->0.8 (400 starter steps)"


def run_strategy_d() -> tuple[list[dict], str]:
    notes: list[str] = []
    rows: list[dict] = []
    fdm = jsbsim.FGFDMExec(str(PACKAGE_ROOT))
    fdm.set_debug_level(0)
    if not fdm.load_model("c172p"):
        return rows, "load_model failed"

    loaded = False
    for ic_name in ("reset01", "reset00"):
        try:
            if fdm.load_ic(ic_name):
                loaded = True
                notes.append(f"load_ic({ic_name}) OK")
                break
        except Exception as exc:
            notes.append(f"load_ic({ic_name}) FAIL: {exc}")

    if not loaded:
        ic_path = str(AIRCRAFT_DIR / "reset01.xml")
        try:
            if fdm.load_ic("reset01", ic_path):
                loaded = True
                notes.append(f"load_ic(reset01, path) OK")
        except Exception as exc:
            notes.append(f"load_ic(path) FAIL: {exc}")

    if not loaded:
        for property_name, value in IC.items():
            safe_set(fdm, property_name, value)
        notes.append("fallback to manual IC properties")

    if not fdm.run_ic():
        return rows, "; ".join(notes + ["run_ic failed"])

    rows.append(snapshot_row(fdm, 0, 0.0))
    result = auto_start_engine(fdm)
    rows.append(snapshot_row(fdm, 1, 0.8))
    notes.extend(result.notes)
    notes.append(f"post-IC auto_start success={result.success}")
    return rows, "; ".join(notes)


STRATEGIES: dict[str, Callable[[], tuple[list[dict], str]]] = {
    "A": run_strategy_a,
    "B": run_strategy_b,
    "C": run_strategy_c,
    "D": run_strategy_d,
}


def plot_rpm_thrust(all_rows: dict[str, list[dict]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name, rows in all_rows.items():
        times = [float(r["sim_time_sec"]) for r in rows if r["sim_time_sec"] != NA]
        rpms = [float(r["rpm"]) for r in rows if r["rpm"] != NA]
        thrusts = [float(r["thrust_lbs"]) for r in rows if r["thrust_lbs"] != NA]
        if times and rpms:
            axes[0].plot(times, rpms, label=f"Strategy {name}", color=colors.get(name))
        if times and thrusts:
            axes[1].plot(times, thrusts, label=f"Strategy {name}", color=colors.get(name))
    axes[0].set_ylabel("RPM (propeller-rpm)")
    axes[0].set_title("C172P Engine Start Strategies")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_ylabel("Thrust (lbs)")
    axes[1].set_xlabel("Sim time (sec)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    print("=== C172P Engine Start / Propulsion Fix Diagnosis ===")

    print("\n--- Discovered c172p-related files ---")
    files = discover_c172p_files()
    for path in files:
        print(f"  {path.relative_to(PACKAGE_ROOT)}")

    print("\n--- XML keyword scan ---")
    xml_files = [p for p in files if p.suffix.lower() == ".xml"]
    for path in xml_files[:6]:
        print(f"\n[{path.name}]")
        findings = scan_xml_keywords(path)
        for keyword, lines in findings.items():
            print(f"  {keyword}: {len(lines)} hit(s)")
            for line in lines[:2]:
                print(f"    {line}")

    print("\n--- Property discovery (post-IC, pre-start) ---")
    fdm = make_fdm()
    discovery = discover_properties(fdm)
    for name, value in discovery.items():
        if value != NA:
            print(f"  {name}: {value}")

    all_rows: dict[str, list[dict]] = {}
    summaries: list[dict] = []
    for name, runner in STRATEGIES.items():
        print(f"\n--- Strategy {name} ---")
        rows, notes = runner()
        all_rows[name] = rows
        csv_path = OUTPUT_DIR / "logs" / f"engine_start_strategy_{name}.csv"
        write_csv(csv_path, rows)
        summary = summarize_rows(name, rows, notes)
        summaries.append(summary)
        print(f"[output] {csv_path}")
        print(
            f"rpm_max={summary['rpm_max']:.1f} thrust_max={summary['thrust_max']:.1f} "
            f"success={summary['success_bool']} notes={notes[:80]}"
        )

    summary_path = OUTPUT_DIR / "logs" / "engine_start_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    plot_path = OUTPUT_DIR / "plots" / "engine_start_rpm_thrust.png"
    plot_rpm_thrust(all_rows, plot_path)

    successful = [row for row in summaries if row["success_bool"]]
    print("\n=== Summary ===")
    for row in summaries:
        print(
            f"Strategy {row['strategy']}: success={row['success_bool']} "
            f"rpm_max={row['rpm_max']:.1f} thrust_max={row['thrust_max']:.1f}"
        )
    if successful:
        best = max(successful, key=lambda r: (r["thrust_max"], r["rpm_max"]))
        print(f"\nBest successful strategy: {best['strategy']}")
    else:
        print("\nNo strategy met success threshold")
    print(f"[output] summary: {summary_path}")
    print(f"[output] plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
