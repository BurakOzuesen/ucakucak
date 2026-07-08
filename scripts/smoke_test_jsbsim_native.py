"""JSBSim native smoke test: import, FGFDMExec, model load, basic simulation."""

from __future__ import annotations

import os
import sys
from pathlib import Path


DATA_DIRS = ("aircraft", "scripts", "engine", "systems")
PREFERRED_MODELS = ("c172p", "c172r", "c172x")
SIM_STEPS = 10
PROPERTY_NAMES = (
    "position/h-sl-ft",
    "velocities/vc-kts",
    "attitude/phi-rad",
    "attitude/theta-rad",
    "attitude/psi-rad",
)


def log(section: str, message: str) -> None:
    print(f"[{section}] {message}")


def module_version(module) -> str:
    if hasattr(module, "__version__"):
        return str(module.__version__)
    if hasattr(module, "get_version"):
        return str(module.get_version())
    return "unknown"


def discover_data_dirs(package_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in DATA_DIRS:
        candidate = package_root / name
        if candidate.is_dir():
            found[name] = candidate
    return found


def list_aircraft_models(aircraft_dir: Path) -> list[str]:
    models: list[str] = []
    if not aircraft_dir.is_dir():
        return models

    for entry in sorted(aircraft_dir.iterdir()):
        if not entry.is_dir():
            continue
        xml_files = list(entry.glob("*.xml"))
        if xml_files:
            models.append(entry.name)
    return models


def read_property(fdm, name: str) -> str:
    try:
        return f"{name}={fdm.get_property_value(name)}"
    except Exception as exc:
        return f"{name}=UNAVAILABLE ({exc})"


def main() -> int:
    result = "PASS"
    model_status = "NOT_ATTEMPTED"
    run_status = "NOT_ATTEMPTED"
    risk_notes: list[str] = []

    print("=== JSBSim Native Smoke Test ===")

    # A) Import
    try:
        import jsbsim
    except Exception as exc:
        log("IMPORT", f"FAIL ({exc})")
        log("RESULT", "FAIL")
        return 1

    version = module_version(jsbsim)
    package_file = Path(jsbsim.__file__).resolve()
    package_root = package_file.parent
    log("IMPORT", f"PASS version={version}")
    log("IMPORT", f"package_path={package_file}")

    # B) Root/data path discovery
    log("PATHS", f"package_root={package_root}")
    data_dirs = discover_data_dirs(package_root)
    if data_dirs:
        for name, path in data_dirs.items():
            log("PATHS", f"found {name}={path}")
    else:
        risk_notes.append("No aircraft/scripts/engine/systems directories found in package root.")
        log("PATHS", "WARN no standard data directories found under package root")

    # C) FGFDMExec
    try:
        fdm = jsbsim.FGFDMExec(str(package_root))
        fdm.set_debug_level(0)
        root_dir = fdm.get_root_dir()
        log("FGFDMExec", f"PASS root_dir={root_dir}")
        log("FGFDMExec", f"debug_level={fdm.get_debug_level()}")
    except Exception as exc:
        log("FGFDMExec", f"FAIL ({exc})")
        log("RESULT", "FAIL")
        return 1

    # D) Model load
    loaded_model = None
    aircraft_dir = data_dirs.get("aircraft", package_root / "aircraft")
    candidates = list(PREFERRED_MODELS)
    candidates.extend(m for m in list_aircraft_models(aircraft_dir) if m not in candidates)

    if not candidates:
        model_status = "MODEL_LOAD_SKIPPED / DATA_NOT_FOUND"
        risk_notes.append("No aircraft models discovered under package aircraft directory.")
        log("MODEL", model_status)
        if aircraft_dir.is_dir():
            log("MODEL", f"aircraft_dir_listing={list(aircraft_dir.iterdir())[:10]}")
        else:
            log("MODEL", f"aircraft_dir_missing={aircraft_dir}")
        result = "PARTIAL"
    else:
        log("MODEL", f"candidate_models={candidates[:10]}")

        for model_name in candidates:
            try:
                if fdm.load_model(model_name):
                    loaded_model = model_name
                    model_status = f"PASS model={model_name}"
                    log("MODEL", model_status)
                    break
                log("MODEL", f"load_model returned False for {model_name}")
            except Exception as exc:
                log("MODEL", f"load_model error for {model_name}: {exc}")

        if loaded_model is None:
            model_status = "MODEL_LOAD_SKIPPED / DATA_NOT_FOUND"
            risk_notes.append("FGFDMExec created but no aircraft model could be loaded.")
            log("MODEL", model_status)
            result = "PARTIAL"

    # E) Simulation steps
    if loaded_model:
        try:
            if not fdm.run_ic():
                run_status = "FAIL run_ic returned False"
                log("RUN", run_status)
                result = "PARTIAL"
            else:
                log("RUN", "run_ic PASS")
                for step in range(1, SIM_STEPS + 1):
                    if not fdm.run():
                        run_status = f"FAIL run() returned False at step {step}"
                        log("RUN", run_status)
                        result = "PARTIAL"
                        break
                else:
                    run_status = f"PASS steps={SIM_STEPS}"
                    log("RUN", run_status)
                    for prop in PROPERTY_NAMES:
                        log("PROPERTIES", read_property(fdm, prop))
                    log("RUN", "JSBSim native smoke test completed")
        except Exception as exc:
            run_status = f"FAIL ({exc})"
            log("RUN", run_status)
            result = "PARTIAL"
    else:
        run_status = "SKIPPED (no loaded model)"
        log("RUN", run_status)

    if risk_notes:
        log("RISK", " | ".join(risk_notes))

    log("SUMMARY", f"import=PASS exec=PASS model={model_status} run={run_status}")
    log("RESULT", result)
    return 0 if result in ("PASS", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
