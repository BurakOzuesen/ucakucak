"""Inventory JSBSim F-16 model files and control properties."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from f16_utils import (  # noqa: E402
    F16IC,
    find_f16_candidates,
    inventory_control_properties,
    jsbsim_package_root,
    load_f16,
    create_fdm,
    set_initial_condition,
)

OUT_MD = ROOT / "outputs" / "logs" / "f16_model_inventory.md"
OUT_JSON = ROOT / "outputs" / "logs" / "f16_model_inventory.json"


def main() -> int:
    package_root = jsbsim_package_root()
    candidates = find_f16_candidates(package_root)
    available = len(candidates) > 0
    verdict = "F16_MODEL_FOUND" if available else "F16_MODEL_NOT_FOUND"

    engine_files: list[str] = []
    system_files: list[str] = []
    script_files: list[str] = []
    for pattern_dir, patterns in (
        (package_root / "engine", ("F100", "f100", "f16")),
        (package_root / "systems", ("f16", "F16")),
        (package_root / "scripts", ("f16", "F16")),
    ):
        if pattern_dir.is_dir():
            for p in pattern_dir.rglob("*"):
                if p.is_file() and any(x.lower() in p.name.lower() for x in patterns):
                    rel = str(p.relative_to(package_root))
                    if "engine" in rel:
                        engine_files.append(rel)
                    elif "scripts" in rel:
                        script_files.append(rel)
                    else:
                        system_files.append(rel)

    primary = candidates[0] if candidates else {}
    controls = {}
    if available and primary.get("path"):
        controls = inventory_control_properties(package_root, Path(primary["path"]))

    load_ok = False
    if available:
        fdm = create_fdm()
        load_ok = load_f16(fdm, primary.get("load_model_name", "f16"))
        if load_ok:
            set_initial_condition(fdm, F16IC())

    summary = {
        "verdict": verdict,
        "f16_model_available": available,
        "candidate_model_names": [c["directory"] for c in candidates],
        "package_root": str(package_root),
        "aircraft_path": primary.get("path"),
        "load_model_candidate": primary.get("load_model_name"),
        "load_model_ok": load_ok,
        "primary_xml": primary.get("primary_xml"),
        "engine_files": sorted(set(engine_files))[:20],
        "system_files": sorted(set(system_files))[:20],
        "script_files": sorted(set(script_files))[:20],
        "control_properties": controls,
        "recommended_initial_condition": {
            "altitude_ft": 15000,
            "speed_kts": 350,
            "heading_deg": 90,
            "note": "Probed stable in smoke pre-check; 10000/300 and 20000/400 also viable",
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    lines = [
        "# F-16 JSBSim Model Inventory",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        f"## Verdict: `{verdict}`",
        "",
        f"- F-16 model available: **{available}**",
        f"- JSBSim package root: `{package_root}`",
        f"- Load model candidate: `{summary.get('load_model_candidate')}`",
        f"- Load model OK: **{load_ok}**",
        "",
        "## Candidate Models",
        "",
    ]
    for c in candidates:
        lines.append(f"- `{c['directory']}` — {c['primary_xml']}")
    lines.extend([
        "",
        "## Engine / System / Script Files",
        "",
        "### Engine",
    ])
    for f in summary["engine_files"]:
        lines.append(f"- `{f}`")
    lines.extend(["", "### Systems"])
    for f in summary["system_files"]:
        lines.append(f"- `{f}`")
    lines.extend(["", "### Scripts"])
    for f in summary["script_files"]:
        lines.append(f"- `{f}`")
    lines.extend([
        "",
        "## Control Properties",
        "",
        "| Property | Readable |",
        "|---|---|",
    ])
    for prop in controls.get("cmd", []):
        lines.append(f"| `{prop}` | yes |")
    lines.extend([
        "",
        "## Propulsion Properties",
        "",
    ])
    for prop in controls.get("propulsion", []):
        val = controls.get("readable", {}).get(prop, "—")
        lines.append(f"- `{prop}` = {val}")
    lines.extend([
        "",
        "## Recommended Initial Condition",
        "",
        "- altitude: 15000 ft",
        "- speed: 350 kts",
        "- heading: 90 deg",
    ])
    if not available:
        lines.extend([
            "",
            "## Next Steps",
            "",
            "F-16 model not found — do not run smoke tests. Check JSBSim install / aircraft data path.",
        ])

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"=== F-16 Model Inventory ===")
    print(f"Verdict: {verdict}")
    print(f"Available: {available}")
    print(f"Inventory: {OUT_MD}")
    return 0 if available else 1


if __name__ == "__main__":
    raise SystemExit(main())
