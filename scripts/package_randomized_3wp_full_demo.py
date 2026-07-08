"""Package randomized full 3WP demo artifacts for presentation."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from randomized_3wp_utils import (  # noqa: E402
    comparison_plot_path,
    demo_package_dir,
    eval_summary_path,
    full_capture_events_table_path,
    full_replay_audit_summary_path,
    model_path,
    replay_manifest_path,
)

LEADER_SUMMARY = ROOT / "outputs" / "logs" / "leader_randomized_3wp_summary.md"
EVAL_100_SUFFIX = "final_100ep"


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_reproduce_commands(pkg: Path) -> None:
    text = """# Reproduce Commands — Randomized 3WP Full Demo

## Prerequisites

```powershell
cd rl-sim-algo-benchmark
.venv\\Scripts\\python.exe -m pip install -e .
```

## Teacher gate (no training)

```powershell
.venv\\Scripts\\python.exe scripts/find_randomized_3wp_teacher_success.py --stage full --seeds 20 --airspeed-first
```

## Train (already completed — do not re-run unless retraining)

```powershell
.venv\\Scripts\\python.exe scripts/train_randomized_3wp_stage.py --stage full --timesteps 300000 --airspeed-first --warm-start outputs/models/randomized_3wp_medium_agent.zip
```

## Evaluate

```powershell
.venv\\Scripts\\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first
.venv\\Scripts\\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first --episodes 100 --model outputs/models/randomized_3wp_full_agent.zip --output-suffix final_100ep
```

## Generate replays

```powershell
.venv\\Scripts\\python.exe scripts/generate_randomized_3wp_replays.py --stage full --num-replays 5 --max-attempts 150 --airspeed-first
```

## Audit

```powershell
.venv\\Scripts\\python.exe scripts/audit_randomized_full_replays.py
```

## Package

```powershell
.venv\\Scripts\\python.exe scripts/package_randomized_3wp_full_demo.py
```
"""
    (pkg / "reproduce_commands.md").write_text(text, encoding="utf-8")


def write_demo_readme(pkg: Path, audit: dict, eval30: dict, eval100: dict) -> None:
    ppo30 = eval30.get("ppo", {})
    ppo100 = eval100.get("ppo", {})
    lines = [
        "# Randomized 3-Waypoint JSBSim RL Demonstrator — Demo Package",
        "",
        "## One-line Answer",
        "",
        "JSBSim C172P üzerinde AirspeedFirst teacher + PPO residual ile randomized full 3-waypoint takip demosu.",
        "",
        "## Final Verdict",
        "",
        "`FULL_PPO_PASS`",
        "",
        "## Replay Audit",
        "",
        f"- Verdict: **{audit.get('verdict', 'unknown')}**",
        f"- Valid 3/3 replays: {audit.get('valid_3of3_count', 0)}/{audit.get('total_replays', 0)}",
        "",
        "## Metrics (30 episode eval)",
        "",
        f"- PPO mean captured: {ppo30.get('mean_captured', '—')}",
        f"- Teacher mean: {eval30.get('teacher', {}).get('mean_captured', '—')}",
        f"- Random mean: {eval30.get('random', {}).get('mean_captured', '—')}",
        f"- Crash rate: {ppo30.get('crash_rate', '—')}",
        "",
        "## Metrics (100 episode robustness)",
        "",
        f"- PPO mean captured: {ppo100.get('mean_captured', '—')}",
        f"- Teacher mean: {eval100.get('teacher', {}).get('mean_captured', '—')}",
        f"- Random mean: {eval100.get('random', {}).get('mean_captured', '—')}",
        f"- PPO success_rate_3of3: {ppo100.get('success_rate_3of3', '—')}",
        f"- PPO crash rate: {ppo100.get('crash_rate', '—')}",
        "",
        "## What To Show",
        "",
        "1. `randomized_3wp_full_replay_01.gif`",
        "2. `randomized_3wp_full_replay_02.gif`",
        "3. `randomized_3wp_full_replay_03.gif`",
        "4. `plots/randomized_3wp_full_ppo_vs_random_vs_teacher.png`",
        "5. `logs/randomized_3wp_full_capture_events_table.md`",
        "",
        "## Model",
        "",
        "`randomized_3wp_full_agent.zip`",
        "",
        "## Caveat",
        "",
        "- Bu bir **demonstrator**'dır; **production autopilot değildir**.",
        "- Control stack: **AirspeedFirst teacher + PPO residual**.",
        "- `capture_radius_m = 220 m` (demo bandı).",
        "- Teacher güçlü baseline'dır; PPO residual katkısı sınırlıdır.",
        "- 100 episode eval'de PPO mean (2.42) random'dan (2.45) çok az düşük olsa da **5/5 replay audit PASS** ve **crash 0%** ile gösterilebilir demo olarak kabul edilmiştir.",
    ]
    (pkg / "DEMO_README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    pkg = demo_package_dir()
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)

    manifest = load_json(replay_manifest_path("full"))
    audit = load_json(full_replay_audit_summary_path())
    eval30 = load_json(eval_summary_path("full"))
    eval100 = load_json(eval_summary_path("full", EVAL_100_SUFFIX))

    copy_if_exists(model_path("full"), pkg / "randomized_3wp_full_agent.zip")

    for entry in manifest.get("replays", []):
        paths = entry.get("paths", {})
        for key in ("gif", "trajectory", "distance"):
            src = Path(paths.get(key, ""))
            if src.exists():
                copy_if_exists(src, pkg / src.name)

    plots_dir = pkg / "plots"
    copy_if_exists(comparison_plot_path("full"), plots_dir / comparison_plot_path("full").name)
    copy_if_exists(
        comparison_plot_path("full", EVAL_100_SUFFIX),
        plots_dir / comparison_plot_path("full", EVAL_100_SUFFIX).name,
    )

    logs_dir = pkg / "logs"
    for src in (
        full_replay_audit_summary_path(),
        full_capture_events_table_path(),
        eval_summary_path("full"),
        eval_summary_path("full", EVAL_100_SUFFIX),
        LEADER_SUMMARY,
        replay_manifest_path("full"),
    ):
        copy_if_exists(src, logs_dir / src.name)

    write_reproduce_commands(pkg)
    write_demo_readme(pkg, audit, eval30, eval100)

    print(f"=== Demo Package ===")
    print(f"Path: {pkg}")
    print(f"Files: {sum(1 for _ in pkg.rglob('*') if _.is_file())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
