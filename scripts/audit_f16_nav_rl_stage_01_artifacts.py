"""Audit Stage01 artifacts before robustness eval."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_artifact_audit.json"
OUT_MD = ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_robust_artifact_audit.md"

SCENES = ["long_wp_east", "long_wp_north", "three_wp_east", "three_wp_north"]


def _check(path: Path) -> dict:
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    return {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "exists": exists,
        "size_bytes": size,
        "ok": exists and size > 0,
    }


def artifact_paths() -> list[tuple[str, Path]]:
    paths: list[tuple[str, Path]] = [
        ("model_best", ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_best_agent.zip"),
        ("model_final", ROOT / "outputs" / "models" / "f16_nav_rl_stage_01_final_agent.zip"),
        ("eval_summary", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_eval_summary.json"),
        ("report", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_report.md"),
        ("replay_manifest", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_replay_manifest.json"),
        ("training_monitor", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_training_monitor.csv"),
        ("reward_action_analysis", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_reward_action_analysis.json"),
        ("train_summary", ROOT / "outputs" / "logs" / "f16_nav_rl_stage_01_train_summary.json"),
        ("plot_training_reward", ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_training_reward.png"),
        ("plot_eval_captured", ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_eval_captured.png"),
        ("plot_policy_comparison", ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_policy_comparison.png"),
        ("plot_per_scenario", ROOT / "outputs" / "plots" / "f16_nav_rl_stage_01_per_scenario_capture.png"),
    ]
    for scene in SCENES:
        paths.append(
            (f"replay_trace_{scene}", ROOT / "outputs" / "logs" / f"f16_nav_rl_stage_01_replay_trace_{scene}.csv")
        )
        paths.append(
            (f"replay_2d_{scene}", ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_trajectory_2d.png")
        )
        paths.append(
            (f"replay_3d_{scene}", ROOT / "outputs" / "plots" / f"f16_nav_rl_stage_01_replay_{scene}_trajectory_3d.png")
        )
    return paths


def main() -> int:
    items: list[dict] = []
    for name, path in artifact_paths():
        row = _check(path)
        row["name"] = name
        items.append(row)

    all_ok = all(r["ok"] for r in items)
    missing = [r["name"] for r in items if not r["ok"]]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pass": all_ok,
        "total_checked": len(items),
        "missing_count": len(missing),
        "missing": missing,
        "items": items,
        "verdict": "F16_NAV_RL_STAGE_01_ROBUST_ARTIFACT_AUDIT_PASS" if all_ok else "F16_NAV_RL_STAGE_01_ROBUST_ARTIFACT_AUDIT_FAIL",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    md_lines = [
        "# F-16 Nav RL Stage01 Artifact Audit",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        f"**Verdict:** {summary['verdict']}",
        "",
        "| Name | Path | Exists | Size | OK |",
        "|---|---|---:|---:|:---:|",
    ]
    for r in items:
        md_lines.append(
            f"| {r['name']} | `{r['path']}` | {r['exists']} | {r['size_bytes']} | {'PASS' if r['ok'] else 'FAIL'} |"
        )
    if missing:
        md_lines.extend(["", f"Missing/failed: {', '.join(missing)}"])
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"=== F-16 Nav RL Stage01 Artifact Audit ===")
    print(f"Verdict: {summary['verdict']} ({len(items) - len(missing)}/{len(items)} ok)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
