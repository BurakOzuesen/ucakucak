"""Orchestrate easy→medium→full randomized 3WP campaign."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import check_ppo_stage_gate, check_teacher_gate  # noqa: E402
from randomized_3wp_utils import (  # noqa: E402
    eval_summary_path,
    replay_manifest_path,
    strategy_config_path,
    teacher_summary_path,
)


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run randomized 3WP campaign")
    parser.add_argument("--stages", default="easy,medium,full")
    parser.add_argument("--skip-strategy-search", action="store_true")
    parser.add_argument("--quick-train", action="store_true")
    parser.add_argument("--force-train", action="store_true", help="Train PPO even if teacher gate fails")
    parser.add_argument("--replay-attempts", type=int, default=100)
    args = parser.parse_args()

    py = sys.executable
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    campaign_summary: dict = {"stages": {}, "best_stage": None, "verdict": "FAIL"}

    for stage in stages:
        print(f"\n========== STAGE: {stage} ==========")
        stage_result: dict = {"stage": stage, "status": "started"}

        rc = run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", stage, "--seeds", "20"])
        teacher_summary = load_json(teacher_summary_path(stage))
        teacher_metrics = teacher_summary.get("best_metrics", {})
        teacher_passed = bool(teacher_summary.get("teacher_passed", False))
        stage_result["teacher"] = teacher_metrics
        stage_result["teacher_passed"] = teacher_passed

        if not teacher_passed and not args.skip_strategy_search:
            run_cmd([py, "scripts/search_randomized_3wp_strategy.py", "--stage", stage, "--seeds", "20", "--max-configs", "12"])
            rc = run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", stage, "--seeds", "20"])
            teacher_summary = load_json(teacher_summary_path(stage))
            teacher_passed = bool(teacher_summary.get("teacher_passed", False))
            stage_result["teacher_passed_after_search"] = teacher_passed

        if not teacher_passed:
            stage_result["status"] = "teacher_gate_fail"
            campaign_summary["stages"][stage] = stage_result
            print(f"Teacher gate FAILED for {stage}; skipping PPO train")
            if args.force_train:
                print(f"--force-train: proceeding with best-effort PPO for {stage}")
            else:
                continue

        if not teacher_passed and not args.force_train:
            continue

        train_cmd = [py, "scripts/train_randomized_3wp_stage.py", "--stage", stage]
        if args.force_train:
            train_cmd.append("--force")
        if args.quick_train:
            train_cmd.append("--quick")
        elif stage == "easy":
            train_cmd.extend(["--timesteps", "100000"])
        elif stage == "medium":
            train_cmd.extend(["--timesteps", "300000"])
        else:
            train_cmd.extend(["--timesteps", "500000"])
        run_cmd(train_cmd)

        run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", stage])
        run_cmd([
            py, "scripts/generate_randomized_3wp_replays.py",
            "--stage", stage,
            "--num-replays", "5",
            "--max-attempts", str(args.replay_attempts),
        ])

        eval_summary = load_json(eval_summary_path(stage))
        replay_manifest = load_json(replay_manifest_path(stage))
        ppo = eval_summary.get("ppo", {})
        random = eval_summary.get("random", {})
        n_3of3 = int(replay_manifest.get("n_3of3_replays", 0))
        passed = check_ppo_stage_gate(stage, ppo, random, n_3of3)
        stage_result["ppo"] = ppo
        stage_result["n_3of3_replays"] = n_3of3
        stage_result["verdict"] = eval_summary.get("verdict", "FAIL")
        stage_result["ppo_gate_passed"] = passed
        stage_result["status"] = "completed"
        campaign_summary["stages"][stage] = stage_result

        if ppo.get("mean_captured", 0.0) >= 2.0:
            campaign_summary["best_stage"] = stage
        if stage_result["verdict"] in ("PASS", "STRONG PASS", "PARTIAL"):
            campaign_summary["verdict"] = stage_result["verdict"]

        if stage != stages[-1] and not passed:
            print(f"PPO stage gate not met for {stage}; stopping campaign progression")
            break

    out = ROOT / "outputs" / "logs" / "randomized_3wp_campaign_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(campaign_summary, handle, indent=2)

    print("\n=== Campaign Complete ===")
    print(f"Verdict: {campaign_summary['verdict']}")
    print(f"Summary: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
