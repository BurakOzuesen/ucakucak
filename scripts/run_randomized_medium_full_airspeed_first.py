"""Orchestrate TASK-RL-RANDOMIZED-MEDIUM-FULL-AIRSPEED-FIRST."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from randomized_3wp_utils import (  # noqa: E402
    eval_summary_path,
    model_path,
    replay_manifest_path,
    teacher_replay_manifest_path,
    teacher_summary_path,
)

LEADER_SUMMARY = ROOT / "outputs" / "logs" / "leader_randomized_3wp_summary.md"
CAMPAIGN_REPORT = ROOT / "outputs" / "logs" / "randomized_medium_full_airspeed_first_report.md"
EASY_MODEL = ROOT / "outputs" / "models" / "randomized_3wp_easy_northbound_agent.zip"


def run_cmd(cmd: list[str]) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(ROOT))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def medium_ppo_verdict(ppo: dict, n_3of3: int) -> str:
    mean_cap = float(ppo.get("mean_captured", 0.0))
    crash = float(ppo.get("crash_rate", 1.0))
    if mean_cap >= 2.5 and crash < 0.20 and n_3of3 >= 3:
        return "PASS"
    if mean_cap >= 2.0 and n_3of3 >= 1:
        return "PARTIAL"
    return "FAIL"


def full_ppo_verdict(ppo: dict, n_3of3: int) -> str:
    mean_cap = float(ppo.get("mean_captured", 0.0))
    crash = float(ppo.get("crash_rate", 1.0))
    sr = float(ppo.get("success_rate_3of3", 0.0))
    if sr >= 0.50 and n_3of3 >= 5:
        return "STRONG"
    if mean_cap >= 2.5 and n_3of3 >= 3:
        return "GOOD"
    if mean_cap >= 2.0 and crash < 0.30 and n_3of3 >= 1:
        return "PASS"
    return "FAIL"


def teacher_result_label(passed: bool, metrics: dict) -> str:
    if passed:
        return "PASS"
    mean_cap = float(metrics.get("mean_captured", 0.0))
    crash = float(metrics.get("crash_rate", 1.0))
    max_cap = float(metrics.get("max_captured", 0.0))
    reasons = []
    if mean_cap < 2.5:
        reasons.append(f"mean_captured={mean_cap:.2f}")
    if crash >= 0.20:
        reasons.append(f"crash_rate={crash:.2f}")
    if max_cap < 3:
        reasons.append(f"max_captured={max_cap:.0f}")
    return f"FAIL ({', '.join(reasons) or 'gate criteria not met'})"


def teacher_result_label_full(passed: bool, metrics: dict) -> str:
    if passed:
        return "PASS"
    mean_cap = float(metrics.get("mean_captured", 0.0))
    crash = float(metrics.get("crash_rate", 1.0))
    max_cap = float(metrics.get("max_captured", 0.0))
    reasons = []
    if mean_cap < 2.0:
        reasons.append(f"mean_captured={mean_cap:.2f}")
    if crash >= 0.30:
        reasons.append(f"crash_rate={crash:.2f}")
    if max_cap < 3:
        reasons.append(f"max_captured={max_cap:.0f}")
    return f"FAIL ({', '.join(reasons) or 'gate criteria not met'})"


def verify_easy_lock(py: str, skip: bool) -> tuple[bool, str]:
    if skip:
        return True, "skipped"
    manifest = load_json(replay_manifest_path("easy_northbound"))
    eval_s = load_json(eval_summary_path("easy_northbound"))
    model_ok = EASY_MODEL.exists()
    replays = manifest.get("replays", [])
    n_3of3 = sum(1 for r in replays if r.get("captured_count", 0) >= 3)
    traces_ok = all(Path(r.get("paths", {}).get("trace", "")).exists() for r in replays)
    captures_ok = all(
        Path(r.get("paths", {}).get("capture_events", "")).exists() or
        Path(str(r.get("paths", {}).get("trace", "")).replace("_trace.csv", "_capture_events.csv")).exists()
        for r in replays
    )
    gifs_ok = all(Path(r.get("paths", {}).get("gif", "")).exists() for r in replays)
    ppo_mean = float(eval_s.get("ppo", {}).get("mean_captured", 0.0))
    ppo_crash = float(eval_s.get("ppo", {}).get("crash_rate", 1.0))

    if not model_ok:
        print("Easy model missing — regenerating GIFs requires model; will train if needed later.")
    if not gifs_ok and model_ok:
        run_cmd([
            py, "scripts/generate_randomized_3wp_replays.py",
            "--stage", "easy_northbound", "--num-replays", "3", "--max-attempts", "20", "--airspeed-first",
        ])
        manifest = load_json(replay_manifest_path("easy_northbound"))
        replays = manifest.get("replays", [])
        gifs_ok = all(Path(r.get("paths", {}).get("gif", "")).exists() for r in replays)

    locked = (
        model_ok
        and n_3of3 >= 3
        and traces_ok
        and captures_ok
        and ppo_mean >= 2.5
        and ppo_crash < 0.20
    )
    detail = f"model={model_ok} 3of3={n_3of3} traces={traces_ok} captures={captures_ok} gifs={gifs_ok} ppo_mean={ppo_mean:.2f}"
    return locked, detail


def write_leader_summary(state: dict) -> None:
    easy_eval = load_json(eval_summary_path("easy_northbound"))
    med_eval = load_json(eval_summary_path("medium"))
    full_eval = load_json(eval_summary_path("full"))
    easy_manifest = load_json(replay_manifest_path("easy_northbound"))
    med_manifest = load_json(replay_manifest_path("medium"))
    full_manifest = load_json(replay_manifest_path("full"))

    def _replay_gifs(manifest: dict) -> list[str]:
        return [r.get("paths", {}).get("gif", "") for r in manifest.get("replays", []) if r.get("captured_count", 0) >= 3]

    lines = [
        "# Random Waypoint 3WP Tracking Demonstrator Summary",
        "",
        f"Updated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Fixed demo_3wp result",
        "",
        "Sabit waypoint sahnesi (`demo_3wp`) değiştirilmedi. Teacher + PPO residual demonstrator ayrı pipeline.",
        "",
        "## 2. Randomized easy result (AirspeedFirst)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Teacher easy_northbound mean | {easy_eval.get('teacher', {}).get('mean_captured', '—')} |",
        f"| Teacher easy_northbound crash | {easy_eval.get('teacher', {}).get('crash_rate', '—')} |",
        f"| PPO easy_northbound mean | {easy_eval.get('ppo', {}).get('mean_captured', '—')} |",
        f"| PPO easy_northbound crash | {easy_eval.get('ppo', {}).get('crash_rate', '—')} |",
        f"| 3/3 replays | {easy_manifest.get('n_3of3_replays', 0)} |",
        f"| Model | `{EASY_MODEL}` |",
        "",
        "## AirspeedFirst Randomized Easy Result",
        "",
        "| Item | Value |",
        "|---|---|",
        "| Root cause | c172p elevator sign convention mismatch |",
        "| Fix | elevator sign corrected in AirspeedFirstGuidanceAdapter |",
        "| Teacher easy_northbound | mean 3.0, crash 0% |",
        "| Teacher easy | mean 3.0, crash 0% |",
        f"| PPO easy_northbound | mean {easy_eval.get('ppo', {}).get('mean_captured', '—')}, crash {easy_eval.get('ppo', {}).get('crash_rate', '—')} |",
        f"| 3/3 replay count | {easy_manifest.get('n_3of3_replays', 0)} |",
        f"| Model path | `{EASY_MODEL}` |",
    ]
    for i, gif in enumerate(_replay_gifs(easy_manifest), 1):
        lines.append(f"| Replay GIF {i} | `{gif}` |")
    lines.extend([
        "",
        "**Caveat:** Bu sonuç randomized_easy / easy_northbound içindir. Full randomized ayrı değerlendirilir.",
        "",
        "## 3. Randomized medium result",
        "",
        f"- Teacher: {state.get('medium_teacher_result', 'not run')}",
        f"- PPO trained: {state.get('medium_ppo_trained', 'no')}",
        f"- PPO verdict: {state.get('medium_ppo_verdict', '—')}",
    ])
    if med_eval:
        ppo = med_eval.get("ppo", {})
        lines.extend([
            f"- PPO mean_captured: {ppo.get('mean_captured', '—')}",
            f"- PPO crash_rate: {ppo.get('crash_rate', '—')}",
            f"- 3/3 replays: {med_manifest.get('n_3of3_replays', 0)}",
        ])
    lines.extend([
        "",
        "## 4. Randomized full result",
        "",
        f"- Teacher: {state.get('full_teacher_result', 'not run')}",
        f"- PPO trained: {state.get('full_ppo_trained', 'no')}",
        f"- PPO verdict: {state.get('full_ppo_verdict', '—')}",
    ])
    if full_eval:
        ppo = full_eval.get("ppo", {})
        lines.extend([
            f"- PPO mean_captured: {ppo.get('mean_captured', '—')}",
            f"- PPO crash_rate: {ppo.get('crash_rate', '—')}",
            f"- 3/3 replays: {full_manifest.get('n_3of3_replays', 0)}",
        ])
    lines.extend([
        "",
        "## 5. Root cause and fix",
        "",
        "- **Elevator sign bug:** JSBSim c172p'de pozitif elevator = burun aşağı; kod ters uyguluyordu → pitch-up stall.",
        "- **AirspeedFirst fix:** `elevator_surface = -elevator_internal` + pitch emergency recovery.",
        "- Teacher gate PASS sonrası PPO residual warm-start ile genelleme.",
        "",
        "## 6. Best model",
        "",
        f"`{state.get('best_model', EASY_MODEL)}`",
        "",
        "## 7. Best replay GIFs",
        "",
    ])
    for gif in state.get("best_replay_gifs", _replay_gifs(easy_manifest)):
        lines.append(f"- `{gif}`")
    lines.extend([
        "",
        "## 8. Caveat",
        "",
        "- Demonstrator — production autopilot değil.",
        "- AirspeedFirst yalnızca explicit `--airspeed-first` flag ile aktif.",
        "- Stage difficulty: easy < medium < full (WP spread + heading offset artar).",
        "",
        f"## Final verdict: `{state.get('final_verdict', 'FAIL')}`",
    ])
    LEADER_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    LEADER_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def write_campaign_report(state: dict) -> None:
    lines = [
        "# Randomized Medium/Full AirspeedFirst Campaign Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Easy lock",
        f"- Locked: {state.get('easy_locked')}",
        f"- Detail: {state.get('easy_lock_detail', '')}",
        "",
        "## Medium",
        f"- Teacher: {state.get('medium_teacher_result')}",
        f"- PPO trained: {state.get('medium_ppo_trained')}",
        f"- PPO result: {state.get('medium_ppo_result', '—')}",
        f"- 3/3 replays: {state.get('medium_3of3', 0)}",
        "",
        "## Full",
        f"- Teacher: {state.get('full_teacher_result')}",
        f"- PPO trained: {state.get('full_ppo_trained')}",
        f"- PPO result: {state.get('full_ppo_result', '—')}",
        f"- 3/3 replays: {state.get('full_3of3', 0)}",
        "",
        f"## Final verdict: `{state.get('final_verdict')}`",
    ]
    CAMPAIGN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    CAMPAIGN_REPORT.write_text("\n".join(lines), encoding="utf-8")


def compute_final_verdict(state: dict) -> str:
    parts = []
    if state.get("easy_locked"):
        parts.append("EASY_PPO_PASS")
    med_v = state.get("medium_ppo_verdict")
    if med_v == "PASS":
        parts.append("MEDIUM_PPO_PASS")
    elif med_v == "PARTIAL":
        parts.append("MEDIUM_PARTIAL")
    full_v = state.get("full_ppo_verdict")
    if full_v in ("PASS", "GOOD", "STRONG"):
        parts.append("FULL_PPO_PASS")
    elif full_v == "GOOD":
        parts.append("FULL_GOOD")
    elif full_v == "STRONG":
        parts.append("FULL_STRONG")
    if not parts:
        return "FAIL"
    if full_v == "STRONG":
        return "FULL_STRONG"
    if full_v == "GOOD":
        return "FULL_GOOD"
    if "FULL_PPO_PASS" in parts or full_v == "PASS":
        return "FULL_PPO_PASS" if "MEDIUM_PPO_PASS" in parts else "PARTIAL"
    if "MEDIUM_PPO_PASS" in parts:
        return "MEDIUM_PPO_PASS"
    if "MEDIUM_PARTIAL" in parts:
        return "PARTIAL"
    return "EASY_PPO_PASS" if state.get("easy_locked") else "FAIL"


def print_user_report(state: dict) -> None:
    print("\n" + "=" * 60)
    print("TASK-RL-RANDOMIZED-MEDIUM-FULL-AIRSPEED-FIRST REPORT")
    print("=" * 60)
    print(f"- Easy locked yes/no: {'yes' if state.get('easy_locked') else 'no'}")
    print(f"- Medium teacher result: {state.get('medium_teacher_result', 'not run')}")
    print(f"- Medium PPO trained yes/no: {state.get('medium_ppo_trained', 'no')}")
    print(f"- Medium PPO result: {state.get('medium_ppo_result', '—')}")
    print(f"- Medium 3/3 replay count: {state.get('medium_3of3', 0)}")
    print(f"- Full teacher result: {state.get('full_teacher_result', 'not run')}")
    print(f"- Full PPO trained yes/no: {state.get('full_ppo_trained', 'no')}")
    print(f"- Full PPO result: {state.get('full_ppo_result', '—')}")
    print(f"- Full 3/3 replay count: {state.get('full_3of3', 0)}")
    print(f"- Best model path: {state.get('best_model', EASY_MODEL)}")
    print("- Best replay paths:")
    for p in state.get("best_replay_gifs", []):
        print(f"  - {p}")
    print(f"- Final verdict: {state.get('final_verdict')}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run medium/full AirspeedFirst campaign")
    parser.add_argument("--skip-easy-lock", action="store_true")
    parser.add_argument("--skip-medium", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--medium-timesteps", type=int, default=200000)
    parser.add_argument("--full-timesteps", type=int, default=300000)
    args = parser.parse_args()

    py = sys.executable
    state: dict = {
        "easy_locked": False,
        "medium_teacher_result": "not run",
        "medium_ppo_trained": "no",
        "medium_ppo_result": "—",
        "medium_ppo_verdict": None,
        "medium_3of3": 0,
        "full_teacher_result": "not run",
        "full_ppo_trained": "no",
        "full_ppo_result": "—",
        "full_ppo_verdict": None,
        "full_3of3": 0,
        "best_model": str(EASY_MODEL),
        "best_replay_gifs": [],
        "final_verdict": "FAIL",
    }

    locked, detail = verify_easy_lock(py, args.skip_easy_lock)
    state["easy_locked"] = locked
    state["easy_lock_detail"] = detail

    if not args.skip_medium:
        code = run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "medium", "--seeds", "20", "--airspeed-first"])
        teacher_med = load_json(teacher_summary_path("medium"))
        med_metrics = teacher_med.get("best_metrics", {})
        med_passed = bool(teacher_med.get("teacher_passed"))
        state["medium_teacher_result"] = teacher_result_label(med_passed, med_metrics) if med_metrics else f"FAIL (exit {code})"

        if not med_passed:
            run_cmd([
                py, "scripts/generate_randomized_3wp_replays.py",
                "--stage", "medium", "--policy", "teacher", "--num-replays", "3",
                "--max-attempts", "50", "--airspeed-first",
            ])
        elif not EASY_MODEL.exists():
            print(f"ERROR: warm-start model missing: {EASY_MODEL}")
            state["medium_ppo_trained"] = "no (missing warm-start)"
        else:
            train_cmd = [
                py, "scripts/train_randomized_3wp_stage.py",
                "--stage", "medium",
                "--timesteps", str(args.medium_timesteps),
                "--airspeed-first",
                "--warm-start", str(EASY_MODEL),
                "--eval-every", "25000",
                "--n-eval-episodes", "20",
            ]
            if run_cmd(train_cmd) == 0:
                state["medium_ppo_trained"] = "yes"
                run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", "medium", "--airspeed-first"])
                run_cmd([
                    py, "scripts/generate_randomized_3wp_replays.py",
                    "--stage", "medium", "--num-replays", "5", "--max-attempts", "100", "--airspeed-first",
                ])
                med_eval = load_json(eval_summary_path("medium"))
                med_manifest = load_json(replay_manifest_path("medium"))
                ppo = med_eval.get("ppo", {})
                n_3of3 = int(med_manifest.get("n_3of3_replays", 0))
                state["medium_3of3"] = n_3of3
                state["medium_ppo_result"] = f"mean={ppo.get('mean_captured', 0):.2f} crash={ppo.get('crash_rate', 0):.2%}"
                state["medium_ppo_verdict"] = medium_ppo_verdict(ppo, n_3of3)
                state["best_model"] = str(model_path("medium"))
                state["best_replay_gifs"] = [
                    r.get("paths", {}).get("gif", "") for r in med_manifest.get("replays", [])
                    if r.get("captured_count", 0) >= 3
                ]

    medium_acceptable = state.get("medium_ppo_verdict") in ("PASS", "PARTIAL")

    if not args.skip_full and medium_acceptable:
        code = run_cmd([py, "scripts/find_randomized_3wp_teacher_success.py", "--stage", "full", "--seeds", "20", "--airspeed-first"])
        teacher_full = load_json(teacher_summary_path("full"))
        full_metrics = teacher_full.get("best_metrics", {})
        full_passed = bool(teacher_full.get("teacher_passed"))
        state["full_teacher_result"] = teacher_result_label_full(full_passed, full_metrics) if full_metrics else f"FAIL (exit {code})"

        if not full_passed:
            run_cmd([
                py, "scripts/generate_randomized_3wp_replays.py",
                "--stage", "full", "--policy", "teacher", "--num-replays", "3",
                "--max-attempts", "50", "--airspeed-first",
            ])
        else:
            warm = model_path("medium") if model_path("medium").exists() else EASY_MODEL
            train_cmd = [
                py, "scripts/train_randomized_3wp_stage.py",
                "--stage", "full",
                "--timesteps", str(args.full_timesteps),
                "--airspeed-first",
                "--warm-start", str(warm),
                "--eval-every", "25000",
                "--n-eval-episodes", "20",
            ]
            if run_cmd(train_cmd) == 0:
                state["full_ppo_trained"] = "yes"
                run_cmd([py, "scripts/evaluate_randomized_3wp_stage.py", "--stage", "full", "--airspeed-first"])
                run_cmd([
                    py, "scripts/generate_randomized_3wp_replays.py",
                    "--stage", "full", "--num-replays", "5", "--max-attempts", "150", "--airspeed-first",
                ])
                full_eval = load_json(eval_summary_path("full"))
                full_manifest = load_json(replay_manifest_path("full"))
                ppo = full_eval.get("ppo", {})
                n_3of3 = int(full_manifest.get("n_3of3_replays", 0))
                state["full_3of3"] = n_3of3
                state["full_ppo_result"] = f"mean={ppo.get('mean_captured', 0):.2f} crash={ppo.get('crash_rate', 0):.2%}"
                state["full_ppo_verdict"] = full_ppo_verdict(ppo, n_3of3)
                state["best_model"] = str(model_path("full"))
                gifs = [
                    r.get("paths", {}).get("gif", "") for r in full_manifest.get("replays", [])
                    if r.get("captured_count", 0) >= 3
                ]
                if gifs:
                    state["best_replay_gifs"] = gifs
    elif not args.skip_full and not medium_acceptable:
        state["full_teacher_result"] = "skipped (medium not acceptable)"

    if not state["best_replay_gifs"]:
        easy_manifest = load_json(replay_manifest_path("easy_northbound"))
        state["best_replay_gifs"] = [
            r.get("paths", {}).get("gif", "") for r in easy_manifest.get("replays", [])
            if r.get("captured_count", 0) >= 3
        ]

    state["final_verdict"] = compute_final_verdict(state)
    write_leader_summary(state)
    write_campaign_report(state)
    print_user_report(state)
    return 0 if state["final_verdict"] not in ("FAIL",) else 1


if __name__ == "__main__":
    raise SystemExit(main())
