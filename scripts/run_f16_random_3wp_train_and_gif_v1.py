"""Orchestrator for F-16 random nonlinear 3WP train and GIF campaign."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = ROOT / "scripts"
REPORT = ROOT / "outputs" / "logs" / "f16_random_3wp_stage_01_report.md"


def run_step(script: str, extra: list[str] | None = None) -> int:
    cmd = [str(PYTHON), str(SCRIPTS / script)]
    if extra:
        cmd.extend(extra)
    print(f"\n{'='*60}\nRunning {script}\n{'='*60}")
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def recommended_next_step(verdict: str, gate: dict | None) -> str:
    if gate and not gate.get("ppo_training_allowed"):
        return "Tune generator constraints or teacher config; re-run teacher gate."
    if verdict == "F16_RANDOM_3WP_TRAINING_STRONG_PASS":
        return "Extend to medium/full curriculum and longer training."
    if verdict == "F16_RANDOM_3WP_GIF_READY":
        return "Review GIFs; optional medium curriculum eval."
    if "REWARD" in verdict:
        return "Adjust random 3WP reward weights and re-train."
    return "Review report and iterate on mission generator."


def write_report(gate: dict | None, train: dict | None, eval_sum: dict | None, manifest: dict | None, verdict: str) -> None:
    gen = _load(ROOT / "outputs/logs/f16_random_3wp_generator_summary.json")
    diag = _load(ROOT / "outputs/logs/f16_random_3wp_stage_01_reward_action_analysis.json")
    policies = (eval_sum or {}).get("policies", {})

    lines = [
        "# F-16 Random Nonlinear 3WP Stage01",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "- F-16 navigation only",
        "- random nonlinear 3 waypoint tracking",
        "- no BVR / weapons / radar / engagement",
        "- no throttle RL action",
        "",
        "## Mission Generator",
        f"- valid rate: {(gen or {}).get('non_collinear_rate', '—')}",
        f"- path_turn_score mean: {(gen or {}).get('path_turn_score_mean', '—')}",
        "",
        "## Teacher Gate",
        f"- verdict: {(gate or {}).get('verdict', '—')}",
        f"- teacher mean captured: {(gate or {}).get('policies', {}).get('teacher', {}).get('mean_captured_count', '—')}",
        f"- random mean captured: {(gate or {}).get('policies', {}).get('random', {}).get('mean_captured_count', '—')}",
        "",
        "## PPO Training",
        f"- ran: {train is not None}",
        f"- timesteps: {(train or {}).get('total_timesteps', 'skipped')}",
        f"- warm start: {(train or {}).get('warm_start_model_path', '—')}",
        "",
        "## Evaluation",
        "",
    ]
    for name in ["teacher", "random", "warm_start", "ppo_best", "ppo_final"]:
        p = policies.get(name, {})
        if p:
            lines.append(
                f"- **{name}**: mean_cap={p.get('mean_captured_count', 0):.2f}, "
                f"2+={p.get('success_rate_2plus', 0):.2f}, 3/3={p.get('success_rate_3of3', 0):.2f}, "
                f"crash={p.get('crash_rate', 0):.2f}"
            )
    lines.extend([
        "",
        "## GIF Replays",
        f"- best: `outputs/plots/f16_random_3wp_best_replay.gif`",
        f"- typical: `outputs/plots/f16_random_3wp_typical_replay.gif`",
        f"- hard turn: `outputs/plots/f16_random_3wp_hard_turn_replay.gif`",
        f"- diagnostic: {(manifest or {}).get('diagnostic_mode', False)}",
        "",
        "## Verdict",
        f"**{verdict}**",
        "",
        "## Next Step",
        recommended_next_step(verdict, gate),
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def print_final_stdout(gate, train, eval_sum, manifest, verdict: str) -> None:
    policies = (eval_sum or {}).get("policies", {}) if eval_sum else (gate or {}).get("policies", {})
    selected = (eval_sum or {}).get("selected", "—")
    sel_metrics = policies.get(selected, {}) if selected != "—" else {}

    print("\n=== F-16 Random 3WP Campaign Summary ===")
    print(f"- generator validation: {( _load(ROOT / 'outputs/logs/f16_random_3wp_generator_summary.json') or {}).get('non_collinear_rate')}")
    print(f"- teacher gate verdict: {(gate or {}).get('verdict')}")
    print(f"- teacher mean captured: {policies.get('teacher', {}).get('mean_captured_count')}")
    print(f"- random residual mean captured: {policies.get('random', {}).get('mean_captured_count')}")
    print(f"- training run yes/no: {train is not None}")
    print(f"- training timesteps: {(train or {}).get('total_timesteps', 'N/A')}")
    print(f"- warm start model: {(train or {}).get('warm_start_model_path', 'outputs/models/f16_nav_rl_stage_02_selected_agent.zip')}")
    print(f"- PPO best mean captured: {policies.get('ppo_best', {}).get('mean_captured_count', 'N/A')}")
    print(f"- PPO final mean captured: {policies.get('ppo_final', {}).get('mean_captured_count', 'N/A')}")
    print(f"- selected model: {selected}")
    print(f"- selected model path: {(eval_sum or {}).get('selected_model_path', 'outputs/models/f16_random_3wp_stage_01_selected_agent.zip')}")
    print(f"- selected mean captured: {sel_metrics.get('mean_captured_count', policies.get('teacher', {}).get('mean_captured_count'))}")
    print(f"- selected success_rate_2plus: {sel_metrics.get('success_rate_2plus', 'N/A')}")
    print(f"- selected success_rate_3of3: {sel_metrics.get('success_rate_3of3', 'N/A')}")
    print(f"- selected crash_rate: {sel_metrics.get('crash_rate', policies.get('teacher', {}).get('crash_rate'))}")
    print(f"- selected unsafe_rate: {sel_metrics.get('unsafe_rate', policies.get('teacher', {}).get('unsafe_rate'))}")
    print(f"- best GIF path: outputs/plots/f16_random_3wp_best_replay.gif")
    print(f"- typical GIF path: outputs/plots/f16_random_3wp_typical_replay.gif")
    print(f"- hard-turn GIF path: outputs/plots/f16_random_3wp_hard_turn_replay.gif")
    print(f"- replay manifest: outputs/logs/f16_random_3wp_replay_manifest.json")
    print(f"- report path: {REPORT}")
    print(f"- final verdict: {verdict}")
    print(f"- recommended next step: {recommended_next_step(verdict, gate)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    train_extra = []
    if args.timesteps:
        train_extra = ["--timesteps", str(args.timesteps)]

    rc = run_step("test_f16_random_3wp_generator.py")
    if rc != 0:
        return rc

    gate_rc = run_step("evaluate_f16_random_3wp_teacher_gate.py")
    gate = _load(ROOT / "outputs/logs/f16_random_3wp_teacher_gate_summary.json")
    training_allowed = gate and gate.get("ppo_training_allowed", False)

    eval_extra = []
    if args.episodes:
        eval_extra = ["--episodes", str(args.episodes)]

    train = None
    eval_sum = None
    if training_allowed:
        if run_step("train_f16_random_3wp_stage_01_ppo.py", train_extra) != 0:
            return 1
        train = _load(ROOT / "outputs/logs/f16_random_3wp_stage_01_train_summary.json")
        if run_step("evaluate_f16_random_3wp_stage_01.py", eval_extra) != 0:
            return 1
        eval_sum = _load(ROOT / "outputs/logs/f16_random_3wp_stage_01_eval_summary.json")
    else:
        print("Teacher gate FAIL — skipping PPO training; diagnostic GIF mode.")

    if run_step("replay_f16_random_3wp_stage_01_gif.py") != 0:
        return 1
    manifest = _load(ROOT / "outputs/logs/f16_random_3wp_replay_manifest.json")

    if eval_sum:
        verdict = eval_sum.get("verdict", "F16_RANDOM_3WP_GIF_READY")
    elif gate and gate.get("verdict") == "F16_RANDOM_3WP_TEACHER_GATE_FAIL":
        verdict = "F16_RANDOM_3WP_TEACHER_GATE_FAIL"
    else:
        verdict = gate.get("verdict", "F16_RANDOM_3WP_GIF_READY") if gate else "F16_RANDOM_3WP_GIF_READY"

    write_report(gate, train, eval_sum, manifest, verdict)
    print_final_stdout(gate, train, eval_sum, manifest, verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
