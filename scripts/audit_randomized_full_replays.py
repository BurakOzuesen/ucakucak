"""Audit full-stage randomized 3WP replay artifacts (TASK-RL-RANDOMIZED-FULL-FINAL-AUDIT)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from demo_env_utils import (  # noqa: E402
    load_stage_strategy_config,
    make_randomized_stage_env,
    run_demo_episode,
)
from randomized_3wp_utils import (  # noqa: E402
    full_capture_events_table_path,
    full_replay_audit_csv_path,
    full_replay_audit_summary_path,
    model_path,
    replay_manifest_path,
    strategy_config_path,
)

CAPTURE_RADIUS_M = 220.0
MIN_SPEED_KTS = 60.0
MIN_ALTITUDE_FT = 800.0
PATH_LENGTH_MIN_M = 500.0
PATH_LENGTH_MAX_M = 15000.0


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def wp_vector_from_trace(trace_rows: list[dict[str, str]]) -> tuple[float, ...]:
    if not trace_rows:
        return ()
    row = trace_rows[0]
    return tuple(float(row[k]) for k in ("wp1_x_m", "wp1_y_m", "wp2_x_m", "wp2_y_m", "wp3_x_m", "wp3_y_m"))


def check_artifacts(paths: dict[str, str]) -> bool:
    keys = ("gif", "trajectory", "distance", "trace", "capture_events")
    return all(Path(paths.get(k, "")).exists() for k in keys)


def check_capture_events(events: list[dict[str, str]], trace_rows: list[dict[str, str]]) -> dict[str, Any]:
    ok = True
    reasons: list[str] = []
    if len(events) != 3:
        ok = False
        reasons.append(f"capture_event_count={len(events)}")
    wp_indices = [int(e["waypoint_index"]) for e in events] if events else []
    if wp_indices != [0, 1, 2]:
        ok = False
        reasons.append(f"wp_order={wp_indices}")
    steps = [int(e["step"]) for e in events] if events else []
    if steps != sorted(steps):
        ok = False
        reasons.append("capture_steps_not_monotonic")
    for e in events:
        radius = float(e.get("capture_radius_m", 0))
        dist = float(e.get("distance_to_waypoint_m", 9999))
        if radius != CAPTURE_RADIUS_M:
            ok = False
            reasons.append(f"radius={radius}")
        if dist > CAPTURE_RADIUS_M:
            ok = False
            reasons.append(f"dist_over_radius={dist:.1f}")
        if str(e.get("captured_bool", "")).lower() not in ("true", "1"):
            ok = False
            reasons.append("captured_bool_false")
    final_cap = int(float(trace_rows[-1]["captured_count"])) if trace_rows else 0
    if final_cap != 3:
        ok = False
        reasons.append(f"final_captured_count={final_cap}")
    return {"capture_valid": ok, "capture_reasons": ";".join(reasons) if reasons else ""}


def check_wp_chain(trace_rows: list[dict[str, str]]) -> bool:
    capture_steps = [int(r["step"]) for r in trace_rows if int(r.get("capture_event", 0)) == 1]
    if len(capture_steps) < 3:
        return False
    indices_at_capture = []
    for r in trace_rows:
        if int(r.get("capture_event", 0)) == 1:
            indices_at_capture.append(int(r["active_waypoint_index"]))
    return indices_at_capture == sorted(indices_at_capture) and len(indices_at_capture) >= 3


def verify_replay(
    seed: int,
    curriculum,
    learnability,
    reward,
    action,
    model: PPO,
) -> dict[str, Any]:
    env = make_randomized_stage_env(
        "full",
        mode="residual",
        curriculum=curriculum,
        learnability=learnability,
        reward_strategy=reward,
        action_strategy=action,
        airspeed_first=learnability.airspeed_first_guidance,
    )
    try:
        result = run_demo_episode(env, seed, model=model, policy="residual", episode_index=0)
    finally:
        env.close()
    crash_ok = result["unsafe_termination"] == 0
    term_ok = result.get("terminated_reason") in ("capture_complete", "none") or result["all_captured"]
    speed_ok = float(result.get("min_speed_kts", 0)) >= MIN_SPEED_KTS
    alt_ok = float(result.get("min_altitude_ft", 0)) >= MIN_ALTITUDE_FT
    path_ok = PATH_LENGTH_MIN_M <= float(result.get("path_length_m", 0)) <= PATH_LENGTH_MAX_M
    ppo_ok = result.get("policy_source") == "ppo_residual"
    cap_ok = result["captured_count"] == 3
    return {
        "verify_crash_ok": crash_ok,
        "verify_term_ok": term_ok,
        "verify_min_speed_ok": speed_ok,
        "verify_min_alt_ok": alt_ok,
        "verify_path_ok": path_ok,
        "verify_ppo_source_ok": ppo_ok,
        "verify_captured_3": cap_ok,
        "verify_min_speed_kts": float(result.get("min_speed_kts", 0)),
        "verify_min_altitude_ft": float(result.get("min_altitude_ft", 0)),
        "verify_path_length_m": float(result.get("path_length_m", 0)),
        "verify_terminated_reason": result.get("terminated_reason", ""),
    }


def audit_verdict(valid_count: int, total: int) -> str:
    if valid_count >= total:
        return "PASS"
    if valid_count >= 3:
        return "PARTIAL"
    return "FAIL"


def write_capture_table(replays: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# Randomized Full 3WP — Capture Events Table",
        "",
        "| Replay | Seed | WP | Step | Distance (m) | Radius (m) | Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in replays:
        slot = rep["slot"]
        seed = rep["seed"]
        events_path = Path(rep["paths"]["capture_events"])
        if not events_path.exists():
            continue
        for e in load_csv_rows(events_path):
            lines.append(
                f"| {slot:02d} | {seed} | {e['waypoint_index']} | {e['step']} | "
                f"{float(e['distance_to_waypoint_m']):.1f} | {float(e['capture_radius_m']):.0f} | "
                f"{float(e.get('distance_ratio', 0)):.3f} |"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit randomized full replays")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-verify-replay", action="store_true")
    args = parser.parse_args()

    manifest_path = replay_manifest_path("full")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    model_file = Path(manifest.get("model_path", str(model_path("full"))))
    if not model_file.exists():
        model_file = model_path("full")
    if not model_file.exists():
        raise FileNotFoundError(f"Missing model: {model_file}")

    curriculum, learnability, reward, action, _ = load_stage_strategy_config(strategy_config_path("full"))
    learnability = learnability.with_overrides(airspeed_first_guidance=True)
    model = None if args.skip_verify_replay else PPO.load(str(model_file), device=args.device)

    wp_vectors: list[tuple[float, ...]] = []
    seeds: list[int] = []
    audit_rows: list[dict[str, Any]] = []

    for entry in manifest.get("replays", []):
        slot = int(entry["slot"])
        seed = int(entry["seed"])
        paths = entry.get("paths", {})
        seeds.append(seed)

        trace_path = Path(paths.get("trace", ""))
        cap_path = Path(paths.get("capture_events", ""))
        trace_rows = load_csv_rows(trace_path) if trace_path.exists() else []
        events = load_csv_rows(cap_path) if cap_path.exists() else []
        wp_vec = wp_vector_from_trace(trace_rows)
        wp_vectors.append(wp_vec)

        artifacts_ok = check_artifacts(paths)
        cap_check = check_capture_events(events, trace_rows)
        chain_ok = check_wp_chain(trace_rows)
        policy_ok = entry.get("policy", "ppo") != "teacher"
        model_manifest_ok = bool(manifest.get("model_path"))

        row: dict[str, Any] = {
            "slot": slot,
            "seed": seed,
            "artifacts_ok": artifacts_ok,
            "capture_valid": cap_check["capture_valid"],
            "wp_chain_ok": chain_ok,
            "policy_ppo": policy_ok,
            "model_in_manifest": model_manifest_ok,
            "wp_vector": str(wp_vec),
            "capture_reasons": cap_check["capture_reasons"],
        }

        if model is not None:
            row.update(verify_replay(seed, curriculum, learnability, reward, action, model))

        static_ok = (
            artifacts_ok
            and cap_check["capture_valid"]
            and chain_ok
            and policy_ok
            and model_manifest_ok
        )
        verify_ok = True
        if model is not None:
            verify_ok = all(
                row.get(k, False)
                for k in (
                    "verify_crash_ok",
                    "verify_term_ok",
                    "verify_min_speed_ok",
                    "verify_min_alt_ok",
                    "verify_path_ok",
                    "verify_ppo_source_ok",
                    "verify_captured_3",
                )
            )
        row["valid_3of3"] = static_ok and verify_ok
        audit_rows.append(row)

    unique_seeds = len(set(seeds)) == len(seeds)
    unique_wps = len(set(wp_vectors)) == len(wp_vectors) and all(wp_vectors)
    for row in audit_rows:
        row["unique_seeds"] = unique_seeds
        row["unique_waypoints"] = unique_wps
        row["valid_3of3"] = row["valid_3of3"] and unique_seeds and unique_wps

    valid_count = sum(1 for r in audit_rows if r["valid_3of3"])
    total = len(audit_rows)
    verdict = audit_verdict(valid_count, total)

    csv_path = full_replay_audit_csv_path()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)

    summary = {
        "stage": "full",
        "verdict": verdict,
        "valid_3of3_count": valid_count,
        "total_replays": total,
        "unique_seeds": unique_seeds,
        "unique_waypoints": unique_wps,
        "model_path": str(model_file),
        "manifest_path": str(manifest_path),
        "checks": {
            "artifacts_ok": sum(1 for r in audit_rows if r["artifacts_ok"]),
            "capture_valid": sum(1 for r in audit_rows if r["capture_valid"]),
            "wp_chain_ok": sum(1 for r in audit_rows if r["wp_chain_ok"]),
            "verify_ok": sum(1 for r in audit_rows if r.get("verify_captured_3")),
        },
    }
    with full_replay_audit_summary_path().open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_capture_table(manifest.get("replays", []), full_capture_events_table_path())

    print(f"=== Full Replay Audit ===")
    print(f"Verdict: {verdict}")
    print(f"Valid 3/3: {valid_count}/{total}")
    print(f"Audit CSV: {csv_path}")
    print(f"Summary: {full_replay_audit_summary_path()}")
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
