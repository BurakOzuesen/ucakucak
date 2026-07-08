# Energy-Aware Teacher Repair Report

Generated: 2026-07-07 (TASK-RL-ENERGY-AWARE-TEACHER-REPAIR)

## 1. Executive Summary

| Item | Result |
|---|---|
| Primary energy loss cause | **excessive_pitch_up** (15/15 diagnostic episodes) |
| Energy-aware adapter deployed | Yes (`EnergyAwareDemoGuidanceAdapter`) |
| Before/after test improvement | **None** — baseline and energy-aware metrics identical on all 7 scenes |
| Teacher gate (energy-aware) | **FAIL** both stages |
| PPO training | **Skipped** (teacher gate rule) |
| **Verdict** | **`ENERGY_TEACHER_FAIL`** |

## 2. Context & Hypothesis

Prior multi-WP stability repair identified `low_speed` as the dominant crash mode (~60 steps after WP1 capture). Bearing convention and WP transition were ruled out. This task hypothesized that `DemoAssistedGuidanceAdapter` loses airspeed via aggressive pitch/bank and insufficient throttle, and that an energy-priority adapter (patterned on `SafeGuidanceAdapter` recovery) would sustain flight through multi-WP missions.

## 3. Energy Diagnostic (Baseline Teacher)

Script: `scripts/diagnose_teacher_energy_management.py` (5 scenes × 3 seeds)

| Metric | Value |
|---|---|
| Episodes | 15 |
| `primary_energy_loss_cause` | `excessive_pitch_up` |
| Throttle at max when low speed | 100% |
| Excessive pitch before stall | 100% |
| Excessive bank before stall | 100% |

Cause distribution: `excessive_pitch_up` = 15/15.

Artifacts:
- `outputs/logs/teacher_energy_diagnostic_summary.json`
- `outputs/logs/teacher_energy_diagnostic.csv`
- `outputs/logs/teacher_energy_trace_{scene}_{seed}.csv`
- `outputs/plots/teacher_energy_{scene}_{speed,altitude,pitch_roll,commands,rpm_thrust,trajectory}.png`

## 4. Implementation

| Component | Location |
|---|---|
| `EnergyAwareParams` fields | `src/rl_benchmark_env/learnability_config.py` |
| `EnergyAwareDemoGuidanceAdapter` | `src/rl_benchmark_env/guidance_adapter.py` |
| `guidance_hold` reset option | `src/rl_benchmark_env/jsbsim_waypoint_demo_env.py` |
| Extended telemetry (rpm, thrust, alpha) | env `_read_extended_telemetry()` |
| `--energy-aware` flags | find/train/eval/replay scripts |

Recovery modes: HARD (<65 kt), SOFT (65–80 kt), NORMAL (≥90 kt) with dynamic bank/pitch limits and throttle priority.

## 5. Baseline vs Energy-Aware Test

Script: `scripts/test_energy_aware_teacher.py` (7 scenes × 3 seeds)

| Scene | Baseline (cap / crash) | Energy (cap / crash) | PASS |
|---|---|---|---|
| straight_level_hold | 0.00 / 1.00 | 0.00 / 1.00 | No |
| long_wp_east_1200 | 0.00 / 1.00 | 0.00 / 1.00 | No |
| long_wp_north_1200 | 0.00 / 1.00 | 0.00 / 1.00 | No |
| three_wp_east | 1.00 / 1.00 | 1.00 / 1.00 | No |
| three_wp_north | 1.00 / 1.00 | 1.00 / 1.00 | No |
| randomized_easy_x | 1.00 / 1.00 | 1.00 / 1.00 | No |
| randomized_easy_y_nb | 1.00 / 1.00 | 1.00 / 1.00 | No |

Energy-aware adapter did not reduce crash rate or improve capture on any scene in this run.

## 6. Tuning Sweep

Script: `scripts/tune_energy_aware_teacher.py` (`--focused --max-configs 12`)

Best variant (id=10):
```json
{
  "energy_aware_guidance": true,
  "target_cruise_speed_kts": 100.0,
  "max_bank_normal_deg": 15.0,
  "max_bank_slow_deg": 8.0,
  "recovery_pitch_deg": -2.0,
  "cruise_throttle_base": 0.9,
  "speed_throttle_gain": 0.025,
  "altitude_error_pitch_gain_slow_multiplier": 0.0
}
```

Phase-2 metrics: mean_cap=0.58, crash=100%, max_cap=2, teacher_passed=false.

Artifacts: `outputs/logs/energy_aware_teacher_best_config.json`, `energy_aware_teacher_tune_sweep.csv`

## 7. Scene-Type Results (Post-Tune)

| Scene type | Criteria | Result |
|---|---|---|
| Long WP | cap≥80%, crash<20%, min_speed≥65 | **FAIL** (0% cap, 100% crash) |
| Three WP | mean≥2.5, crash<20%, ≥1 seed 3/3 | **FAIL** (mean=1.0, crash=100%) |
| Randomized easy | mean≥2.0, crash<30% | **FAIL** (mean=1.0, crash=100%) |

## 8. Teacher Gate Rerun (`--energy-aware`)

Gate criteria unchanged: mean≥2.5, crash<20%, max_captured≥3.

| Stage | Best level | Mean cap | Crash | Max cap | 3/3 rate | PASS |
|---|---|---:|---:|---:|---:|---|
| easy_northbound | L6_ultra_gentle | 1.10 | 95% | 2 | 0% | **No** |
| easy | L6_ultra_gentle | 1.15 | 95% | 3 | 5% | **No** |

Commands:
```powershell
python scripts/find_randomized_3wp_teacher_success.py --stage easy_northbound --seeds 20 --energy-aware
python scripts/find_randomized_3wp_teacher_success.py --stage easy --seeds 20 --energy-aware
```

## 9. PPO Decision

Teacher gate did not PASS on either stage. Per campaign rules, PPO training/eval/replay were **not executed**.

## 10. Conclusions & Next Steps

1. Diagnostic confirms **pitch-driven energy loss** before stall, not bearing or WP-index bugs.
2. Current `EnergyAwareDemoGuidanceAdapter` limits (bank/pitch/throttle tiers) are **insufficient** — recovery triggers too late or pitch authority remains too high during altitude pursuit.
3. Throttle already reaches max at low speed, so the issue is not merely `insufficient_throttle` but **pitch-drag coupling** and possibly engine/propulsion sustain (see Task-02C).
4. Recommended follow-ups:
   - Earlier soft-recovery entry (e.g. hard threshold 75 kt, soft 85 kt)
   - Decouple altitude hold from pitch when speed_error > 0
   - Integrate `SafeGuidanceAdapter`-style full wings-level recovery before re-engaging pursuit
   - Revisit engine mapping / sustained thrust at cruise throttle

**Verdict: `ENERGY_TEACHER_FAIL` — PPO blocked.**
