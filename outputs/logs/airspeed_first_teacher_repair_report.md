# AirspeedFirst Teacher Repair Report

Generated: 2026-07-08 (TASK-RL-ENERGY-AWARE-HARD-REPAIR)

## 1. Adapter Engagement Audit

| Item | Result |
|---|---|
| Verdict | **ENGAGED** |
| Sentinel effect observed | **Yes** (recovery_active 95%, hard_mode 93%) |
| Elevator delta baseline vs sentinel | 0.143 |
| Pitch delta baseline vs sentinel | 13.3° |
| Root wiring issue | **No** — adapter was engaged; prior test failure was missing `speed_kts` in base info + wrong elevator sign |

Artifacts: `outputs/logs/energy_adapter_engagement_audit_summary.json`

## 2. Baseline vs Energy-Aware vs AirspeedFirst

| Adapter | long_wp crash | three_wp mean_cap | Issue |
|---|---|---|---|
| DemoAssisted (baseline) | 100% | 1.0 | excessive_pitch_up |
| EnergyAware | 100% | 1.0 | elevator sign wrong for c172p |
| **AirspeedFirst** | **0%** | **3.0** | elevator sign fixed + pitch emergency |

## 3. Energy Root Cause

- Primary: **excessive_pitch_up** (IC pitch ~12° after engine start)
- Throttle already max at low speed
- c172p JSBSim: **positive elevator = nose down** (code assumed opposite)

## 4. AirspeedFirst Best Config

```json
{
  "airspeed_first_guidance": true,
  "af_target_speed_kts": 105.0,
  "af_normal_max_bank_deg": 12.0,
  "af_speed_build_max_bank_deg": 8.0,
  "af_hard_recovery_pitch_deg": -5.0,
  "af_soft_recovery_pitch_deg": -3.0,
  "af_normal_pitch_up_limit_deg": 5.0,
  "af_speed_build_pitch_up_limit_deg": 2.0,
  "af_cruise_throttle_base": 0.9,
  "af_heading_gain_speed_build": 0.5
}
```

## 5. Long-WP Result (3 seed test)

| Scene | mean_cap | crash | PASS |
|---|---:|---:|---|
| long_wp_east_1200 | 1.00 | 0% | Yes |
| long_wp_north_1200 | 0.67 | 0% | No (capture rate) |

## 6. Three-WP Result

| Scene | mean_cap | crash | 3/3 seeds | PASS |
|---|---:|---:|---|---|
| three_wp_east | 3.00 | 0% | 3/3 | Yes |
| three_wp_north | 3.00 | 0% | 3/3 | Yes |

## 7. Randomized Easy Result

| Scene | mean_cap | crash | PASS |
|---|---:|---:|---|
| randomized_easy_x | 3.00 | 0% | Yes |
| randomized_easy_y_northbound | 3.00 | 0% | Yes |

## 8. Teacher Gate (20 seed, `--airspeed-first`)

| Stage | Mean cap | Crash | Max cap | PASS |
|---|---:|---:|---:|---|
| easy_northbound | 3.00 | 0% | 3 | **Yes** |
| easy | 3.00 | 0% | 3 | **Yes** |

## 9. PPO Trained

**Yes** — `easy_northbound`, 100k quick, `--airspeed-first`

| Metric | PPO | Random | Teacher |
|---|---:|---:|---:|
| mean_captured | 2.93 | 2.97 | 3.00 |
| crash_rate | 0% | 0% | 0% |
| 3/3 rate | 93% | 97% | 100% |

- Model: `outputs/models/randomized_3wp_easy_northbound_agent.zip`
- 3/3 replays: **3/3** (seeds 6000–6002)

## 10. Fallback

Not used (teacher gate PASS).

## 11. Replay Paths

- `outputs/plots/randomized_3wp_easy_northbound_replay_01.gif`
- `outputs/plots/randomized_3wp_easy_northbound_replay_02.gif`
- `outputs/plots/randomized_3wp_easy_northbound_replay_03.gif`

## 12. Verdict: `PPO_PASS`

Teacher gate PASS → PPO trained → mean≥2.0, crash=0%, 3/3 replays.
