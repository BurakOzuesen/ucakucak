# Multi-WP Teacher Stability Repair Report

Generated: 2026-07-07T14:22:35.240990+00:00

## 1. Capture-to-crash root cause

- Primary crash cause: **low_speed**
- Crash rate after WP1: 100.0%
- Mean steps capture→crash: 59.8

## 2. Hidden instability tests

- `single_wp_east_continue`: pass=0.00, crash=0.00
- `single_wp_north_continue`: pass=0.00, crash=0.00
- `long_wp_east`: pass=0.00, crash=1.00
- `long_wp_north`: pass=0.00, crash=1.00

## 3. Best stability config

```json
{
  "post_capture_hold_steps": 25,
  "max_target_heading_change_deg_per_step": 0.25,
  "capture_requires_stability": false,
  "lookahead_distance_m": 0.0,
  "teacher_cruise_speed_kts": 90.0,
  "max_bank_deg": 15.0,
  "post_capture_recovery_steps": 200,
  "use_pure_pursuit": true
}
```

## 4. Teacher gate before/after

- Before (baseline): mean=1.1, crash=1.0
- After easy_northbound: {'mean_captured': 1.2, 'max_captured': 3.0, 'success_rate_3of3': 0.05, 'crash_rate': 0.95, 'mean_final_distance': 493.5459523201847, 'mean_path_length_m': 608.4620859496364}
- After easy: {'mean_captured': 1.05, 'max_captured': 2.0, 'success_rate_3of3': 0.0, 'crash_rate': 0.95, 'mean_final_distance': 522.8049069714292, 'mean_path_length_m': 407.0974396628351}

## 5. PPO

- Trained: **no** (teacher FAIL)

## 6. Verdict: `TEACHER_STABILITY_FAIL`
