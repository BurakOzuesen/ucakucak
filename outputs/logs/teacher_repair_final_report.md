# Teacher Repair Final Report

Generated: 2026-07-07T13:38:37.343947+00:00

## 1. Diagnostic Summary

| Scene | Mean Captured | Crash % | Pass Rate |
|---|---:|---:|---:|
| single_wp_north | 1.00 | 0.0 | 100.0 |
| single_wp_east | 1.00 | 0.0 | 100.0 |
| single_wp_south | 0.00 | 100.0 | 0.0 |
| single_wp_west | 0.00 | 100.0 | 0.0 |
| three_wp_north | 1.00 | 100.0 | 0.0 |
| three_wp_east | 1.00 | 100.0 | 0.0 |
| randomized_easy_x_current | 1.40 | 80.0 | 20.0 |
| randomized_easy_y_northbound | 1.20 | 100.0 | 0.0 |

**Decision case:** Case2_east_pass_three_wp_fail

## 2. Bearing Audit

- Current formula: `degrees(atan2(dx_m, dy_m)) % 360  where dx=east, dy=north`
- Mismatch found: **False**
- Fix applied: **False**

## 3. Best Teacher Stage

- Stage: `easy_northbound`
- Mean captured: 1.10
- Crash rate: 1.00
- 3/3 rate: 0.00
- Teacher gate: **FAIL**

## 4. PPO Training

- PPO trained: **no** (teacher gate FAIL)

## 5. Verdict: `FAIL`
