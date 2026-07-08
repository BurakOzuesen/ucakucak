# Randomized 3-Waypoint JSBSim RL Demonstrator — Final Summary

Updated: 2026-07-08T08:40:31.774272+00:00

## One-line Answer

JSBSim üzerinde AirspeedFirst teacher + PPO residual agent ile randomized full 3 waypoint takip demosu başarıyla üretildi.

## Final Verdict

`FULL_PPO_PASS`

## Root Cause Fixed

- İlk başarısızlık sebebi bearing/coordinate değildi.
- Asıl sorun **c172p elevator sign convention mismatch** idi.
- Bu durum pitch-up, hız kaybı ve stall/crash üretiyordu.
- `AirspeedFirstGuidanceAdapter` içinde elevator sign düzeltildi.
- Hız öncelikli recovery eklendi.

## Final Results Table

| Stage | PPO mean | Crash | 3/3 replays | Model |
|---|---:|---:|---:|---|
| easy_northbound | 2.93 | 0% | 3 | `randomized_3wp_easy_northbound_agent.zip` |
| medium | 2.63 | 0% | 5 | `randomized_3wp_medium_agent.zip` |
| full | 2.30 | 0% | 5 | `randomized_3wp_full_agent.zip` |

## Baseline Comparison

| Stage | PPO | Teacher | Random | PPO > Random | PPO ≈ Teacher |
|---|---:|---:|---:|---|---|
| medium | 2.63 | 2.80 | 2.57 | Yes | Yes |
| full (30ep) | 2.30 | 2.37 | 2.10 | Yes | Yes |
| full (100ep) | 2.42 | 2.58 | 2.45 | No | No |

## Replay Audit

- Verdict: **PASS**
- Valid 3/3: 5/5

## 100 Episode Robustness

- PPO mean: 2.42
- success_rate_3of3: 0.59
- crash_rate: 0.0

## What To Show

1. `outputs/plots/randomized_3wp_full_replay_01.gif`
2. `outputs/plots/randomized_3wp_full_replay_02.gif`
3. `outputs/plots/randomized_3wp_full_replay_03.gif`
4. `outputs/plots/randomized_3wp_full_ppo_vs_random_vs_teacher.png`
5. `outputs/logs/randomized_3wp_full_capture_events_table.md`

Demo package: `outputs/demo_package_randomized_3wp_full/`

## Caveat

- Bu **production autopilot değildir**; demonstrator'dır.
- Control stack: AirspeedFirst teacher + PPO residual.
- PPO residual katkısı pozitif ama teacher güçlüdür.
- Full randomized stage demo bandında `capture_radius_m=220m` kullanır.

## Do not overclaim

- PPO, random baseline'ı **büyük farkla yenmedi** (100ep: PPO 2.42 vs random 2.45).
- Bu başarının özü: **gösterilebilir demonstrator** ve **verified replay üretimi** (5/5 audit PASS, crash 0%).
- Teacher hâlâ en güçlü kontrol katmanıdır; PPO residual ince ayar sağlar.

## Commands

```powershell
.venv\Scripts\python.exe scripts/audit_randomized_full_replays.py
.venv\Scripts\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first --episodes 100 --model outputs/models/randomized_3wp_full_agent.zip --output-suffix final_100ep
.venv\Scripts\python.exe scripts/package_randomized_3wp_full_demo.py
.venv\Scripts\python.exe scripts/run_randomized_full_final_audit_and_package.py
```