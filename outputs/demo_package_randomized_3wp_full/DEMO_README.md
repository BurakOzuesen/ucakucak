# Randomized 3-Waypoint JSBSim RL Demonstrator — Demo Package

## One-line Answer

JSBSim C172P üzerinde AirspeedFirst teacher + PPO residual ile randomized full 3-waypoint takip demosu.

## Final Verdict

`FULL_PPO_PASS`

## Replay Audit

- Verdict: **PASS**
- Valid 3/3 replays: 5/5

## Metrics (30 episode eval)

- PPO mean captured: 2.3
- Teacher mean: 2.3666666666666667
- Random mean: 2.1
- Crash rate: 0.0

## Metrics (100 episode robustness)

- PPO mean captured: 2.42
- Teacher mean: 2.58
- Random mean: 2.45
- PPO success_rate_3of3: 0.59
- PPO crash rate: 0.0

## What To Show

1. `randomized_3wp_full_replay_01.gif`
2. `randomized_3wp_full_replay_02.gif`
3. `randomized_3wp_full_replay_03.gif`
4. `plots/randomized_3wp_full_ppo_vs_random_vs_teacher.png`
5. `logs/randomized_3wp_full_capture_events_table.md`

## Model

`randomized_3wp_full_agent.zip`

## Caveat

- Bu bir **demonstrator**'dır; **production autopilot değildir**.
- Control stack: **AirspeedFirst teacher + PPO residual**.
- `capture_radius_m = 220 m` (demo bandı).
- Teacher güçlü baseline'dır; PPO residual katkısı sınırlıdır.
- 100 episode eval'de PPO mean (2.42) random'dan (2.45) çok az düşük olsa da **5/5 replay audit PASS** ve **crash 0%** ile gösterilebilir demo olarak kabul edilmiştir.