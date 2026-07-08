# F-16 Nav RL Stage01 Short PPO Campaign

Generated: 2026-07-08T12:16:38.495247+00:00

## Scope

- no BVR
- no weapons/radar/engagement logic
- no throttle RL action
- short PPO campaign only

## Inputs

- Stage00 env spike result (`F16_NAV_RL_SMOKE_PPO_PASS`)
- V2 north recovery config (`configs/f16_nav_rl_stage_01_short_ppo.yaml`)
- throttle caveat: thrust unreadable — throttle teacher-only

## Training

- timesteps: 25000
- seed: 7101
- eval_freq: 5000
- nan_aborts: 0
- best model: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_01_best_agent.zip`
- final model: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_01_final_agent.zip`

## Evaluation

| Policy | Mean captured | Capture ratio | Success full | Crash rate | Unsafe rate | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| teacher | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32286 |
| random | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32393 |
| ppo_best | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32264 |
| ppo_final | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -32451 |

## Per Scenario Result

### long_wp_east
- **teacher**: capture_ratio=1.00, crash_rate=0.00
- **random**: capture_ratio=1.00, crash_rate=0.00
- **ppo_best**: capture_ratio=1.00, crash_rate=0.00
- **ppo_final**: capture_ratio=1.00, crash_rate=0.00

### long_wp_north
- **teacher**: capture_ratio=1.00, crash_rate=0.00
- **random**: capture_ratio=1.00, crash_rate=0.00
- **ppo_best**: capture_ratio=1.00, crash_rate=0.00
- **ppo_final**: capture_ratio=1.00, crash_rate=0.00

### three_wp_east
- **teacher**: capture_ratio=0.67, crash_rate=0.00
- **random**: capture_ratio=0.67, crash_rate=0.00
- **ppo_best**: capture_ratio=0.67, crash_rate=0.00
- **ppo_final**: capture_ratio=0.67, crash_rate=0.00

### three_wp_north
- **teacher**: capture_ratio=0.33, crash_rate=0.00
- **random**: capture_ratio=0.33, crash_rate=0.00
- **ppo_best**: capture_ratio=0.33, crash_rate=0.00
- **ppo_final**: capture_ratio=0.67, crash_rate=0.00

## Reward/Action Diagnosis

- saturation_rate: 0.0
- bank_delta_mean: 0.1584563504099323
- unsafe_penalty_frequency: 0.0
- analysis: `outputs/logs/f16_nav_rl_stage_01_reward_action_analysis.json`

## Caveats

- This is nav RL only.
- Not BVR.
- Not production autopilot.
- Throttle remains teacher/fixed due to thrust unreadable caveat.

## Verdict

**F16_NAV_RL_STAGE_01_STRONG_PASS**

## Next Step

Extend training budget (50k+) and add medium-difficulty scenarios.

## Replay

Manifest: `outputs/logs/f16_nav_rl_stage_01_replay_manifest.json`
