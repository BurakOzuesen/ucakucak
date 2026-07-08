# F-16 Nav RL Stage01 Robustness and Model Selection

Generated: 2026-07-08T13:13:35.670247+00:00

## Scope

- no BVR
- no weapons/radar/engagement
- no throttle RL action
- no new training in this audit

## Stage01 Input Summary

- timesteps: 25000
- best model: `outputs/models/f16_nav_rl_stage_01_best_agent.zip`
- final model: `outputs/models/f16_nav_rl_stage_01_final_agent.zip`
- Stage01 initial verdict: F16_NAV_RL_STAGE_01_STRONG_PASS
- artifact audit: F16_NAV_RL_STAGE_01_ROBUST_ARTIFACT_AUDIT_PASS

## Robust Eval Result

| Policy | Mean captured | Capture ratio | Full success | Crash rate | Unsafe rate | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| teacher | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32286 |
| random | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32373 |
| ppo_best | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32264 |
| ppo_final | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -32451 |
| selected (ppo_final) | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -32451 |

## Per Scenario Result

### long_wp_east
- **teacher**: mean_captured=1.00, full_success=1.00, crash=0.00
- **random**: mean_captured=1.00, full_success=1.00, crash=0.00
- **ppo_best**: mean_captured=1.00, full_success=1.00, crash=0.00
- **ppo_final**: mean_captured=1.00, full_success=1.00, crash=0.00

### long_wp_north
- **teacher**: mean_captured=1.00, full_success=1.00, crash=0.00
- **random**: mean_captured=1.00, full_success=1.00, crash=0.00
- **ppo_best**: mean_captured=1.00, full_success=1.00, crash=0.00
- **ppo_final**: mean_captured=1.00, full_success=1.00, crash=0.00

### three_wp_east
- **teacher**: mean_captured=2.00, full_success=0.00, crash=0.00
- **random**: mean_captured=2.00, full_success=0.00, crash=0.00
- **ppo_best**: mean_captured=2.00, full_success=0.00, crash=0.00
- **ppo_final**: mean_captured=2.00, full_success=0.00, crash=0.00

### three_wp_north
- **teacher**: mean_captured=1.00, full_success=0.00, crash=0.00
- **random**: mean_captured=1.00, full_success=0.00, crash=0.00
- **ppo_best**: mean_captured=1.00, full_success=0.00, crash=0.00
- **ppo_final**: mean_captured=2.00, full_success=0.00, crash=0.00

## Model Selection

- selected model: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_01_selected_agent.zip`
- selected: **ppo_final**
- reason: Highest mean_captured among crash-free candidates; tie-breakers: three_wp_north, final_distance, saturation
- callback best vs final: callback_best_was_not_posthoc_best=True

## Caveats

- Navigation only
- Not BVR
- Not production autopilot
- Throttle remains teacher/fixed

## Verdict

- **F16_NAV_RL_STAGE_01_MODEL_SELECTION_FINAL_WINS**
- **F16_NAV_RL_STAGE_01_ROBUST_STRONG_PASS**

## Next Step

Continue 50k training warm-starting from f16_nav_rl_stage_01_selected_agent.zip (final).
