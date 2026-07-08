# F-16 Nav RL Stage02 50k Continue

Generated: 2026-07-08T14:06:34.917961+00:00

## Scope

- navigation only
- no BVR
- no weapons/radar/engagement
- no throttle RL action
- continue training from Stage01 selected

## Inputs

- warm-start: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_01_selected_agent.zip`
- Stage01 robust baseline mean captured: 1.5
- config: `configs/f16_nav_rl_stage_02_50k_continue.yaml`

## Training

- continue timesteps: 50000
- total expected: 75000
- seed: 7202
- nan_aborts: 0
- unsafe_episode_rate: 0.0
- best: `outputs/models/f16_nav_rl_stage_02_best_agent.zip`
- final: `outputs/models/f16_nav_rl_stage_02_final_agent.zip`

## Evaluation

| Policy | Mean captured | Capture ratio | Full success | Crash | Unsafe | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| teacher | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32286 |
| random | 1.25 | 0.75 | 0.50 | 0.00 | 0.00 | -32375 |
| stage01_selected | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -32451 |
| stage02_best | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -33673 |
| stage02_final | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -33933 |
| selected (stage01_selected) | 1.50 | 0.83 | 0.50 | 0.00 | 0.00 | -32451 |

## Per Scenario

### long_wp_east
- **teacher**: mean_cap=1.00, full_success=1.00
- **random**: mean_cap=1.00, full_success=1.00
- **stage01_selected**: mean_cap=1.00, full_success=1.00
- **stage02_best**: mean_cap=1.00, full_success=1.00
- **stage02_final**: mean_cap=1.00, full_success=1.00

### long_wp_north
- **teacher**: mean_cap=1.00, full_success=1.00
- **random**: mean_cap=1.00, full_success=1.00
- **stage01_selected**: mean_cap=1.00, full_success=1.00
- **stage02_best**: mean_cap=1.00, full_success=1.00
- **stage02_final**: mean_cap=1.00, full_success=1.00

### three_wp_east
- **teacher**: mean_cap=2.00, full_success=0.00
- **random**: mean_cap=2.00, full_success=0.00
- **stage01_selected**: mean_cap=2.00, full_success=0.00
- **stage02_best**: mean_cap=2.00, full_success=0.00
- **stage02_final**: mean_cap=2.00, full_success=0.00

### three_wp_north
- **teacher**: mean_cap=1.00, full_success=0.00
- **random**: mean_cap=1.00, full_success=0.00
- **stage01_selected**: mean_cap=2.00, full_success=0.00
- **stage02_best**: mean_cap=2.00, full_success=0.00
- **stage02_final**: mean_cap=2.00, full_success=0.00

## Model Selection

- selected: **stage01_selected**
- path: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_02_selected_agent.zip`
- improved over stage01: False
- reason: crash-free max mean_captured; tie-break: three_wp_north, distance, saturation

## Reward/Action Diagnosis

- saturation_rate: 0.0
- stage01 vs stage02 saturation delta: 0.0

## Caveats

- navigation only
- throttle remains teacher/fixed
- not production autopilot

## Verdict

- **F16_NAV_RL_STAGE_02_NO_IMPROVEMENT_KEEP_STAGE01**

## Next Step

Keep stage01 selected; tune reward or scenario weights before longer training.
