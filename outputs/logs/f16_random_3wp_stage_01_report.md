# F-16 Random Nonlinear 3WP Stage01

Generated: 2026-07-08T15:21:58.123451+00:00

## Scope
- F-16 navigation only
- random nonlinear 3 waypoint tracking
- no BVR / weapons / radar / engagement
- no throttle RL action

## Mission Generator
- valid rate: 1.0
- path_turn_score mean: 100.98008581042944

## Teacher Gate
- verdict: F16_RANDOM_3WP_TEACHER_GATE_PASS
- teacher mean captured: 1.7
- random mean captured: 1.64

## PPO Training
- ran: True
- timesteps: 30000
- warm start: C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\outputs\models\f16_nav_rl_stage_02_selected_agent.zip

## Evaluation

- **teacher**: mean_cap=1.80, 2+=0.80, 3/3=0.00, crash=0.00
- **random**: mean_cap=1.80, 2+=0.78, 3/3=0.02, crash=0.00
- **warm_start**: mean_cap=1.82, 2+=0.82, 3/3=0.00, crash=0.00
- **ppo_best**: mean_cap=1.82, 2+=0.82, 3/3=0.00, crash=0.00
- **ppo_final**: mean_cap=1.80, 2+=0.80, 3/3=0.00, crash=0.00

## GIF Replays
- best: `outputs/plots/f16_random_3wp_best_replay.gif`
- typical: `outputs/plots/f16_random_3wp_typical_replay.gif`
- hard turn: `outputs/plots/f16_random_3wp_hard_turn_replay.gif`
- diagnostic: False

## Verdict
**F16_RANDOM_3WP_GIF_READY**

## Next Step
Review GIFs; optional medium curriculum eval.