# F-16 Nav RL Env Spike V1

Generated: 2026-07-08T11:51:40.279605+00:00

## Scope

- no BVR
- no weapons
- no radar/engagement logic
- no full PPO campaign
- only nav RL environment smoke

## Inputs

- V2 north recovery config (`configs/f16_nav_rl_stage_00_env_spike.yaml`)
- throttle caveat: `F16_THROTTLE_PROPERTY_FOUND_BUT_THRUST_UNREADABLE` — throttle RL action excluded

## Env Design

- **Observation:** 16-dim normalized (alt, speed, roll, pitch, heading sin/cos, heading error sin/cos, dist, bearing sin/cos, wp index, captured, teacher targets)
- **Action:** 3-dim residual Box[-1,1] → delta bank/pitch/speed
- **Reward:** capture bonus + progress - distance/roll/alt/speed penalties - unsafe penalty
- **Safety:** min alt 3000 ft, min speed 180 kts, max roll 75 deg
- **Termination:** unsafe, captured_all, horizon

## Results

- Env checker: PASS
- Observation shape: [16]
- Action shape: [3]

### Teacher Baseline (zero residual)

- long_wp_east: mean captured 1.00, crash rate 0.00
- long_wp_north: mean captured 1.00, crash rate 0.00
- three_wp_east: mean captured 2.00, crash rate 0.00
- three_wp_north: mean captured 1.00, crash rate 0.00
- Overall crash rate: 0.0

### Random Residual

- Mean captured: 1.2
- Crash rate: 0.0
- Unsafe rate: 0.0

### PPO Smoke

- Ran: yes
- Eval verdict: F16_NAV_RL_SMOKE_PPO_PASS
- Mean captured: 1.2

## Verdict

`F16_NAV_RL_SMOKE_PPO_PASS`

## Recommended Next Step

- Run stage_01 short PPO campaign with fixed scenarios and reward tuning.
