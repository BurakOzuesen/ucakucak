# F-16 JSBSim Feasibility Report

Generated: 2026-07-08T10:19:58.475993+00:00

## Final Verdict: `F16_READY_FOR_NAV_RL`

## Scope

No PPO, no BVR, no weapons, no engagement logic.
Only flight dynamics / control / waypoint feasibility.

## Model Inventory

- model available: **True**
- model path: `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark\.venv\Lib\site-packages\jsbsim\aircraft\f16`
- load_model: `f16` (True)
- engine files: 1
- system files: 0

## Smoke Test

- verdict: F16_SMOKE_PASS
- stable IC: {'altitude_ft': 10000, 'speed_kts': 300, 'heading_deg': 90}
- engine n2: 16.666666666666824
- thrust lbs: 0.0
- neutral flight steps: 1500

## Control Sign Audit

- verdict: F16_CONTROL_SIGN_PASS
- signs: {'elevator': 'positive_cmd_pitch_down', 'aileron': 'positive_cmd_positive_roll', 'rudder': 'positive_cmd_yaw_effect_observed', 'throttle': 'unclear'}

## 2D/3D Trajectory

- 2D: `outputs/plots/f16_smoke_trajectory_2d.png`
- 3D: `outputs/plots/f16_smoke_trajectory_3d.png`

## AirspeedFirst Teacher Feasibility

- verdict: F16_WAYPOINT_TEACHER_PARTIAL
- long_wp_east: 0/1 captured, crash=False
- long_wp_north: 0/1 captured, crash=False
- three_wp_east: 2/3 captured, crash=False
- three_wp_north: 0/3 captured, crash=False

- recommended config: {'init_altitude_ft': 15000.0, 'init_speed_kts': 350.0, 'target_speed_kts': 350.0, 'capture_radius_m': 1000.0, 'max_bank_deg': 25.0, 'max_steps': 4000}

## Recommendation

- Partial waypoint tracking — refine F-16 teacher gains before RL.
- Aircraft-specific adapter recommended.

## Teacher Tuning V1

Generated: 2026-07-08T10:37:10.145971+00:00

- **Verdict:** `F16_WAYPOINT_TEACHER_TUNED_PARTIAL`
- **Best config:** `{"capture_radius_m": 1000, "max_bank_deg": 30, "target_speed_kts": 300, "max_steps": 4000, "target_altitude_ft": 15000.0, "waypoint_scale": "medium", "heading_gain": 0.9, "cruise_throttle": 0.8}`

### Failure Analysis

- long_wp_east: PASS (1/1)
- long_wp_north: BANK_LIMIT_TOO_LOW (0/1)
- three_wp_east: UNKNOWN (2/3)
- three_wp_north: BANK_LIMIT_TOO_LOW (0/3)
- East captured: 3
- North captured: 0

### Baseline Teacher (default config)

- verdict: F16_WAYPOINT_TEACHER_PARTIAL
- long_wp_east: 1/1 captured, crash=False
- long_wp_north: 0/1 captured, crash=False
- three_wp_east: 2/3 captured, crash=False
- three_wp_north: 0/3 captured, crash=False

### Throttle Response

- verdict: F16_THROTTLE_UNCLEAR
- speed spread: 0.0 kts
- thrust spread: 0.0 lbs

### Config Sweep (best)

- long_wp_east: 1/1
- long_wp_north: 0/1
- three_wp_east: 2/3
- three_wp_north: 0/3

Top configs:
- captured 3/8: {'capture_radius_m': 1000, 'max_bank_deg': 30, 'target_speed_kts': 300, 'max_steps': 4000, 'total_captured': 3, 'total_waypoints': 8, 'avg_final_dist_m': nan}
- captured 3/8: {'capture_radius_m': 1000, 'max_bank_deg': 30, 'target_speed_kts': 350, 'max_steps': 4000, 'total_captured': 3, 'total_waypoints': 8, 'avg_final_dist_m': nan}
- captured 3/8: {'capture_radius_m': 1000, 'max_bank_deg': 40, 'target_speed_kts': 300, 'max_steps': 4000, 'total_captured': 3, 'total_waypoints': 8, 'avg_final_dist_m': nan}

### Artifacts

- `outputs/logs/f16_teacher_failure_analysis.md`
- `outputs/logs/f16_teacher_trace_*.csv`
- `outputs/logs/f16_teacher_config_sweep.csv`
- `outputs/logs/f16_teacher_best_config.json`
- `outputs/plots/f16_teacher_best_*`
- `outputs/plots/f16_throttle_response.png`

## North Turn and Engine Diagnostic V2

Generated: 2026-07-08T11:34:19.974042+00:00

- **Verdict:** `F16_READY_FOR_NAV_RL`

### Heading Alignment Matrix

- coordinate_bearing_ok_turn_intercept_problem: North captures at heading=0 (3/4) -> coordinate/bearing OK; failure at 90 is turn/intercept.
- East: east_turn_intercept

### Fixed Bank Turn Performance

- Recommended bank: 30 deg
- Recommended speed: 250 kts
- 90deg turn at 250kts/30deg bank needs ~2277m

### Roll/Heading Controller

- long_wp_north: BANK_LIMIT_TOO_LOW
- three_wp_north: BANK_LIMIT_TOO_LOW

### North Recovery Sweep

- Best config: `{"target_speed_kts": 275, "max_bank_deg": 55, "heading_gain": 2.0, "capture_radius_m": 2000, "max_steps": 6000, "waypoint_scale_m": 10000.0, "target_altitude_ft": 15000.0, "cruise_throttle": 0.8, "unsafe_max_roll_deg": 80.0}`
- long_wp_north: 1/1
- three_wp_north: 2/3

### Engine/Throttle

- Verdict: F16_THROTTLE_PROPERTY_FOUND_BUT_THRUST_UNREADABLE

### Recommended F-16 Nav Config

`{"target_speed_kts": 275, "max_bank_deg": 55, "heading_gain": 2.0, "capture_radius_m": 2000, "max_steps": 6000, "waypoint_scale_m": 10000.0, "target_altitude_ft": 15000.0, "cruise_throttle": 0.8, "unsafe_max_roll_deg": 80.0}`

### Artifacts

- `outputs/logs/f16_heading_alignment_matrix.md`
- `outputs/logs/f16_turn_performance_summary.json`
- `outputs/logs/f16_roll_heading_controller_diagnostic_summary.json`
- `outputs/logs/f16_engine_property_summary.json`
- `outputs/logs/f16_north_recovery_best_config.json`
- `outputs/plots/f16_north_recovery_*`
