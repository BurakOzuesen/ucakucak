# Remote to Office Handoff Manifest

Generated for 3-day remote C172 randomized 3WP demonstrator close-out.

## Project Status

- C172 randomized 3WP demonstrator **closed**
- Final verdict: **FULL_PPO_PASS**
- No further C172 training needed unless explicitly requested
- Next major task: **F-16 feasibility spike**

## Must Preserve Files

### Code

**`src/rl_benchmark_env/` (changed / critical):**

- `guidance_adapter.py` — AirspeedFirstGuidanceAdapter, elevator sign fix
- `curriculum_config.py` — randomized stage curricula, teacher gate criteria
- `learnability_config.py` — stage learnability, AirspeedFirst params
- `strategy_config.py` — speed safety reward
- `jsbsim_waypoint_demo_env.py` — demo env, capture, adapter wiring
- `engine_start.py` — C172P engine start
- `jsbsim_gym_env.py` — base JSBSim gym env
- `__init__.py`

**`scripts/` (new / changed for C172 randomized pipeline):**

- `audit_randomized_full_replays.py` — final replay audit
- `package_randomized_3wp_full_demo.py` — demo package builder
- `run_randomized_full_final_audit_and_package.py` — audit + 100ep + package orchestrator
- `run_randomized_medium_full_airspeed_first.py` — medium/full campaign
- `run_airspeed_first_teacher_repair.py` — AirspeedFirst repair pipeline
- `evaluate_randomized_3wp_stage.py` — PPO/teacher/random eval (`--model`, `--output-suffix`)
- `generate_randomized_3wp_replays.py` — PPO/teacher replays (`--policy`)
- `find_randomized_3wp_teacher_success.py` — teacher gate search
- `train_randomized_3wp_stage.py` — PPO training per stage
- `test_airspeed_first_teacher.py` — AirspeedFirst diagnostic
- `tune_airspeed_first_teacher.py` — AirspeedFirst tuning
- `audit_energy_adapter_engagement.py` — adapter engagement audit
- `demo_env_utils.py` — env helpers, `run_demo_episode` metrics
- `randomized_3wp_utils.py` — path helpers
- `demo_viz_utils.py` — plots, GIF generation
- `capture_audit_utils.py` — capture audit helpers
- `create_remote_handoff_zip.py` — this handoff zip builder
- `smoke_test_jsbsim_native.py` — office smoke test
- `smoke_test_jsbsim_gym_env.py` — office smoke test

**Documentation:**

- `README.md`
- `notes/setup_log.md`
- `report/RL_Sim_Algorithm_Benchmark_v1.md`
- `OFFICE_SETUP_CHECKLIST.md`
- `REPO_UPLOAD_GUIDANCE.md`

### Final Demo Package

- `outputs/demo_package_randomized_3wp_full/` (entire folder)

### Critical Model

- `outputs/models/randomized_3wp_full_agent.zip`

### Critical Logs

- `outputs/logs/leader_randomized_3wp_summary.md`
- `outputs/logs/randomized_3wp_full_replay_audit_summary.json`
- `outputs/logs/randomized_3wp_full_final_100ep_eval_summary.json`
- `outputs/logs/next_task_f16_feasibility_spike.md`
- `outputs/logs/remote_to_office_handoff_manifest.md` (this file)
- `outputs/logs/environment_snapshot.md`

### Critical GIFs

- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_01.gif`
- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_02.gif`
- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_03.gif`
- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_04.gif`
- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_05.gif`

### Handoff Transfer Zip

- `outputs/remote_handoff_c172_randomized_3wp.zip`

## Do Not Overclaim

- This is **not** production autopilot.
- This is an **AirspeedFirst teacher + PPO residual** demonstrator.
- PPO did **not** massively outperform random in 100ep eval (PPO 2.42 vs random 2.45).
- Key strength: **verified randomized 3WP replay package**, **0% crash in 100ep**, **5/5 replay audit PASS**.

## Office First Steps

1. Clone/pull repo + copy `remote_handoff_c172_randomized_3wp.zip` if `outputs/` not in git
2. Follow `OFFICE_SETUP_CHECKLIST.md`
3. Open `outputs/demo_package_randomized_3wp_full/DEMO_README.md`
4. Then read `outputs/logs/next_task_f16_feasibility_spike.md`
