# RL Simülasyon ve Algoritma Benchmark

Fixed-wing uçak RL eğitimi için simülasyon ortamı ve algoritma kıyaslaması projesi.

## Current Final Demo Package

**Status:** C172 randomized full 3WP demonstrator **closed** — `FULL_PPO_PASS`

| Item | Path |
|---|---|
| Demo package | `outputs/demo_package_randomized_3wp_full/` |
| One-page summary | `outputs/demo_package_randomized_3wp_full/DEMO_README.md` |
| Best model | `outputs/models/randomized_3wp_full_agent.zip` |
| Best GIF | `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_01.gif` |
| Leader summary | `outputs/logs/leader_randomized_3wp_summary.md` |
| Replay audit | PASS (5/5 valid 3/3) |
| 100ep robustness | PPO mean 2.42, crash 0% |

**Stack:** AirspeedFirst teacher + PPO residual (`--airspeed-first`). Production autopilot değil; gösterilebilir demonstrator.

**Next:** F-16 Feasibility Spike — `outputs/logs/next_task_f16_feasibility_spike.md`

## F-16 Feasibility Spike

**Status:** Initial spike complete — `F16_WAYPOINT_TEACHER_PARTIAL`

```powershell
python scripts/run_f16_feasibility_spike.py
```

| Step | Result |
|---|---|
| Model inventory | F-16 found (`aircraft/f16/f16.xml`) |
| Smoke test | PASS (neutral flight 1500 steps) |
| Control sign audit | PASS (elevator: positive=pitch down) |
| 3D trajectory | `outputs/plots/f16_smoke_trajectory_3d.png` |
| Waypoint teacher | PARTIAL (three_wp_east 2/3, no crash) |

Report: `outputs/logs/f16_feasibility_report.md`

**Next:** F-16 Nav RL Env Spike — see below.

## F-16 Nav RL Env Spike

**Status:** Env spike complete — `F16_NAV_RL_SMOKE_PPO_PASS`

```powershell
.venv\Scripts\python.exe scripts\run_f16_nav_rl_env_spike_v1.py
.venv\Scripts\python.exe scripts\run_f16_nav_rl_env_spike_v1.py --with-ppo-smoke
```

| Item | Path |
|---|---|
| Config | `configs/f16_nav_rl_stage_00_env_spike.yaml` |
| Env | `src/rl_benchmark_env/f16_nav_rl_env.py` |
| Env check | `outputs/logs/f16_nav_rl_env_check_summary.json` |
| Teacher baseline | `outputs/logs/f16_nav_rl_teacher_baseline_summary.json` |
| PPO smoke model | `outputs/models/f16_nav_rl_smoke_ppo_agent.zip` |
| Report | `outputs/logs/f16_nav_rl_env_spike_report.md` |

Residual guidance (3D action: delta bank/pitch/speed). Throttle teacher-only (engine thrust unreadable). No BVR / full campaign.

## F-16 Nav RL Stage01

**Status:** Short PPO campaign — run orchestrator for verdict.

```powershell
.venv\Scripts\python.exe scripts\run_f16_nav_rl_stage_01_short_campaign.py
.venv\Scripts\python.exe scripts\run_f16_nav_rl_stage_01_short_campaign.py --timesteps 50000
```

| Item | Path |
|---|---|
| Config | `configs/f16_nav_rl_stage_01_short_ppo.yaml` |
| Best model | `outputs/models/f16_nav_rl_stage_01_best_agent.zip` |
| Eval summary | `outputs/logs/f16_nav_rl_stage_01_eval_summary.json` |
| Report | `outputs/logs/f16_nav_rl_stage_01_report.md` |

Weighted scenario sampling (north/3WP emphasis). 25k default PPO; 4-policy eval (40 ep each).

## F-16 Nav RL Stage01 Robustness

**Status:** Post-hoc model selection — no new training.

```powershell
.venv\Scripts\python.exe scripts\run_f16_nav_rl_stage_01_robustness_and_selection.py
```

| Item | Path |
|---|---|
| Robust eval summary | `outputs/logs/f16_nav_rl_stage_01_robust_eval_summary.json` |
| Selected model | `outputs/models/f16_nav_rl_stage_01_selected_agent.zip` |
| Robustness report | `outputs/logs/f16_nav_rl_stage_01_robustness_report.md` |

100 ep/policy robust eval; best vs final selection; selected replay.

## F-16 Nav RL Stage02

**Status:** 50k continue from Stage01 selected — run orchestrator for verdict.

```powershell
.venv\Scripts\python.exe scripts\run_f16_nav_rl_stage_02_50k_continue.py
```

| Item | Path |
|---|---|
| Config | `configs/f16_nav_rl_stage_02_50k_continue.yaml` |
| Warm-start | `outputs/models/f16_nav_rl_stage_01_selected_agent.zip` |
| Selected model | `outputs/models/f16_nav_rl_stage_02_selected_agent.zip` |
| Report | `outputs/logs/f16_nav_rl_stage_02_report.md` |

50k continue (25k→75k total); 5-policy eval; post-hoc model selection with stage01 fallback.

## F-16 Random Nonlinear 3WP

**Status:** Random 3WP train + GIF campaign.

```powershell
.venv\Scripts\python.exe scripts\run_f16_random_3wp_train_and_gif_v1.py
.venv\Scripts\python.exe scripts\run_f16_random_3wp_train_and_gif_v1.py --timesteps 30000
```

| Item | Path |
|---|---|
| Generator test | `outputs/logs/f16_random_3wp_generator_summary.json` |
| Teacher gate | `outputs/logs/f16_random_3wp_teacher_gate_summary.json` |
| Best GIF | `outputs/plots/f16_random_3wp_best_replay.gif` |
| Selected model | `outputs/models/f16_random_3wp_stage_01_selected_agent.zip` |
| Report | `outputs/logs/f16_random_3wp_stage_01_report.md` |

## Next Task

**F-16 Feasibility Spike** (after office demo verification):

- Inventory JSBSim F-16 model
- Smoke test load / engine / control signs
- 3D trajectory exploration
- No PPO initially
- No BVR initially

Backlog: `outputs/logs/next_task_f16_feasibility_spike.md`

## Klasör Yapısı

```
rl-sim-algo-benchmark/
├── src/
│   └── rl_benchmark_env/   # JSBSim + Gymnasium custom env
├── report/                 # Ana benchmark raporu
├── tables/                 # Kıyaslama matrisleri
├── scripts/                # Smoke test scriptleri
├── notes/                  # Kurulum logu ve kaynak referansları
├── requirements.txt
├── .venv/
└── README.md
```

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/rl_benchmark_env/guidance_adapter.py` | GuidanceAdapter, SimplePID + SafeGuidance adapters |
| `src/rl_benchmark_env/jsbsim_gym_env.py` | JSBSimGymEnv (surface + guidance modes) |
| `report/RL_Sim_Algorithm_Benchmark_v1.md` | Ana benchmark raporu |
| `tables/sim_environment_matrix.md` | Simülasyon ortamı kıyas matrisi |
| `tables/rl_algorithm_matrix.md` | RL algoritması kıyas matrisi |
| `notes/setup_log.md` | Kurulum ve ortam durumu |
| `notes/source_refs.md` | Kaynak ve referans listesi |
| `scripts/smoke_test_imports.py` | Import smoke test |
| `scripts/smoke_test_gym_sb3.py` | PPO smoke test (CartPole-v1) |
| `scripts/smoke_test_jsbsim_native.py` | JSBSim native smoke test |
| `scripts/smoke_test_jsbsim_gym_env.py` | JSBSim + Gymnasium env smoke test |
| `scripts/smoke_test_guidance_tracking_task.py` | Task-01 guidance tracking smoke test |
| `scripts/smoke_test_simple_pid_guidance_adapter.py` | SimplePID closed-loop smoke test |
| `scripts/smoke_test_airborne_initial_condition.py` | Airborne IC smoke test |
| `scripts/visualize_random_waypoint_tracking.py` | Task-02A waypoint trajectory viz |
| `scripts/diagnose_heading_response.py` | Heading response diagnosis |
| `scripts/sweep_simple_pid_heading_tuning.py` | SimplePID heading parameter sweep + waypoint rerun |
| `scripts/evaluate_safe_guidance_adapter.py` | SafeGuidanceAdapter heading + waypoint evaluation |
| `scripts/diagnose_energy_propulsion.py` | Task-02C energy/propulsion straight-level diagnosis |
| `scripts/diagnose_c172p_engine_start.py` | C172P engine start strategy diagnosis |
| `scripts/train_ppo_waypoint_demo.py` | Task-DEMO-01: PPO waypoint demo training |
| `scripts/evaluate_ppo_waypoint_demo.py` | Task-DEMO-01: PPO vs random eval + plots |
| `scripts/train_ppo_single_waypoint_demo.py` | Task-DEMO-02: easy single-waypoint PPO training |
| `scripts/evaluate_ppo_single_waypoint_demo.py` | Task-DEMO-02: PPO vs random eval + capture plots |
| `scripts/run_random_waypoint_training_campaign.py` | TASK-RL-01: curriculum PPO training campaign |
| `src/rl_benchmark_env/curriculum_config.py` | Campaign curriculum stage definitions |
| `src/rl_benchmark_env/jsbsim_waypoint_demo_env.py` | JSBSimWaypointDemoEnv (assisted guidance demo) |
| `requirements.txt` | Python bağımlılıkları |

## Çıktı Dosyaları (Task-02A)

| Dosya | Açıklama |
|---|---|
| `outputs/logs/random_waypoint_tracking.csv` | Step-by-step waypoint tracking log |
| `outputs/plots/random_waypoint_trajectory.png` | 2D top-down trajectory + waypoints |
| `outputs/plots/random_waypoint_distance.png` | Distance-to-waypoint zaman grafiği |

## Çıktı Dosyaları (SimplePID Tuning)

| Dosya | Açıklama |
|---|---|
| `outputs/logs/sweep_simple_pid_heading_tuning.csv` | 54-kombinasyon heading sweep sonuçları |
| `outputs/plots/best_simple_pid_heading_response.png` | En iyi parametre seti heading response |
| `outputs/plots/random_waypoint_trajectory_tuned_pid.png` | Tuned PID waypoint trajectory |
| `outputs/plots/random_waypoint_distance_tuned_pid.png` | Tuned PID distance-to-waypoint |

## Çıktı Dosyaları (SafeGuidanceAdapter)

| Dosya | Açıklama |
|---|---|
| `outputs/plots/safe_guidance_heading_response.png` | SafeGuidance heading response plot |
| `outputs/logs/random_waypoint_tracking_safe_guidance.csv` | SafeGuidance waypoint tracking log |
| `outputs/plots/random_waypoint_trajectory_safe_guidance.png` | SafeGuidance waypoint trajectory |
| `outputs/plots/random_waypoint_distance_safe_guidance.png` | SafeGuidance distance-to-waypoint |

## Çıktı Dosyaları (Task-02C Energy Diagnosis)

| Dosya | Açıklama |
|---|---|
| `outputs/logs/energy_propulsion_scenario_{A-F}.csv` | Per-scenario time series |
| `outputs/logs/energy_propulsion_summary.csv` | Scenario summary table |
| `outputs/plots/energy_propulsion_speed.png` | Speed comparison all scenarios |
| `outputs/plots/energy_propulsion_altitude.png` | Altitude comparison |
| `outputs/plots/energy_propulsion_pitch.png` | Pitch comparison |
| `outputs/plots/energy_propulsion_engine.png` | RPM / thrust comparison |

## Çıktı Dosyaları (Engine Start Fix)

| Dosya | Açıklama |
|---|---|
| `outputs/logs/engine_start_strategy_{A-D}.csv` | Per-strategy engine start time series |
| `outputs/logs/engine_start_summary.csv` | Strategy success summary |
| `outputs/plots/engine_start_rpm_thrust.png` | RPM/thrust comparison plot |

## Çıktı Dosyaları (Task-DEMO-01: JSBSim RL Waypoint Demo)

| Dosya | Açıklama |
|---|---|
| `outputs/models/ppo_waypoint_demo.zip` | Eğitilmiş PPO modeli |
| `outputs/logs/ppo_waypoint_training_summary.json` | Eğitim özeti + episode reward listesi |
| `outputs/logs/ppo_waypoint_eval.csv` | PPO evaluation (5 episode) |
| `outputs/logs/random_waypoint_demo_eval.csv` | Random baseline evaluation |
| `outputs/plots/ppo_waypoint_demo_trajectory_ep0.png` | Trajectory + waypoints + capture radius |
| `outputs/plots/ppo_waypoint_demo_distance_ep0.png` | Distance-to-waypoint zaman grafiği |
| `outputs/plots/ppo_waypoint_demo_training_curve.png` | Eğitim episode reward eğrisi |

## Çıktı Dosyaları (Task-DEMO-02: Easy Single Waypoint Capture)

| Dosya | Açıklama |
|---|---|
| `outputs/models/ppo_single_waypoint_demo.zip` | Eğitilmiş PPO modeli (single_easy) |
| `outputs/logs/ppo_single_waypoint_training_summary.json` | Eğitim özeti |
| `outputs/logs/ppo_single_waypoint_eval.csv` | PPO evaluation (10 episode) |
| `outputs/logs/random_single_waypoint_eval.csv` | Random baseline evaluation |
| `outputs/plots/ppo_single_waypoint_trajectory_best.png` | En iyi episode trajectory |
| `outputs/plots/ppo_single_waypoint_trajectory_worst.png` | En kötü episode trajectory |
| `outputs/plots/ppo_single_waypoint_distance_best.png` | Best episode distance grafiği |
| `outputs/plots/ppo_single_waypoint_training_curve.png` | Eğitim reward eğrisi |

## Çıktı Dosyaları (TASK-RL-01: Random Waypoint Campaign)

| Dosya | Açıklama |
|---|---|
| `outputs/models/random_waypoint_campaign/final_best.zip` | En iyi campaign modeli |
| `outputs/models/random_waypoint_campaign/stage_*_best.zip` | Stage checkpoint'leri |
| `outputs/logs/random_waypoint_campaign_summary.json` | Campaign özeti + süre metrikleri |
| `outputs/logs/random_waypoint_campaign_eval.csv` | PPO vs random eval geçmişi |
| `outputs/plots/random_waypoint_campaign_trajectory_best.png` | En iyi trajectory |
| `outputs/plots/random_waypoint_campaign_ppo_vs_random.png` | PPO vs random bar chart |

## Hızlı Başlangıç

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test_imports.py
python scripts/smoke_test_gym_sb3.py
python scripts/smoke_test_jsbsim_native.py
python scripts/smoke_test_jsbsim_gym_env.py
python scripts/smoke_test_guidance_tracking_task.py
python scripts/smoke_test_simple_pid_guidance_adapter.py
python scripts/smoke_test_airborne_initial_condition.py
python scripts/visualize_random_waypoint_tracking.py
python scripts/diagnose_heading_response.py
python scripts/sweep_simple_pid_heading_tuning.py
python scripts/evaluate_safe_guidance_adapter.py
python scripts/diagnose_energy_propulsion.py
python scripts/diagnose_c172p_engine_start.py
```

## Task-DEMO-01: JSBSim RL Waypoint Demo

JSBSim-backed assisted guidance ile PPO waypoint demo (production autopilot değil).

```powershell
# Eğitim (varsayılan 20k timestep; smoke için --timesteps 5000)
python scripts/train_ppo_waypoint_demo.py --timesteps 20000

# Evaluation (PPO + random baseline, trajectory/distance plotları)
python scripts/evaluate_ppo_waypoint_demo.py
```

## Task-DEMO-02: Easy Single Waypoint Capture

Kolay curriculum (`curriculum_mode=single_easy`): 1 waypoint, geniş capture radius, görsel capture kanıtı.

```powershell
python scripts/train_ppo_single_waypoint_demo.py --timesteps 50000
python scripts/evaluate_ppo_single_waypoint_demo.py
```

## TASK-RL-01: Random Waypoint RL Training Campaign

Curriculum-based PPO training: single_easy → single_medium → random_3wp → ...

```powershell
# Hızlı smoke campaign (~200k timestep)
python scripts/run_random_waypoint_training_campaign.py --quick

# Tam campaign (1M timestep budget)
python scripts/run_random_waypoint_training_campaign.py --max-total-timesteps 1000000
```

## TASK-RL-02: Make Random 3WP Learnable

Teacher baseline + PPO residual (teacher geçmeden PPO başlamaz).

```powershell
# Teacher baseline + otomatik learnability tuning (max 10 deneme)
python scripts/evaluate_teacher_random_3wp.py --episodes 20

# PPO residual training (teacher PASS sonrası)
python scripts/train_ppo_random_3wp_residual.py --timesteps 500000
python scripts/train_ppo_random_3wp_residual.py --quick   # 100k smoke

# PPO vs random vs teacher eval
python scripts/evaluate_ppo_random_3wp_residual.py --episodes 20
```

## TASK-RL-03: Train 3/3 Random 3WP PPO Residual Agent

3/3 capture hedefli ek eğitim campaign'i (`train_ppo_random_3wp_until_3of3.py`).

**Capture audit (2026-07-06):** Önceki 3/3 iddiası **INVALID**. `capture_radius_m=472.5` ile WP'ler başlangıç noktasından yakalanabiliyordu (~100 m path, fiziksel ziyaret yok). Strict eval (`capture_radius_m=150`): **0/3**, crash %100. Bkz. `scripts/audit_random_3wp_capture.py`, `scripts/evaluate_ppo_random_3wp_strict.py`.

```powershell
# İlk koşu (300k additional)
python scripts/train_ppo_random_3wp_until_3of3.py --max-additional-timesteps 300000 --eval-every 100000 --n-eval-episodes 20

# Devam koşusu (latest checkpoint + küçük env tuning)
python scripts/train_ppo_random_3wp_until_3of3.py --continue-from latest --max-additional-timesteps 1000000 --eval-every 100000 --n-eval-episodes 20 --enable-small-tuning

# Capture audit + strict eval
python scripts/audit_random_3wp_capture.py
python scripts/evaluate_ppo_random_3wp_strict.py --episodes 20
```

## TASK-DEMO-FINAL: Showable 3-Waypoint Flight Demo

JSBSim-backed assisted guidance + PPO residual demonstrator (`demo_3wp` modu).

```powershell
# 1) Teacher ile çalışan demo env doğrula
python scripts/find_demo_3wp_teacher_success.py

# 2) PPO residual eğit
python scripts/train_demo_3wp_agent.py --timesteps 200000

# 3) Tek komut inference + replay
python scripts/run_demo_3wp_inference.py
```

**Demo notları:** `curriculum_mode=demo_3wp`, `capture_radius_m=200` (L1 ease sonrası 220 m), sabit waypoint sahnesi + reproducible seed. Production autopilot değil.

## TASK-DEMO-FINAL-2: Randomized 3-Waypoint Demo

JSBSim-backed assisted guidance + PPO residual; her episode farklı random waypoint seti (`demo_3wp_randomized`).

```powershell
# 1) Quick fine-tune (warm-start: demo_3wp_agent.zip)
python scripts/train_demo_3wp_randomized_agent.py --quick --timesteps 100000

# 2) Eval (30 ep × PPO / random / teacher)
python scripts/evaluate_demo_3wp_randomized_agent.py

# 3) mean captured >= 2.0 ise full continue
python scripts/train_demo_3wp_randomized_agent.py --timesteps 300000 --continue-from latest

# 4) Multi replay (5 adet GIF + trajectory)
python scripts/generate_demo_3wp_randomized_replays.py --num-replays 5 --max-attempts 50
```

**Randomized notları:** `capture_radius_m=220`, per-WP y aralıkları, heading offset ±8°, inference sırasında `model.predict()` zorunlu. Sabit `demo_3wp` sahnesi değiştirilmedi.

## TASK-RL-RANDOMIZED-STRATEGY: Staged Random 3WP + Strategy Optimization

Teacher-gated 3 aşamalı curriculum (`easy` → `medium` → `full`) + reward/guidance strategy search.

```powershell
# Teacher + strategy per stage
python scripts/find_randomized_3wp_teacher_success.py --stage easy --seeds 20
python scripts/search_randomized_3wp_strategy.py --stage easy --max-configs 12

# Full campaign (önerilen)
python scripts/run_randomized_3wp_campaign.py --stages easy,medium,full --quick-train

# Manuel stage döngüsü (easy_northbound dahil)
python scripts/train_randomized_3wp_stage.py --stage easy_northbound --quick
python scripts/evaluate_randomized_3wp_stage.py --stage easy_northbound
python scripts/generate_randomized_3wp_replays.py --stage easy_northbound --num-replays 5 --max-attempts 100
```

**Not:** Teacher gate geçilmezse `--force-train` ile best-effort PPO çalıştırılabilir (repair sonrası önerilmez). Sabit `demo_3wp` dokunulmaz.

## TASK-RL-RANDOMIZED-TEACHER-REPAIR: Diagnostic + Bearing Audit

Teacher gate PASS olmadan PPO yok. Bearing convention audit → decision rules → northbound curriculum → guidance tune.

```powershell
python scripts/diagnose_randomized_teacher_guidance.py --seeds 5
python scripts/tune_randomized_teacher_guidance.py --stage easy_northbound --focused
python scripts/run_teacher_repair_campaign.py
```

**Sonuç (2026-07-07):** Bearing formülü doğru; teacher gate FAIL (WP geçiş crash). PPO atlandı. Rapor: `outputs/logs/teacher_repair_final_report.md`

## TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR

WP1 sonrası stabilite onarımı: forensic analiz → hidden instability testleri → stability sweep → teacher gate → conditional PPO.

```powershell
python scripts/analyze_multiwp_capture_to_crash.py
python scripts/diagnose_teacher_stability.py --seeds 5
python scripts/tune_multiwp_teacher_stability.py --focused
python scripts/run_multiwp_stability_repair.py --quick-sweep
```

**Sonuç (2026-07-07):** Kök neden `low_speed` (WP1 capture ~60 step sonra). Teacher gate FAIL. PPO atlandı. Rapor: `outputs/logs/multiwp_teacher_stability_repair_report.md`

## TASK-RL-ENERGY-AWARE-TEACHER-REPAIR

Stall/low-speed kök nedeni: enerji diagnostic → `EnergyAwareDemoGuidanceAdapter` → test/tune → teacher gate → conditional PPO.

```powershell
python scripts/diagnose_teacher_energy_management.py --seeds 5
python scripts/test_energy_aware_teacher.py --seeds 5
python scripts/tune_energy_aware_teacher.py --focused --max-configs 18
python scripts/find_randomized_3wp_teacher_success.py --stage easy_northbound --seeds 20 --energy-aware
python scripts/run_energy_aware_teacher_repair.py --quick-tune
```

**Sonuç (2026-07-07):** Kök neden `excessive_pitch_up`. Energy-aware adapter iyileşme sağlamadı. Teacher gate FAIL (crash ~95%). PPO atlandı. Rapor: `outputs/logs/energy_aware_teacher_repair_report.md`

## TASK-RL-ENERGY-AWARE-HARD-REPAIR

Adapter engagement audit → `AirspeedFirstGuidanceAdapter` (elevator sign fix) → teacher gate → PPO.

```powershell
python scripts/audit_energy_adapter_engagement.py
python scripts/test_airspeed_first_teacher.py --seeds 5
python scripts/tune_airspeed_first_teacher.py --focused
python scripts/find_randomized_3wp_teacher_success.py --stage easy_northbound --seeds 20 --airspeed-first
python scripts/run_airspeed_first_teacher_repair.py
```

**Sonuç (2026-07-08):** Audit ENGAGED; kök fix c172p elevator sign + pitch emergency. Teacher gate **PASS** (mean 3.0, crash 0%). PPO trained (mean 2.93, 3/3 replays). Rapor: `outputs/logs/airspeed_first_teacher_repair_report.md`

## Current Best Result — Randomized 3WP Full

**Final verdict:** `FULL_PPO_PASS` — AirspeedFirst teacher + PPO residual, randomized full stage.

```powershell
python scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first
python scripts/generate_randomized_3wp_replays.py --stage full --num-replays 5 --max-attempts 150 --airspeed-first
python scripts/audit_randomized_full_replays.py
python scripts/run_randomized_full_final_audit_and_package.py
```

**Demo package:** `outputs/demo_package_randomized_3wp_full/`

**Gösterilecek dosyalar:**
- `outputs/demo_package_randomized_3wp_full/randomized_3wp_full_replay_01.gif`
- `outputs/demo_package_randomized_3wp_full/DEMO_README.md`

**Next:** F-16 Feasibility Spike — `outputs/logs/next_task_f16_feasibility_spike.md`

## Current Best Result (Randomized 3WP — staged)

| Stage | Policy | mean_captured | crash_rate | 3/3 replays | Model |
|---|---|---|---|---|---|
| easy_northbound | Teacher | 3.0 | 0% | — | — |
| easy_northbound | PPO residual | 2.93 | 0% | 3/3 | `outputs/models/randomized_3wp_easy_northbound_agent.zip` |

**Demonstrator:** AirspeedFirst teacher + PPO residual (`--airspeed-first`). Sabit `demo_3wp` bozulmadı.

**Replay GIFs:**
- `outputs/plots/randomized_3wp_easy_northbound_replay_01.gif`
- `outputs/plots/randomized_3wp_easy_northbound_replay_02.gif`
- `outputs/plots/randomized_3wp_easy_northbound_replay_03.gif`

**Medium/Full campaign:**
```powershell
python scripts/run_randomized_medium_full_airspeed_first.py
```

**Sonuç (2026-07-08):** Medium teacher PASS (2.70) → PPO PASS (2.63, 5/5 replay). Full teacher PASS (2.35) → PPO PASS (2.30, 5/5 replay). Verdict: `FULL_PPO_PASS`. Rapor: `outputs/logs/randomized_medium_full_airspeed_first_report.md`


| Test | Sonuç |
|---|---|
| RL stack smoke test | PASS |
| JSBSim native smoke test | PASS |
| JSBSim + Gymnasium custom env smoke test | PASS |
| Task-01 guidance tracking smoke test | PASS |
| SimplePIDGuidanceAdapter closed-loop smoke test | PASS |
| Airborne initial condition smoke test | PASS |
| Task-02A random waypoint visualization | PASS |
| Heading response diagnosis | PASS |
| SimplePID heading tuning sweep | PARTIAL |
| SafeGuidanceAdapter evaluation | FAIL (crash) / PARTIAL (waypoint mesafe) |
| Task-02C energy/propulsion diagnosis | PARTIAL (root cause: engine mapping) |
| C172P engine start fix | PARTIAL (engine PASS / sustained flight FAIL) |
| Task-DEMO-01 JSBSim RL waypoint demo | PASS (pipeline); PARTIAL (0/3 waypoint capture) |
| Task-DEMO-02 easy single waypoint capture | PASS (100% capture; assisted guidance demo) |
| TASK-RL-01 random waypoint campaign | PARTIAL (single_easy PASS; multi-WP FAIL) |
| TASK-RL-02 random 3WP learnable | PASS (teacher 2/3; PPO residual 2/3) |
| TASK-RL-03 random 3WP 3/3 training | **INVALID** (inflated capture radius; strict 150 m → 0/3) |
| TASK-DEMO-FINAL showable 3WP demo | **PASS** (teacher + inference 3/3, GIF/plot) |

## Durum

- [x] Rapor iskeleti
- [x] Sim ortamı benchmark matrisi (ilk adaylar)
- [x] RL algoritma matrisi dolduruldu
- [x] Python ortamı ve smoke test
- [x] JSBSim native smoke test
- [x] JSBSim + Gymnasium custom env smoke test
- [x] Rapor Bölüm 7 (Önerilen Mimari) dolduruldu
- [x] Rapor Bölüm 8 (Deney Planı) dolduruldu
- [x] Source refs updated (`notes/source_refs.md`)
- [x] Sim matrix risk notes updated (`tables/sim_environment_matrix.md`)
- [x] Guidance adapter + Task-01 tracking smoke test
- [x] SimplePIDGuidanceAdapter closed-loop control
- [x] Airborne initial condition (3000 ft / 100 kts)
- [x] Task-02A random waypoint visualization
- [x] Heading response diagnosis
- [x] SimplePID configurable params + PD damping
- [x] SimplePID heading tuning sweep (PARTIAL — heading OK, crash FAIL)
- [x] SafeGuidanceAdapter (rate limit + recovery mode)
- [x] SafeGuidanceAdapter evaluation (FAIL crash-free / PARTIAL WP1 mesafe)
- [x] Task-02C energy/propulsion diagnosis (engine rpm=0; throttle etkisiz)
- [x] C172P engine start fix (`auto_start_engine=True`, magneto+starter)
- [x] Task-DEMO-01: JSBSim RL Waypoint Demo (PPO train + eval + plots)
- [x] Task-DEMO-02: Easy Single Waypoint Capture (PPO + capture plots)
- [x] TASK-RL-01: Random Waypoint RL Training Campaign
- [x] TASK-RL-02: Make Random 3WP Learnable (teacher + PPO residual)
- [x] TASK-RL-03: Train 3/3 Random 3WP PPO Residual Agent
- [x] TASK-DEMO-FINAL: Showable 3-Waypoint Flight Demo
- [ ] Straight-level trim / sustained flight (sonraki adım)
