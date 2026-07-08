# Office Setup Checklist

C172 randomized full 3WP demonstrator — office PC quick start.

## 1. Clone / pull repo

```powershell
git clone <repo-url> rl-sim-algo-benchmark
cd rl-sim-algo-benchmark
git pull
```

If `outputs/` is gitignored, extract handoff zip into repo root:

```powershell
Expand-Archive -Path outputs\remote_handoff_c172_randomized_3wp.zip -DestinationPath . -Force
```

(Or copy zip from shared drive first.)

## 2. Create venv

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `requirements.txt` is incomplete:

```powershell
python -m pip install -r requirements_frozen_remote.txt
```

## 3. Smoke tests

```powershell
.venv\Scripts\python.exe scripts\smoke_test_jsbsim_native.py
.venv\Scripts\python.exe scripts\smoke_test_jsbsim_gym_env.py
.venv\Scripts\python.exe scripts\smoke_test_imports.py
```

Other available smoke scripts: `smoke_test_gym_sb3.py`, `smoke_test_guidance_tracking_task.py`, `smoke_test_simple_pid_guidance_adapter.py`, `smoke_test_airborne_initial_condition.py`.

## 4. Demo verification

```powershell
.venv\Scripts\python.exe scripts\audit_randomized_full_replays.py
.venv\Scripts\python.exe scripts\evaluate_randomized_3wp_stage.py --stage full --airspeed-first --episodes 30 --model outputs/models/randomized_3wp_full_agent.zip --output-suffix office_smoke
```

Expected audit: **PASS**, valid 3/3 count **5**.

## 5. Open demo artifacts

```powershell
start outputs\demo_package_randomized_3wp_full\DEMO_README.md
start outputs\demo_package_randomized_3wp_full\randomized_3wp_full_replay_01.gif
```

## 6. Expected result

- Replay audit **PASS**
- Valid 3/3 replay count **5**
- No crash (audit + prior 100ep eval)
- Model path exists: `outputs/models/randomized_3wp_full_agent.zip`
- Demo package opens with GIFs and `DEMO_README.md`

## 7. If model/GIF missing

- Copy/extract `outputs/remote_handoff_c172_randomized_3wp.zip`
- Do **not** retrain immediately — use handoff artifacts first
- See `REPO_UPLOAD_GUIDANCE.md` for what git may not transfer

## 8. Next task

Read `outputs/logs/next_task_f16_feasibility_spike.md` after demo verification.
