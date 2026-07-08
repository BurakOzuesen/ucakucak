# Reproduce Commands — Randomized 3WP Full Demo

## Prerequisites

```powershell
cd rl-sim-algo-benchmark
.venv\Scripts\python.exe -m pip install -e .
```

## Teacher gate (no training)

```powershell
.venv\Scripts\python.exe scripts/find_randomized_3wp_teacher_success.py --stage full --seeds 20 --airspeed-first
```

## Train (already completed — do not re-run unless retraining)

```powershell
.venv\Scripts\python.exe scripts/train_randomized_3wp_stage.py --stage full --timesteps 300000 --airspeed-first --warm-start outputs/models/randomized_3wp_medium_agent.zip
```

## Evaluate

```powershell
.venv\Scripts\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first
.venv\Scripts\python.exe scripts/evaluate_randomized_3wp_stage.py --stage full --airspeed-first --episodes 100 --model outputs/models/randomized_3wp_full_agent.zip --output-suffix final_100ep
```

## Generate replays

```powershell
.venv\Scripts\python.exe scripts/generate_randomized_3wp_replays.py --stage full --num-replays 5 --max-attempts 150 --airspeed-first
```

## Audit

```powershell
.venv\Scripts\python.exe scripts/audit_randomized_full_replays.py
```

## Package

```powershell
.venv\Scripts\python.exe scripts/package_randomized_3wp_full_demo.py
```
