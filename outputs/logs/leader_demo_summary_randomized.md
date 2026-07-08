# JSBSim Randomized 3-Waypoint Demo Summary

## One-line answer

Random waypoint setlerinde assisted guidance + PPO residual pipeline çalıştı; 100k quick fine-tune sonrası kısmi capture (en iyi 2/3) üretildi, tam 3/3 henüz yok.

## What to run

```powershell
python scripts/train_demo_3wp_randomized_agent.py --quick --timesteps 100000
python scripts/evaluate_demo_3wp_randomized_agent.py
python scripts/generate_demo_3wp_randomized_replays.py --num-replays 5 --max-attempts 50
```

## Artifacts

| Artifact | Path |
|---|---|
| Model | `outputs/models/demo_3wp_randomized_agent.zip` |
| Training summary | `outputs/logs/demo_3wp_randomized_training_summary.json` |
| Eval summary | `outputs/logs/demo_3wp_randomized_eval_summary.json` |
| Replay manifest | `outputs/logs/demo_3wp_randomized_replay_manifest.json` |
| Best replay GIF | `outputs/plots/demo_3wp_randomized_replay_01.gif` |
| Best replay trajectory | `outputs/plots/demo_3wp_randomized_replay_01_trajectory.png` |

## Results (quick 100k fine-tune)

| Metric | PPO | Teacher | Random |
|---|---|---|---|
| Mean captured | **0.67** / 3 | 0.87 / 3 | 0.87 / 3 |
| Success rate 3/3 | 0% | 0% | 0% |
| Crash rate | 100% | 97% | 97% |

| Replay | Value |
|---|---|
| 3/3 replays (50 attempts) | **0 / 5** |
| Best partial replay | **2/3** (seed=5007, slot 01) |
| Full 300k train | Skipped (quick eval mean < 2.0) |

## Verdict: **FAIL** (acceptance mapping)

| Kriter | Sonuç |
|---|---|
| PPO mean captured ≥ 2.0 | **FAIL** (0.67) |
| ≥1 adet 3/3 replay | **FAIL** (0) |
| Pipeline + artifacts | **PASS** |

## Caveat

Randomized mod, sabit `demo_3wp` sahnesinden daha zor; teacher bile bu WP aralıklarında tutarlı 3/3 vermiyor. NaN-safe training wrapper eklendi; daha uzun eğitim veya curriculum ease gerekebilir. Production autopilot değil.
