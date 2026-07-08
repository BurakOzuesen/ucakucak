# JSBSim 3-Waypoint Demo Summary

## One-line answer

Evet — JSBSim-backed assisted guidance + RL residual ajan ile 3 waypoint takip eden demo üretildi.

## What to run

```powershell
python scripts/find_demo_3wp_teacher_success.py
python scripts/train_demo_3wp_agent.py --timesteps 200000
python scripts/run_demo_3wp_inference.py
```

## Artifacts

| Artifact | Path |
|---|---|
| Model | `outputs/models/demo_3wp_agent.zip` |
| Demo config | `outputs/logs/demo_3wp_env_config.json` |
| Inference trajectory | `outputs/plots/demo_3wp_inference_trajectory.png` |
| Inference replay GIF | `outputs/plots/demo_3wp_inference_replay.gif` |
| Annotated summary | `outputs/plots/demo_3wp_success_annotated.png` |
| Teacher reference GIF | `outputs/plots/demo_3wp_teacher_success_replay.gif` |
| Inference trace | `outputs/logs/demo_3wp_inference_trace.csv` |

## Results

| Metric | Value |
|---|---|
| Teacher 3/3 | yes (seed=2) |
| Inference captured | **3/3** |
| Capture radius | 220 m (demo mode) |
| Episode length | 1312 steps |
| Final distance | 218.6 m |

## Caveat

Bu production autopilot değil; demo / demonstrator. `demo_3wp` modu assisted guidance + küçük residual düzeltmeler kullanır; strict benchmark kriterleri uygulanmaz.
