# Environment Snapshot — Remote Workstation

Captured at handoff package creation.

| Item | Value |
|---|---|
| OS | Windows 10.0.26200 (win32) |
| Python | 3.12.7 |
| JSBSim | 1.3.1 |
| Stable-Baselines3 | 2.9.0 |
| Gymnasium | 1.3.0 |
| PyTorch | 2.12.1+cpu |
| Repo path | `c:\Users\brkoz\Workspace\rl-sim-algo-benchmark` |
| Venv path | `c:\Users\brkoz\Workspace\rl-sim-algo-benchmark\.venv` |
| Run date/time | 2026-07-08 (remote handoff) |

## Pip freeze

Full package list: `requirements_frozen_remote.txt` (repo root).

## Reproduce venv (office)

```powershell
cd rl-sim-algo-benchmark
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# fallback if needed:
python -m pip install -r requirements_frozen_remote.txt
```

## Notes

- JSBSim Python bindings used via `jsbsim` package; aircraft data from JSBSim install.
- Training/eval run on CPU (`torch 2.12.1+cpu`).
- Demo artifacts depend on `outputs/models/randomized_3wp_full_agent.zip` — transfer via handoff zip if gitignored.
