"""Smoke test for JSBSimGymEnv surface and guidance control modes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv


def run_mode(control_mode: str, steps: int = 10) -> None:
    print(f"=== JSBSimGymEnv smoke test: {control_mode} ===")
    env = JSBSimGymEnv(control_mode=control_mode, max_steps=steps)
    try:
        obs, info = env.reset()
        print(f"[{control_mode}] reset PASS")
        print(f"[{control_mode}] observation_shape={obs.shape}")
        print(f"[{control_mode}] action_shape={env.action_space.shape}")
        print(f"[{control_mode}] obs[:3]={obs[:3]}")

        for step_idx in range(1, steps + 1):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            obs_preview = obs[:3]
            line = (
                f"[{control_mode}] step={step_idx} reward={reward} "
                f"terminated={terminated} truncated={truncated} obs[:3]={obs_preview}"
            )
            print(line)
            if control_mode == "guidance":
                adapter_info = info.get("guidance_adapter_info", {})
                print(f"[{control_mode}] guidance_adapter_info={adapter_info}")
            if terminated or truncated:
                break

        print(f"[{control_mode}] mode smoke test completed")
    finally:
        env.close()


def main() -> int:
    run_mode("surface", steps=10)
    run_mode("guidance", steps=10)
    print("JSBSimGymEnv smoke test completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
