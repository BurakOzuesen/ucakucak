"""Smoke test for airborne initial conditions at reset."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv


def main() -> int:
    print("=== Airborne Initial Condition Smoke Test ===")

    env = JSBSimGymEnv(
        control_mode="guidance",
        init_altitude_ft=3000.0,
        init_speed_kts=100.0,
        init_heading_deg=0.0,
        max_steps=20,
    )

    try:
        obs, info = env.reset()
        post_ic = info["post_ic_state"]
        print(f"[reset] observation={obs}")
        print(
            f"[reset] altitude_ft={post_ic['altitude_ft']:.2f} "
            f"speed_kts={post_ic['speed_kts']:.2f} "
            f"heading_deg={post_ic['heading_deg']:.2f}"
        )
        print(
            f"[reset] roll_rad={post_ic['roll_rad']:.4f} "
            f"pitch_rad={post_ic['pitch_rad']:.4f}"
        )
        if info.get("property_warnings"):
            print(f"[reset] warnings={info['property_warnings']}")

        zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
        for step_idx in range(1, 21):
            obs, _, terminated, truncated, info = env.step(zero_action)
            if step_idx % 5 == 0 or step_idx == 1:
                print(
                    f"[step {step_idx}] alt={obs[0]:.2f} spd={obs[1]:.2f} "
                    f"hdg={math.degrees(obs[4]) % 360:.2f}"
                )
            if any(math.isnan(float(v)) for v in obs):
                print(f"[FAIL] NaN detected at step {step_idx}")
                return 1
            if terminated or truncated:
                break

        print("Airborne initial condition smoke test completed")
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
