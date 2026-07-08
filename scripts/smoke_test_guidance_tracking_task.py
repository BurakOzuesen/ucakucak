"""Smoke test for Task-01: heading / altitude / speed target tracking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv


def main() -> int:
    print("=== Task-01: Guidance Tracking Smoke Test ===")

    probe = JSBSimGymEnv(control_mode="guidance", max_steps=50)
    obs, info = probe.reset()
    current_altitude = info["current_altitude_ft"]
    current_speed = info["current_speed_kts"]
    current_heading = info["current_heading_deg"]
    probe.close()

    print(f"[reset] current_altitude_ft={current_altitude:.4f}")
    print(f"[reset] current_speed_kts={current_speed:.4f}")
    print(f"[reset] current_heading_deg={current_heading:.4f}")

    target_altitude = current_altitude + 100.0
    target_speed = current_speed + 5.0
    target_heading = (current_heading + 10.0) % 360.0

    print(f"[targets] altitude={target_altitude:.4f} speed={target_speed:.4f} heading={target_heading:.4f}")

    env = JSBSimGymEnv(
        control_mode="guidance",
        max_steps=50,
        target_altitude_ft=target_altitude,
        target_speed_kts=target_speed,
        target_heading_deg=target_heading,
    )

    rewards: list[float] = []
    try:
        obs, info = env.reset()
        print(f"[env] observation_shape={obs.shape}")
        print(f"[env] action_shape={env.action_space.shape}")

        for step_idx in range(1, 51):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)

            if step_idx % 10 == 0 or step_idx == 1:
                print(
                    f"[step {step_idx}] "
                    f"heading_error_deg={info['heading_error_deg']:.4f} "
                    f"altitude_error_ft={info['altitude_error_ft']:.4f} "
                    f"speed_error_kts={info['speed_error_kts']:.4f} "
                    f"reward={reward:.4f}"
                )

            if terminated or truncated:
                break

        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        print(f"[summary] mean_reward={mean_reward:.4f}")
        print(
            f"[summary] final heading_error_deg={info['heading_error_deg']:.4f} "
            f"altitude_error_ft={info['altitude_error_ft']:.4f} "
            f"speed_error_kts={info['speed_error_kts']:.4f}"
        )
        print(
            f"[summary] truncated={truncated} steps={info['step_count']} "
            f"adapter={info['guidance_adapter_info']['adapter']}"
        )
        print("Guidance tracking task smoke test completed")
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
