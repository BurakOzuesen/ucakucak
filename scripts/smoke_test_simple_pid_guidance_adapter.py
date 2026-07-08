"""Smoke test for SimplePIDGuidanceAdapter closed-loop control."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl_benchmark_env import JSBSimGymEnv, SimplePIDGuidanceAdapter

AIRBORNE_IC = {
    "init_altitude_ft": 3000.0,
    "init_speed_kts": 100.0,
    "init_heading_deg": 0.0,
}


def main() -> int:
    print("=== SimplePIDGuidanceAdapter Smoke Test (Airborne IC) ===")

    probe = JSBSimGymEnv(control_mode="guidance", max_steps=100, **AIRBORNE_IC)
    _, info = probe.reset()
    base_alt = info["current_altitude_ft"]
    base_speed = info["current_speed_kts"]
    base_heading = info["current_heading_deg"]
    probe.close()

    target_alt = base_alt + 100.0
    target_speed = base_speed + 10.0
    target_heading = (base_heading + 15.0) % 360.0

    print(
        f"[reset] base alt={base_alt:.2f} spd={base_speed:.2f} hdg={base_heading:.2f}"
    )
    print(
        f"[targets] altitude={target_alt:.2f} speed={target_speed:.2f} "
        f"heading={target_heading:.2f}"
    )

    env = JSBSimGymEnv(
        control_mode="guidance",
        guidance_adapter=SimplePIDGuidanceAdapter(),
        max_steps=100,
        target_altitude_ft=target_alt,
        target_speed_kts=target_speed,
        target_heading_deg=target_heading,
        **AIRBORNE_IC,
    )

    rewards: list[float] = []
    initial_errors: dict[str, float] = {}
    final_errors: dict[str, float] = {}

    try:
        _, info = env.reset()
        initial_errors = {
            "heading": abs(info["heading_error_deg"]),
            "altitude": abs(info["altitude_error_ft"]),
            "speed": abs(info["speed_error_kts"]),
        }
        print(
            f"[reset] alt={info['current_altitude_ft']:.2f} "
            f"spd={info['current_speed_kts']:.2f} "
            f"hdg={info['current_heading_deg']:.2f}"
        )

        zero_action = np.zeros(env.action_space.shape, dtype=np.float32)

        for step_idx in range(1, 101):
            _, reward, terminated, truncated, info = env.step(zero_action)
            rewards.append(reward)
            adapter = info["guidance_adapter_info"]

            if step_idx % 10 == 0 or step_idx == 1:
                print(
                    f"[step {step_idx}] "
                    f"alt={info['current_altitude_ft']:.2f} "
                    f"spd={info['current_speed_kts']:.2f} "
                    f"hdg={info['current_heading_deg']:.2f} | "
                    f"err_hdg={info['heading_error_deg']:.2f} "
                    f"err_alt={info['altitude_error_ft']:.2f} "
                    f"err_spd={info['speed_error_kts']:.2f} | "
                    f"ail={adapter['aileron_cmd']:.3f} "
                    f"elev={adapter['elevator_cmd']:.3f} "
                    f"thr={adapter['throttle_cmd']:.3f} | "
                    f"reward={reward:.4f}"
                )

            if terminated or truncated:
                break

        final_errors = {
            "heading": abs(info["heading_error_deg"]),
            "altitude": abs(info["altitude_error_ft"]),
            "speed": abs(info["speed_error_kts"]),
        }

        print(f"[summary] mean_reward={np.mean(rewards):.4f}")
        print(f"[summary] initial_errors={initial_errors}")
        print(f"[summary] final_errors={final_errors}")
        print(
            f"[summary] fdm_command_applied={info['guidance_adapter_info']['fdm_command_applied']}"
        )
        print("SimplePIDGuidanceAdapter smoke test completed")
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
