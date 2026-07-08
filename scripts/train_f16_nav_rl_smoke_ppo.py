"""Tiny PPO smoke training for F-16 nav RL env."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from stable_baselines3 import PPO  # noqa: E402

from f16_nav_rl_config import get_ppo_smoke_params, load_f16_nav_rl_config  # noqa: E402
from rl_benchmark_env import F16NavRLEnv  # noqa: E402

MODEL_PATH = ROOT / "outputs" / "models" / "f16_nav_rl_smoke_ppo_agent.zip"
SUMMARY_PATH = ROOT / "outputs" / "logs" / "f16_nav_rl_smoke_train_summary.json"


def main() -> int:
    cfg = load_f16_nav_rl_config()
    ppo_cfg = get_ppo_smoke_params(cfg)
    timesteps = int(ppo_cfg.get("total_timesteps", 5000))

    env = F16NavRLEnv(config_dict=cfg)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=timesteps)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    env.close()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_timesteps": timesteps,
        "model_path": str(MODEL_PATH),
        "verdict": "F16_NAV_RL_SMOKE_PPO_TRAIN_OK",
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"=== F-16 Nav RL PPO Smoke Train ===\nModel: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
