"""Gymnasium + Stable-Baselines3 PPO smoke test."""

import gymnasium as gym
from stable_baselines3 import PPO


def main() -> None:
    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=100)
    print("PPO smoke test completed")
    env.close()


if __name__ == "__main__":
    main()
