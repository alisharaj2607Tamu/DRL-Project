import gym
import numpy as np
from stable_baselines3 import PPO, DDPG, TD3
import rl_portfolio_management.environments
from rl_portfolio_management.environments.action_wrappers import NormalizePortfolioAction



def evaluate(model_path, algo):
    base_env = gym.make("CryptoPortfolioMLP-v0")
    env = NormalizePortfolioAction(base_env)
    model = algo.load(model_path)
    obs = env.reset()

    rets = []
    for _ in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        rets.append(reward)
        if done:
            obs = env.reset()

    print(model_path, "mean reward:", np.mean(rets))

evaluate("ppo_portfolio", PPO)
evaluate("ddpg_portfolio", DDPG)
evaluate("td3_portfolio", TD3)
