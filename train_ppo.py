import gym
import rl_portfolio_management.environments
from stable_baselines3 import PPO
from rl_portfolio_management.environments.action_wrappers import NormalizePortfolioAction

base_env = gym.make("CryptoPortfolioMLP-v0")
env = NormalizePortfolioAction(base_env)

model = PPO(
    "MultiInputPolicy",
    env,
    verbose=1,
    n_steps=128,
    batch_size=128,
    learning_rate=3e-4,
)

model.learn(total_timesteps=50_000)
model.save("ppo_portfolio")

env.close()

print("PPO training finished!")
