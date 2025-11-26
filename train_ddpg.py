import gym
import rl_portfolio_management.environments
from stable_baselines3 import DDPG
from rl_portfolio_management.environments.action_wrappers import NormalizePortfolioAction

base_env = gym.make("CryptoPortfolioMLP-v0")
env = NormalizePortfolioAction(base_env)

model = DDPG(
    "MultiInputPolicy",
    env,
    learning_rate=1e-3,
    batch_size=256,
    verbose=1,
)

model.learn(total_timesteps=50_000)
model.save("ddpg_portfolio")

env.close()

print("DDPG training finished!")
