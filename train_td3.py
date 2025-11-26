import gym
import rl_portfolio_management.environments
from stable_baselines3 import TD3
from rl_portfolio_management.environments.action_wrappers import NormalizePortfolioAction

base_env = gym.make("CryptoPortfolioMLP-v0")
env = NormalizePortfolioAction(base_env)

model = TD3(
    "MultiInputPolicy",
    env,
    learning_rate=1e-3,
    batch_size=256,
    verbose=1,
)

model.learn(total_timesteps=50_000)
model.save("td3_portfolio")

env.close()

print("TD3 training finished!")
