import gym
import rl_portfolio_management.environments  # registers envs
import numpy as np

env = gym.make("CryptoPortfolioDiscrete-v0")
obs = env.reset()

print("Obs keys:", obs.keys())
print("History shape:", obs["history"].shape)
print("Weights shape:", obs["weights"].shape)

for t in range(5):
    # Sample a random discrete action: for each asset in {0,1,2}
    a = env.action_space.sample()
    obs, reward, done, info = env.step(a)
    print(f"t={t}, reward={reward:.6f}, w[0:4]={obs['weights'][:4]}")
