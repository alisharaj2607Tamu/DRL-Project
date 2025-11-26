import gym
import rl_portfolio_management.environments

env = gym.make("CryptoPortfolioMLP-v0")
print("Action space:", env.action_space)
print("Observation keys:", env.reset().keys())
