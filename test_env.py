import gym
import rl_portfolio_management.environments

env = gym.make('CryptoPortfolioMLP-v0')
state = env.reset()
print(state.keys())
