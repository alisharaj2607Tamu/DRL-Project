import gym
import numpy as np

import rl_portfolio_management.environments  # registers envs
from rl_portfolio_management.agents.tabular_q import DoubleQAgent


def train_double_q(
    num_episodes: int = 50,
    max_steps_per_episode: int = 256,
):
    env = gym.make("CryptoPortfolioDiscrete-v0")
    n_assets = env.action_space.nvec.shape[0]

    agent = DoubleQAgent(
        n_assets=n_assets,
        gamma=0.99,
        alpha=0.1,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.97,
        K=3,
    )

    episode_returns = []

    for ep in range(num_episodes):
        obs = env.reset()
        state = agent.obs_to_state(obs)
        ep_return = 0.0

        for t in range(max_steps_per_episode):
            action_idx, action_vec = agent.select_action(state)
            obs_next, reward, done, info = env.step(action_vec)
            next_state = agent.obs_to_state(obs_next)

            agent.update(state, action_idx, reward, next_state, done)

            state = next_state
            ep_return += reward
            if done:
                break

        agent.decay_epsilon()
        episode_returns.append(ep_return)

        print(
            f"[DoubleQ] Episode {ep+1:03d} | "
            f"Return={ep_return:.6f} | "
            f"epsilon={agent.epsilon:.3f} | "
            f"Q1-states={len(agent.Q1)} | Q2-states={len(agent.Q2)}"
        )

    env.close()
    return episode_returns, agent


if __name__ == "__main__":
    returns, agent = train_double_q(
        num_episodes=50,
        max_steps_per_episode=256,
    )
    print("Double Q training finished.")
    print(f"Mean return over last 10 episodes: {np.mean(returns[-10:]):.6f}")
