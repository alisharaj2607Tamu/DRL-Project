import gym
import numpy as np

class NormalizePortfolioAction(gym.ActionWrapper):
    """
    Converts raw agent actions into valid portfolio weights:
    - clip negatives to 0
    - if all zeros → fallback to cash
    - renormalize to sum to 1
    """

    def action(self, action):
        action = np.array(action, dtype=np.float32)

        # Remove negatives
        action = np.maximum(action, 0.0)

        # If everything is zero, fallback to cash
        if action.sum() == 0:
            action = np.zeros_like(action)
            action[0] = 1.0
            return action

        # Normalize to sum == 1
        action /= action.sum()

        return action
