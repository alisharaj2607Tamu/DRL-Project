import gym
import numpy as np
from gym import spaces


class DiscretePortfolioEnv(gym.Env):
    """
    Discrete wrapper around the continuous CryptoPortfolio* envs.

    - Action space: MultiDiscrete([3] * n_assets)
      Each entry in {0, 1, 2} → {-Δ, 0, +Δ} adjustment to that asset's weight.
    - We take the previous weights, apply adjustments, clip at 0, then
      renormalize to sum to 1 and pass to the underlying env.
    """

    metadata = {"render.modes": ["human", "notebook"]}

    def __init__(self, base_spec_id="CryptoPortfolioMLP-v0", delta=0.05):
        super().__init__()

        # Create the underlying continuous env
        self.base_spec_id = base_spec_id
        self.delta = float(delta)
        self.env = gym.envs.spec(base_spec_id).make()

        # Number of assets = dimension of continuous action space
        assert isinstance(self.env.action_space, spaces.Box), \
            "Base portfolio env must have Box action_space"
        self.n_assets = self.env.action_space.shape[0]

        # Discrete per-asset actions: {-Δ, 0, +Δ}
        self.action_space = spaces.MultiDiscrete([3] * self.n_assets)

        # Observations: keep exactly the same as the base env
        self.observation_space = self.env.observation_space

        # Track current weights (pulled from observations)
        self.current_weights = None

    def seed(self, seed=None):
        return self.env.seed(seed)

    def reset(self):
        obs = self.env.reset()
        # Underlying env returns dict with "weights"
        self.current_weights = np.array(obs["weights"], dtype=np.float32)
        return obs

    def step(self, action):
        """
        action: MultiDiscrete vector of ints in {0,1,2}
        map -> {-Δ, 0, +Δ}, apply to current weights, project to simplex,
        then pass resulting weights to underlying env.
        """
        action = np.asarray(action, dtype=np.int32)
        assert action.shape == (self.n_assets,), \
            f"Expected action shape {(self.n_assets,)}, got {action.shape}"

        # Map {0,1,2} -> {-Δ, 0, +Δ}
        adjustments = (action - 1) * self.delta  # -Δ, 0, +Δ

        # Apply adjustments to previous weights
        tentative = self.current_weights + adjustments

        # Clip negative weights, avoid all-zero case
        tentative = np.maximum(tentative, 0.0)
        if tentative.sum() <= 0:
            # Fallback: go all cash (assume first dimension is cash)
            new_weights = np.zeros_like(tentative)
            new_weights[0] = 1.0
        else:
            new_weights = tentative / tentative.sum()

        # Step underlying env with continuous weights
        obs, reward, done, info = self.env.step(new_weights)

        # Update internal weights from underlying env's observation
        self.current_weights = np.array(obs["weights"], dtype=np.float32)

        # Add some bookkeeping info
        info = dict(info)  # copy
        info["discrete_action"] = action
        info["target_weights"] = new_weights

        return obs, reward, done, info

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        return self.env.close()
