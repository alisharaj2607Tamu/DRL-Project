import numpy as np
from collections import defaultdict


class BaseTabularAgent:
    """
    Shared utilities for tabular agents:
    - state discretization
    - action index <-> MultiDiscrete {0,1,2}^n mapping
    """

    def __init__(
        self,
        n_assets: int,
        gamma: float = 0.99,
        alpha: float = 0.1,
        return_threshold: float = 5e-4,  # 0.05% threshold
        K: int = 3,
    ):
        self.n_assets = n_assets
        self.gamma = gamma
        self.alpha = alpha
        self.return_threshold = return_threshold
        self.K = K
        self.num_actions = 3 ** n_assets

    # ------------- state discretization --------------------------------
    def _bin_return(self, x: float) -> int:
        """Map a scalar return-like value to {0,1,2}."""
        if x < -self.return_threshold:
            return 0  # low / bearish
        elif x > self.return_threshold:
            return 2  # high / bullish
        else:
            return 1  # neutral

    def _bin_weight(self, w: float) -> int:
        """Map a weight in [0,1] to {0,1,2}."""
        if w < 0.33:
            return 0
        elif w < 0.66:
            return 1
        else:
            return 2

    def obs_to_state(self, obs) -> tuple:
        """
        Convert env observation dict -> discrete state tuple.
        Uses last K entries of history and all weights.
        """
        history = np.asarray(obs["history"], dtype=np.float32)
        weights = np.asarray(obs["weights"], dtype=np.float32)

        recent_vals = history[-self.K:]
        ret_bins = [self._bin_return(float(v)) for v in recent_vals]
        w_bins = [self._bin_weight(float(w)) for w in weights]

        return tuple(ret_bins + w_bins)

    # ------------- action mapping --------------------------------------
    def action_index_to_vector(self, idx: int) -> np.ndarray:
        """
        Map an integer in [0, 3**n_assets) to a base-3 vector of length n_assets,
        with digits in {0,1,2}. This is what the env expects.
        """
        digits = []
        x = idx
        for _ in range(self.n_assets):
            digits.append(x % 3)
            x //= 3
        digits.reverse()
        return np.array(digits, dtype=np.int32)


class TabularQAgent(BaseTabularAgent):
    """
    Simple tabular Q-learning agent (baseline).
    ε-greedy exploration.
    """

    def __init__(
        self,
        n_assets: int,
        gamma: float = 0.99,
        alpha: float = 0.1,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        return_threshold: float = 5e-4,
        K: int = 3,
    ):
        super().__init__(
            n_assets=n_assets,
            gamma=gamma,
            alpha=alpha,
            return_threshold=return_threshold,
            K=K,
        )

        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.Q = defaultdict(self._zero_action_values)

    def _zero_action_values(self):
        return np.zeros(self.num_actions, dtype=np.float32)

    # ------------- policy (ε-greedy) -----------------------------------
    def select_action(self, state: tuple, greedy: bool = False):
        """
        ε-greedy action selection.

        Returns:
            action_idx: int
            action_vec: np.ndarray of shape (n_assets,) with entries {0,1,2}
        """
        if (not greedy) and (np.random.rand() < self.epsilon):
            action_idx = np.random.randint(self.num_actions)
        else:
            q_values = self.Q[state]
            max_q = np.max(q_values)
            candidates = np.flatnonzero(q_values == max_q)
            action_idx = int(np.random.choice(candidates))

        action_vec = self.action_index_to_vector(action_idx)
        return action_idx, action_vec

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ------------- Q-learning update -----------------------------------
    def update(self, state, action_idx: int, reward: float, next_state, done: bool):
        q_values = self.Q[state]
        q_sa = q_values[action_idx]

        if done:
            target = reward
        else:
            next_q_values = self.Q[next_state]
            target = reward + self.gamma * np.max(next_q_values)

        td_error = target - q_sa
        q_values[action_idx] = q_sa + self.alpha * td_error


class DoubleQAgent(BaseTabularAgent):
    """
    Double Q-learning agent.

    Keeps two Q-tables (Q1, Q2) and updates one at random each step:
      If updating Q1:
        target = r + γ * Q2(s', argmax_a Q1(s',a))
      If updating Q2:
        target = r + γ * Q1(s', argmax_a Q2(s',a))

    Uses ε-greedy over Q1+Q2.
    """

    def __init__(
        self,
        n_assets: int,
        gamma: float = 0.99,
        alpha: float = 0.1,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        return_threshold: float = 5e-4,
        K: int = 3,
    ):
        super().__init__(
            n_assets=n_assets,
            gamma=gamma,
            alpha=alpha,
            return_threshold=return_threshold,
            K=K,
        )

        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.Q1 = defaultdict(self._zero_action_values)
        self.Q2 = defaultdict(self._zero_action_values)

    def _zero_action_values(self):
        return np.zeros(self.num_actions, dtype=np.float32)

    def _q_sum(self, state):
        """Combined Q(s,a) = Q1 + Q2, used for action selection."""
        return self.Q1[state] + self.Q2[state]

    # ------------- policy (ε-greedy over Q1+Q2) ------------------------
    def select_action(self, state: tuple, greedy: bool = False):
        if (not greedy) and (np.random.rand() < self.epsilon):
            action_idx = np.random.randint(self.num_actions)
        else:
            q_values = self._q_sum(state)
            max_q = np.max(q_values)
            candidates = np.flatnonzero(q_values == max_q)
            action_idx = int(np.random.choice(candidates))

        action_vec = self.action_index_to_vector(action_idx)
        return action_idx, action_vec

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ------------- Double Q update -------------------------------------
    def update(self, state, action_idx: int, reward: float, next_state, done: bool):
        # Randomly decide which table to update
        if np.random.rand() < 0.5:
            # Update Q1
            q1_s = self.Q1[state]
            q1_sa = q1_s[action_idx]

            if done:
                target = reward
            else:
                # a* = argmax_a Q1(s', a)
                q1_next = self.Q1[next_state]
                a_star = int(np.argmax(q1_next))
                # Use Q2 to evaluate a*
                q2_next = self.Q2[next_state]
                target = reward + self.gamma * q2_next[a_star]

            td_error = target - q1_sa
            q1_s[action_idx] = q1_sa + self.alpha * td_error

        else:
            # Update Q2
            q2_s = self.Q2[state]
            q2_sa = q2_s[action_idx]

            if done:
                target = reward
            else:
                # a* = argmax_a Q2(s', a)
                q2_next = self.Q2[next_state]
                a_star = int(np.argmax(q2_next))
                # Use Q1 to evaluate a*
                q1_next = self.Q1[next_state]
                target = reward + self.gamma * q1_next[a_star]

            td_error = target - q2_sa
            q2_s[action_idx] = q2_sa + self.alpha * td_error


class UCBTabularQAgent(BaseTabularAgent):
    """
    Tabular Q-learning with UCB-ε exploration.

    Action selection:
      with prob ε: random action
      else: argmax_a [ Q(s,a) + c * sqrt(log(N(s)) / (1 + N(s,a))) ]

    Where:
      N(s)   = number of visits to state s
      N(s,a) = number of times (s,a) was taken
      c      = exploration coefficient
    """

    def __init__(
        self,
        n_assets: int,
        gamma: float = 0.99,
        alpha: float = 0.1,
        epsilon_start: float = 0.2,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        ucb_c: float = 1.0,
        return_threshold: float = 5e-4,
        K: int = 3,
    ):
        super().__init__(
            n_assets=n_assets,
            gamma=gamma,
            alpha=alpha,
            return_threshold=return_threshold,
            K=K,
        )

        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.ucb_c = ucb_c

        self.Q = defaultdict(self._zero_action_values)
        self.state_counts = defaultdict(int)  # N(s)
        self.state_action_counts = defaultdict(
            lambda: np.zeros(self.num_actions, dtype=np.int32)
        )  # N(s,a)

    def _zero_action_values(self):
        return np.zeros(self.num_actions, dtype=np.float32)

    # ------------- policy (UCB-ε) --------------------------------------
    def select_action(self, state: tuple, greedy: bool = False):
        """
        If greedy=True, ignore UCB and epsilon, pick pure argmax Q.
        Otherwise:
          with prob ε: random action
          else: UCB over Q.
        """
        if greedy:
            q_values = self.Q[state]
            max_q = np.max(q_values)
            candidates = np.flatnonzero(q_values == max_q)
            action_idx = int(np.random.choice(candidates))
            action_vec = self.action_index_to_vector(action_idx)
            return action_idx, action_vec

        # ε part
        if np.random.rand() < self.epsilon:
            action_idx = np.random.randint(self.num_actions)
            action_vec = self.action_index_to_vector(action_idx)
            return action_idx, action_vec

        # UCB part
        q_values = self.Q[state]
        Ns = max(1, self.state_counts[state])  # avoid log(0)

        Ns_a = self.state_action_counts[state].astype(np.float32)
        # exploration bonus term
        bonus = self.ucb_c * np.sqrt(
            np.log(Ns) / (1.0 + Ns_a)
        )  # 1+ to avoid div by zero

        ucb_values = q_values + bonus
        max_ucb = np.max(ucb_values)
        candidates = np.flatnonzero(ucb_values == max_ucb)
        action_idx = int(np.random.choice(candidates))

        action_vec = self.action_index_to_vector(action_idx)
        return action_idx, action_vec

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ------------- Q-learning update + count updates -------------------
    def update(self, state, action_idx: int, reward: float, next_state, done: bool):
        # Update visit counts
        self.state_counts[state] += 1
        self.state_action_counts[state][action_idx] += 1

        q_values = self.Q[state]
        q_sa = q_values[action_idx]

        if done:
            target = reward
        else:
            next_q_values = self.Q[next_state]
            target = reward + self.gamma * np.max(next_q_values)

        td_error = target - q_sa
        q_values[action_idx] = q_sa + self.alpha * td_error
