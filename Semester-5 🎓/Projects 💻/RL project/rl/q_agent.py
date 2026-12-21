"""Tabular Q-Learning agent written from scratch with NumPy and Python dicts."""

import os
import pickle
import random
import numpy as np


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration and save/load."""

    def __init__(
        self,
        num_actions=6,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    ):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        # Sparse Q-table: state tuple -> numpy array of Q-values (len = num_actions)
        self.q_table = {}

    def _ensure_state(self, state):
        """Initialize Q-values to zeros if state has not been visited yet."""
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.num_actions, dtype=np.float64)

    def choose_action(self, state, greedy=False, eval_epsilon=0.0, blocked_actions=None):
        """Pick an action using epsilon-greedy, with optional inference loop-breaking."""
        self._ensure_state(state)
        blocked_actions = blocked_actions or set()

        # Exploration during training, or tiny eval_epsilon at inference to escape cycles
        eps = eval_epsilon if greedy else self.epsilon
        if eps > 0 and self.rng.random() < eps:
            candidates = [a for a in range(self.num_actions) if a not in blocked_actions]
            return self.rng.choice(candidates) if candidates else self.rng.randrange(self.num_actions)

        q_vals = self.q_table[state].copy()
        for a in blocked_actions:
            q_vals[a] = -1e18

        max_q = np.max(q_vals)
        best_actions = np.flatnonzero(q_vals == max_q)
        return int(self.np_rng.choice(best_actions))

    def update(self, state, action, reward, next_state, done):
        """Standard tabular Q-learning Bellman update."""
        self._ensure_state(state)
        self._ensure_state(next_state)

        target = reward if done else reward + self.gamma * np.max(self.q_table[next_state])
        td_error = target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        """Save Q-table and hyperparameters to disk via pickle."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            "q_table": self.q_table,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "num_actions": self.num_actions,
        }
        with open(filepath, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, filepath):
        """Load a saved Q-table and hyperparameters from disk."""
        with open(filepath, "rb") as f:
            payload = pickle.load(f)
        agent = cls(
            num_actions=payload["num_actions"],
            alpha=payload["alpha"],
            gamma=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
        )
        agent.q_table = payload["q_table"]
        return agent


def train_q_agent(env, agent, episodes=1000, progress_cb=None):
    """Train QLearningAgent for a given number of episodes and return per-episode history."""
    history = {
        "rewards": [],
        "steps": [],
        "victims_rescued": [],
        "success": [],
        "epsilon": [],
    }

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0

        while not env.done:
            action = agent.choose_action(state, greedy=False)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()

        history["rewards"].append(total_reward)
        history["steps"].append(env.steps)
        history["victims_rescued"].append(len(env.rescued))
        history["success"].append(1 if env.status == "all_rescued" else 0)
        history["epsilon"].append(agent.epsilon)

        if progress_cb is not None and (ep % 50 == 0 or ep == episodes):
            progress_cb(ep, episodes, history)

    return history


def run_random_agent(env, episodes=200):
    """Run a purely random baseline agent for comparison."""
    rng = random.Random(42)
    history = {"rewards": [], "steps": [], "victims_rescued": [], "success": []}

    for _ in range(episodes):
        env.reset()
        total_reward = 0.0
        while not env.done:
            action = rng.randrange(6)
            _, reward, _, _ = env.step(action)
            total_reward += reward
        history["rewards"].append(total_reward)
        history["steps"].append(env.steps)
        history["victims_rescued"].append(len(env.rescued))
        history["success"].append(1 if env.status == "all_rescued" else 0)

    return history
