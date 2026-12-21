"""Simple Deep Q-Network (DQN) agent built with TensorFlow/Keras."""

import os
import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_q_network(obs_dim, num_actions=6, lr=0.001):
    """Small 2-hidden-layer MLP mapping full grid observation to 6 Q-values."""
    model = models.Sequential([
        layers.Input(shape=(obs_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_actions, activation="linear"),
    ])
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="mse")
    return model


class DQNAgent:
    """DQN agent with replay buffer, target network, and epsilon-greedy decay."""

    def __init__(
        self,
        obs_dim=107,
        num_actions=6,
        gamma=0.95,
        lr=0.001,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        buffer_size=20000,
        batch_size=64,
        seed=42,
    ):
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.lr = lr
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)

        self.memory = deque(maxlen=buffer_size)
        self.model = build_q_network(obs_dim, num_actions, lr)
        self.target_model = build_q_network(obs_dim, num_actions, lr)
        self.update_target()

    def update_target(self):
        """Copy online network weights to the target network."""
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, obs, action, reward, next_obs, done):
        """Store one transition in the replay buffer."""
        self.memory.append((obs, action, reward, next_obs, done))

    def choose_action(self, obs, greedy=False, eval_epsilon=0.0, blocked_actions=None):
        """Pick an action using epsilon-greedy, with optional loop-breaking mask."""
        blocked_actions = blocked_actions or set()
        eps = eval_epsilon if greedy else self.epsilon
        if eps > 0 and self.rng.random() < eps:
            candidates = [a for a in range(self.num_actions) if a not in blocked_actions]
            return self.rng.choice(candidates) if candidates else self.rng.randrange(self.num_actions)

        q_vals = self.model(obs[None, :], training=False).numpy()[0].copy()
        for a in blocked_actions:
            q_vals[a] = -1e18
        return int(np.argmax(q_vals))

    def replay(self):
        """Sample a mini-batch and run one gradient update step."""
        if len(self.memory) < self.batch_size:
            return
        batch = self.rng.sample(self.memory, self.batch_size)
        obs_b = np.array([b[0] for b in batch], dtype=np.float32)
        act_b = np.array([b[1] for b in batch], dtype=np.int32)
        rew_b = np.array([b[2] for b in batch], dtype=np.float32)
        nxt_b = np.array([b[3] for b in batch], dtype=np.float32)
        done_b = np.array([b[4] for b in batch], dtype=np.float32)

        q_current = self.model(obs_b, training=False).numpy()
        q_next = self.target_model(nxt_b, training=False).numpy()
        max_next = np.max(q_next, axis=1)

        targets = q_current.copy()
        for i in range(self.batch_size):
            targets[i, act_b[i]] = rew_b[i] if done_b[i] else rew_b[i] + self.gamma * max_next[i]

        self.model.train_on_batch(obs_b, targets)

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        """Save trained Keras model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)

    @classmethod
    def load(cls, filepath):
        """Load a saved Keras DQN model from disk."""
        agent = cls()
        agent.model = models.load_model(filepath)
        agent.target_model.set_weights(agent.model.get_weights())
        return agent
