"""Spatial CNN Double DQN agent for the 10x10 disaster rescue grid."""

import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_cnn_q_network(grid_size=10, channels=5, num_actions=6, lr=0.0005):
    """Compact Conv2D Double-DQN reading the 10x10 spatial hazard/victim map."""
    model = models.Sequential([
        layers.Input(shape=(grid_size, grid_size, channels)),
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_actions, activation="linear"),
    ])
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def save_cnn_dqn(model, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    model.save(filepath)
