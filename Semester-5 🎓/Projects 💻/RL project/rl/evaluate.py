"""Evaluation script: compares Q-learning vs Random agent and tests 3 parameter settings."""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv
from rl.q_agent import QLearningAgent, train_q_agent, run_random_agent


def moving_avg(values, window=50):
    """Compute rolling mean for smoother learning curves."""
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def evaluate_greedy(agent, episodes=200, seed=100):
    """Evaluate a trained agent greedily without exploration."""
    env = DisasterEnv(seed=seed)
    rewards, steps, rescued, success = [], [], [], []
    for _ in range(episodes):
        state = env.reset()
        tot = 0.0
        while not env.done:
            action = agent.choose_action(state, greedy=True)
            state, r, _, _ = env.step(action)
            tot += r
        rewards.append(tot)
        steps.append(env.steps)
        rescued.append(len(env.rescued))
        success.append(1 if env.status == "all_rescued" else 0)
    return {
        "avg_reward": round(float(np.mean(rewards)), 2),
        "success_rate": round(float(100.0 * np.mean(success)), 1),
        "avg_victims": round(float(np.mean(rescued)), 2),
        "avg_steps": round(float(np.mean(steps)), 1),
    }


def run_all_evaluations(episodes=3000):
    """Run Random vs Q-Agent and 3 hyperparameter configs, save Q-table & Matplotlib plots."""
    plots_dir = os.path.join(PROJECT_DIR, "static", "plots")
    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 1. Random baseline
    rand_env = DisasterEnv(seed=42)
    rand_hist = run_random_agent(rand_env, episodes=200)
    rand_summary = {
        "label": "Random Agent",
        "avg_reward": round(float(np.mean(rand_hist["rewards"])), 2),
        "success_rate": round(float(100.0 * np.mean(rand_hist["success"])), 1),
        "avg_victims": round(float(np.mean(rand_hist["victims_rescued"])), 2),
        "avg_steps": round(float(np.mean(rand_hist["steps"])), 1),
    }

    # 2. Three hyperparameter configurations
    configs = [
        {"name": "Config A (a=0.1, g=0.90)", "alpha": 0.1, "gamma": 0.90, "decay": 0.9985},
        {"name": "Config B (a=0.2, g=0.95)", "alpha": 0.2, "gamma": 0.95, "decay": 0.9985},
        {"name": "Config C (a=0.3, g=0.99)", "alpha": 0.3, "gamma": 0.99, "decay": 0.9985},
    ]

    histories = {}
    summaries = [rand_summary]
    best_agent = None
    best_reward = -1e9

    for cfg in configs:
        env = DisasterEnv(seed=42)
        agent = QLearningAgent(
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            epsilon=1.0,
            epsilon_decay=cfg["decay"],
            seed=42,
        )
        hist = train_q_agent(env, agent, episodes=episodes)
        histories[cfg["name"]] = hist

        eval_stats = evaluate_greedy(agent, episodes=200, seed=100)
        eval_stats["label"] = cfg["name"]
        eval_stats["states"] = len(agent.q_table)
        summaries.append(eval_stats)

        if eval_stats["avg_reward"] > best_reward:
            best_reward = eval_stats["avg_reward"]
            best_agent = agent

    # Save best trained Q-table
    best_agent.save(os.path.join(models_dir, "q_table.pkl"))

    # 3. Plot 4 training curves: Reward, Success Rate, Victims Rescued, Steps per Episode
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = [
        ("rewards", "Reward per Episode (50-ep MA)", "Reward"),
        ("success", "Success Rate per Episode (50-ep MA)", "Success Rate"),
        ("victims_rescued", "Victims Rescued per Episode (50-ep MA)", "Victims"),
        ("steps", "Steps per Episode (50-ep MA)", "Steps"),
    ]

    for ax, (key, title, ylabel) in zip(axes.ravel(), metrics):
        for name, hist in histories.items():
            ma = moving_avg(hist[key], window=50)
            ax.plot(ma, label=name, linewidth=1.8)
        if key == "rewards":
            ax.axhline(rand_summary["avg_reward"], color="black", linestyle="--", label="Random Baseline")
        elif key == "victims_rescued":
            ax.axhline(rand_summary["avg_victims"], color="black", linestyle="--", label="Random Baseline")
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    eval_plot_path = os.path.join(plots_dir, "evaluation.png")
    plt.savefig(eval_plot_path, dpi=140)
    plt.close(fig)

    # 4. Plot bar comparison (Random vs 3 Q-Learning configs)
    labels = [s["label"] for s in summaries]
    fig2, axes2 = plt.subplots(1, 3, figsize=(13, 4))
    bar_specs = [
        ("avg_reward", "Avg Greedy Reward"),
        ("avg_victims", "Avg Victims Rescued (out of 3)"),
        ("success_rate", "Full Rescue Success Rate (%)"),
    ]
    colors = ["#64748b", "#3b82f6", "#10b981", "#f59e0b"]
    for ax, (k, title) in zip(axes2, bar_specs):
        vals = [s[k] for s in summaries]
        ax.bar(range(len(labels)), vals, color=colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    bar_plot_path = os.path.join(plots_dir, "comparison.png")
    plt.savefig(bar_plot_path, dpi=140)
    plt.close(fig2)

    return summaries


if __name__ == "__main__":
    results = run_all_evaluations(episodes=3000)
    print("\n=== Evaluation Summary ===")
    for row in results:
        print(row)
