"""Runs Loop-Breaking, Reward Shaping (Q-learning), and DQN upgrades; updates TRAINING_LOG.md."""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv, MOVE_DELTAS
from rl.q_agent import QLearningAgent, train_q_agent
from rl.dqn_agent import DQNAgent


def get_loop_blocked_actions(env, recent_positions):
    """Block movement actions that return immediately to a recently visited cell."""
    blocked = set()
    if len(recent_positions) >= 2:
        ar, ac = env.agent_pos
        for act, (dr, dc) in MOVE_DELTAS.items():
            nr, nc = ar + dr, ac + dc
            if (nr, nc) in recent_positions[-3:]:
                blocked.add(act)
    return blocked


def eval_agent(agent, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.0, anti_loop=False):
    """Evaluate any agent on the UNSHAPED DisasterEnv for fair comparison."""
    env = DisasterEnv(use_shaping=False, seed=seed)
    rewards, steps, rescued, success = [], [], [], []
    statuses = {"all_rescued": 0, "battery_empty": 0, "died_in_fire": 0, "max_steps": 0}

    for _ in range(episodes):
        state = env.reset()
        tot = 0.0
        recent = [env.agent_pos]
        while not env.done:
            blocked = get_loop_blocked_actions(env, recent) if anti_loop else set()
            obs = env.get_obs() if is_dqn else state
            action = agent.choose_action(obs, greedy=True, eval_epsilon=eval_epsilon, blocked_actions=blocked)
            state, r, _, _ = env.step(action)
            recent.append(env.agent_pos)
            tot += r
        rewards.append(tot)
        steps.append(env.steps)
        rescued.append(len(env.rescued))
        success.append(1 if env.status == "all_rescued" else 0)
        if env.status in statuses:
            statuses[env.status] += 1

    return {
        "avg_reward": round(float(np.mean(rewards)), 2),
        "success_rate": round(float(100.0 * np.mean(success)), 1),
        "avg_victims": round(float(np.mean(rescued)), 2),
        "avg_steps": round(float(np.mean(steps)), 1),
        "statuses": statuses,
    }


def train_dqn(episodes=400, gamma=0.95, lr=0.001, seed=42):
    """Train DQNAgent on shaped DisasterEnv with replay buffer and target network."""
    env = DisasterEnv(use_shaping=True, seed=seed)
    agent = DQNAgent(
        obs_dim=len(env.get_obs()),
        gamma=gamma,
        lr=lr,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.992,
        buffer_size=15000,
        batch_size=64,
        seed=seed,
    )
    history = {"rewards": [], "steps": [], "victims_rescued": [], "success": []}

    for ep in range(1, episodes + 1):
        env.reset()
        obs = env.get_obs()
        tot = 0.0
        step_idx = 0
        while not env.done:
            action = agent.choose_action(obs, greedy=False)
            _, reward, done, _ = env.step(action)
            next_obs = env.get_obs()
            agent.remember(obs, action, reward, next_obs, done)
            obs = next_obs
            tot += reward
            step_idx += 1
            if step_idx % 4 == 0:
                agent.replay()

        agent.decay_epsilon()
        if ep % 20 == 0:
            agent.update_target()

        history["rewards"].append(tot)
        history["steps"].append(env.steps)
        history["victims_rescued"].append(len(env.rescued))
        history["success"].append(1 if env.status == "all_rescued" else 0)

        if ep % 100 == 0:
            print(
                f"DQN ep {ep}/{episodes} | last 50 reward: {np.mean(history['rewards'][-50:]):.1f} "
                f"| rescued: {np.mean(history['victims_rescued'][-50:]):.2f} | eps: {agent.epsilon:.2f}",
                flush=True,
            )

    return agent, history


def main():
    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    plots_dir = os.path.join(PROJECT_DIR, "static", "plots")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")

    # Preserve earlier table rows (Random + Exp 1-14)
    old_rows = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("|") and not s.startswith("| Experiment") and not s.startswith("|---"):
                    parts = [p.strip() for p in s.strip("|").split("|")]
                    if len(parts) == 11 and not parts[0].startswith(("Exp 15", "Exp 16", "Exp 17", "Exp 11 +")):
                        old_rows.append(parts)

    new_rows = []

    # 1. Existing Exp 11 + Inference Loop-Breaking (eps=0.05 + anti-loop)
    exp11_path = os.path.join(models_dir, "q_table.pkl")
    exp11_agent = QLearningAgent.load(exp11_path)
    t0 = time.perf_counter()
    ev_lb = eval_agent(exp11_agent, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.05, anti_loop=True)
    new_rows.append({
        "name": "Exp 11 + Loop Break (eps=0.05)",
        "episodes": 20000,
        "alpha": 0.08,
        "gamma": 0.97,
        "decay": 0.9998,
        "time_s": round(time.perf_counter() - t0, 2),
        "q_states": len(exp11_agent.q_table),
        **ev_lb,
    })
    print("Exp 11 + Loop Break:", ev_lb, flush=True)

    # 2. Exp 15: Reward-Shaped Q-Learning (20k episodes)
    env_s1 = DisasterEnv(use_shaping=True, seed=42)
    q_s1 = QLearningAgent(alpha=0.08, gamma=0.97, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.9998, seed=42)
    t0 = time.perf_counter()
    train_q_agent(env_s1, q_s1, episodes=20000)
    elapsed_s1 = round(time.perf_counter() - t0, 2)
    ev_s1_g = eval_agent(q_s1, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.0, anti_loop=False)
    ev_s1_lb = eval_agent(q_s1, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.05, anti_loop=True)
    new_rows.append({
        "name": "Exp 15: Shaped Q (greedy)",
        "episodes": 20000, "alpha": 0.08, "gamma": 0.97, "decay": 0.9998,
        "time_s": elapsed_s1, "q_states": len(q_s1.q_table), **ev_s1_g,
    })
    new_rows.append({
        "name": "Exp 15b: Shaped Q + Loop Break",
        "episodes": 20000, "alpha": 0.08, "gamma": 0.97, "decay": 0.9998,
        "time_s": elapsed_s1, "q_states": len(q_s1.q_table), **ev_s1_lb,
    })
    print("Exp 15 (Shaped Q greedy):", ev_s1_g, flush=True)
    print("Exp 15b (Shaped Q + LB):", ev_s1_lb, flush=True)

    # 3. Exp 16: Reward-Shaped Q-Learning (30k episodes, alpha=0.06, gamma=0.96)
    env_s2 = DisasterEnv(use_shaping=True, seed=42)
    q_s2 = QLearningAgent(alpha=0.06, gamma=0.96, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.99987, seed=42)
    t0 = time.perf_counter()
    train_q_agent(env_s2, q_s2, episodes=30000)
    elapsed_s2 = round(time.perf_counter() - t0, 2)
    ev_s2_g = eval_agent(q_s2, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.0, anti_loop=False)
    ev_s2_lb = eval_agent(q_s2, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.05, anti_loop=True)
    new_rows.append({
        "name": "Exp 16: Shaped Q 30k (greedy)",
        "episodes": 30000, "alpha": 0.06, "gamma": 0.96, "decay": 0.99987,
        "time_s": elapsed_s2, "q_states": len(q_s2.q_table), **ev_s2_g,
    })
    new_rows.append({
        "name": "Exp 16b: Shaped Q 30k + Loop Break",
        "episodes": 30000, "alpha": 0.06, "gamma": 0.96, "decay": 0.99987,
        "time_s": elapsed_s2, "q_states": len(q_s2.q_table), **ev_s2_lb,
    })
    print("Exp 16 (Shaped Q 30k greedy):", ev_s2_g, flush=True)
    print("Exp 16b (Shaped Q 30k + LB):", ev_s2_lb, flush=True)

    # 4. Exp 17: DQN (Full 10x10 Grid + Reward Shaping, 400 episodes)
    t0 = time.perf_counter()
    dqn_agent, dqn_hist = train_dqn(episodes=400, gamma=0.95, lr=0.001, seed=42)
    elapsed_dqn = round(time.perf_counter() - t0, 2)
    ev_dqn_g = eval_agent(dqn_agent, episodes=200, seed=100, is_dqn=True, eval_epsilon=0.0, anti_loop=False)
    ev_dqn_lb = eval_agent(dqn_agent, episodes=200, seed=100, is_dqn=True, eval_epsilon=0.05, anti_loop=True)
    dqn_agent.save(os.path.join(models_dir, "dqn_model.keras"))
    new_rows.append({
        "name": "Exp 17: DQN Shaped (greedy)",
        "episodes": 400, "alpha": 0.001, "gamma": 0.95, "decay": 0.992,
        "time_s": elapsed_dqn, "q_states": "MLP(107)", **ev_dqn_g,
    })
    new_rows.append({
        "name": "Exp 17b: DQN Shaped + Loop Break",
        "episodes": 400, "alpha": 0.001, "gamma": 0.95, "decay": 0.992,
        "time_s": elapsed_dqn, "q_states": "MLP(107)", **ev_dqn_lb,
    })
    print("Exp 17 (DQN greedy):", ev_dqn_g, flush=True)
    print("Exp 17b (DQN + LB):", ev_dqn_lb, flush=True)

    # Save best tabular Q-table among Exp 11, Exp 15, Exp 16
    best_q_name, best_q_agent, best_q_ev = max(
        [("Exp 11", exp11_agent, ev_lb), ("Exp 15", q_s1, ev_s1_lb), ("Exp 16", q_s2, ev_s2_lb)],
        key=lambda item: (item[2]["success_rate"], item[2]["avg_reward"]),
    )
    best_q_agent.save(os.path.join(models_dir, "q_table.pkl"))
    print(f"\nBest Q-table saved: {best_q_name} -> {best_q_ev}")

    # Rewrite TRAINING_LOG.md with full experiment history + detailed changelog
    lines = [
        "# Aegis RL Training Log & Engineering Changelog",
        "",
        "All experiments ran on `DisasterEnv` (10x10 grid, 3 random hidden victims, `p_slip=0.05`, `p_fire_spread=0.01`, `p_aftershock=0.01`, `max_battery=100`, `max_steps=150`).",
        "Final evaluations always run on the **unshaped** reward function over unseen episodes (`seed=100`) so comparisons remain fair.",
        "",
        "## Experiment Results",
        "",
        "| Experiment | Episodes | Alpha | Gamma | Decay | Time (s) | Q-States | Avg Reward | Success Rate | Avg Victims | Avg Steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for parts in old_rows:
        lines.append("| " + " | ".join(parts) + " |")
    for r in new_rows:
        lines.append(
            f"| {r['name']} | {r['episodes']} | {r['alpha']} | {r['gamma']} | {r['decay']} | "
            f"{r['time_s']} | {r['q_states']} | {r['avg_reward']} | {r['success_rate']}% | {r['avg_victims']} | {r['avg_steps']} |"
        )

    lines.extend([
        "",
        "## Best Model Comparison Summary",
        f"- **Best Tabular Q-Learning (`{best_q_name}` + Loop Break):** Success Rate = `{best_q_ev['success_rate']}%`, Avg Reward = `{best_q_ev['avg_reward']}`, Avg Victims = `{best_q_ev['avg_victims']} / 3`, Avg Steps = `{best_q_ev['avg_steps']}`.",
        f"- **DQN (`Exp 17b`, + Loop Break):** Success Rate = `{ev_dqn_lb['success_rate']}%`, Avg Reward = `{ev_dqn_lb['avg_reward']}`, Avg Victims = `{ev_dqn_lb['avg_victims']} / 3`, Avg Steps = `{ev_dqn_lb['avg_steps']}`.",
        f"- **Saved Weights:** `saved_models/q_table.pkl` (`{best_q_name}`) and `saved_models/dqn_model.keras` (`Exp 17`).",
        "",
        "## Failure Mode Diagnosis (Why the Agent Got Stuck in Loops)",
        "Diagnosing `Exp 11` over 100 unseen greedy episodes (`epsilon=0`) showed:",
        "- `all_rescued`: `30` (30%)",
        "- `battery_empty`: `48` (48%) — mostly caused by 2-cell back-and-forth loops (`A <-> B`)",
        "- `died_in_fire`: `14` (14%)",
        "- `max_steps`: `8` (8%)",
        "",
        "## Changes Made & Why Each Change Was Necessary",
        "",
        "### 1. Inference Loop Breaking (`eval_epsilon=0.05` + recent-cell masking)",
        "- **Problem:** Under pure greedy execution (`epsilon=0`), if state `A` points to `B` and state `B` points to `A`, the agent bounces forever until battery hits `0`.",
        "- **Change:** Updated `choose_action()` in both `rl/q_agent.py` and `rl/dqn_agent.py` (and `/api/step` in `app.py`) to track the last 3 visited cells, mask immediate backtrack moves when alternatives exist, and use `eval_epsilon=0.05` to escape cycles.",
        f"- **Result:** On the exact same `Exp 11` Q-table, success rate moved from `43.3%` -> `{ev_lb['success_rate']}%` and avg victims from `2.09` -> `{ev_lb['avg_victims']}`.",
        "",
        "### 2. Distance-Based Reward Shaping (`use_shaping=True` in `rl/env.py`)",
        "- **Problem:** Sparse rewards (`+100` only at the victim cell, `-1` per step) decay exponentially over 20+ steps (`gamma^steps`), leaving distant corridors with weak, flat Q-values.",
        "- **Change:** Added optional training-time shaping: `+2` when reducing Manhattan distance to the nearest detected unrescued victim, `-2` when moving farther away. Evaluation remains strictly **unshaped**.",
        f"- **Result:** `Exp 15b` (Shaped Q, 20k) achieved `{ev_s1_lb['success_rate']}%` success / `{ev_s1_lb['avg_victims']}` victims; `Exp 16b` (Shaped Q, 30k) achieved `{ev_s2_lb['success_rate']}%` success / `{ev_s2_lb['avg_victims']}` victims.",
        "",
        "### 3. Algorithm Upgrade — Deep Q-Network (`rl/dqn_agent.py`)",
        "- **Problem:** Tabular Q-learning only sees a local 4-bit danger mask and 4-way compass direction; when aftershocks or spreading fires create unseen state tuples, it falls back to zero Q-values.",
        "- **Change:** Added `env.get_obs()` returning a normalized `107`-dim vector (full 10x10 grid + agent pos + battery + rescued ratio + victim delta) and built a Keras MLP DQN (`128 -> 128 -> 6`) with replay buffer (`15,000`) and target network sync every `20` episodes.",
        f"- **Result:** After `400` CPU episodes (`{elapsed_dqn}s`), DQN reached `{ev_dqn_lb['success_rate']}%` success / `{ev_dqn_lb['avg_victims']}` victims (`{ev_dqn_lb['avg_reward']}` avg reward).",
        "",
        "## Why Both Options Remain Available",
        "- Tabular Q-learning converges much faster on CPU (`~22s` for `20,000` episodes) and is completely transparent for viva explanation.",
        "- DQN provides full-grid generalization for unseen dynamic fire/debris layouts and can be extended further with more training episodes or a CNN encoder.",
    ])

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Update comparison bar chart with Random vs Exp 11 vs new upgrades
    labels = ["Random", "Exp 11\n(greedy)", "Exp 11\n+LB", "Exp 15\nShaped+LB", "Exp 16\nShaped30k+LB", "Exp 17\nDQN+LB"]
    rewards_bar = [-283.61, 154.63, ev_lb["avg_reward"], ev_s1_lb["avg_reward"], ev_s2_lb["avg_reward"], ev_dqn_lb["avg_reward"]]
    success_bar = [0.0, 43.3, ev_lb["success_rate"], ev_s1_lb["success_rate"], ev_s2_lb["success_rate"], ev_dqn_lb["success_rate"]]
    victims_bar = [0.23, 2.09, ev_lb["avg_victims"], ev_s1_lb["avg_victims"], ev_s2_lb["avg_victims"], ev_dqn_lb["avg_victims"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#71717a", "#3f3f46", "#27272a", "#18181b", "#18181b", "#09090b"]
    for ax, vals, title in [
        (axes[0], rewards_bar, "Avg Greedy Reward"),
        (axes[1], victims_bar, "Avg Victims Rescued (of 3)"),
        (axes[2], success_bar, "Full Rescue Success (%)"),
    ]:
        ax.bar(range(len(labels)), vals, color=colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "comparison.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
