"""Train Tabular Q-Learning for 200,000 episodes (2 lakh) with decaying alpha and epsilon."""

import os
import sys
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv
from rl.q_agent import QLearningAgent
from rl.upgrade_experiments import eval_agent


def main():
    EPISODES = 200000
    ALPHA_START, ALPHA_MIN = 0.12, 0.01
    GAMMA = 0.96
    EPS_START, EPS_MIN = 1.0, 0.01
    EPS_DECAY = (EPS_MIN / EPS_START) ** (1.0 / (EPISODES * 0.85))  # reach 0.01 around 170k eps
    SEED = 42

    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    q_path = os.path.join(models_dir, "q_table.pkl")
    q_200k_path = os.path.join(models_dir, "q_table_200k.pkl")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")

    env = DisasterEnv(use_shaping=True, seed=SEED)
    agent = QLearningAgent(
        alpha=ALPHA_START,
        gamma=GAMMA,
        epsilon=EPS_START,
        epsilon_min=EPS_MIN,
        epsilon_decay=EPS_DECAY,
        seed=SEED,
    )

    t0 = time.perf_counter()
    recent_r, recent_s, recent_v = [], [], []

    for ep in range(1, EPISODES + 1):
        # Smooth linear decay for alpha from 0.12 down to 0.01
        frac = ep / EPISODES
        agent.alpha = max(ALPHA_MIN, ALPHA_START * (1.0 - frac) + ALPHA_MIN * frac)

        state = env.reset()
        tot = 0.0
        while not env.done:
            action = agent.choose_action(state, greedy=False)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            tot += reward

        agent.decay_epsilon()
        recent_r.append(tot)
        recent_v.append(len(env.rescued))
        recent_s.append(1 if env.status == "all_rescued" else 0)

        if ep % 25000 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"ep {ep:6d}/{EPISODES} | {elapsed:5.1f}s | states={len(agent.q_table)} "
                f"| alpha={agent.alpha:.3f} | eps={agent.epsilon:.3f} "
                f"| r={np.mean(recent_r[-2000:]):6.1f} | rescued={np.mean(recent_v[-2000:]):.2f} "
                f"| success={100*np.mean(recent_s[-2000:]):5.1f}%",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    ev_g = eval_agent(agent, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.0, anti_loop=False)
    ev_lb = eval_agent(agent, episodes=300, seed=100, is_dqn=False, eval_epsilon=0.05, anti_loop=True)

    agent.save(q_200k_path)
    # Replace active q_table.pkl if it beats Exp 18b (69.0% / 264.58)
    best_prev_success = 69.0
    if ev_lb["success_rate"] >= best_prev_success or ev_g["success_rate"] >= best_prev_success:
        agent.save(q_path)
        print("NEW BEST! Updated saved_models/q_table.pkl", flush=True)
    else:
        print("Saved as saved_models/q_table_200k.pkl (kept Exp 18b in q_table.pkl)", flush=True)

    print(f"\nDONE in {elapsed}s | States: {len(agent.q_table)}", flush=True)
    print("200k Greedy     :", ev_g, flush=True)
    print("200k Loop Break :", ev_lb, flush=True)

    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_lines = (
        f"| Exp 21: Q Table 200k (greedy) | 200000 | 0.12->0.01 | 0.96 | {round(EPS_DECAY, 6)} | {elapsed} | {len(agent.q_table)} | "
        f"{ev_g['avg_reward']} | {ev_g['success_rate']}% | {ev_g['avg_victims']} | {ev_g['avg_steps']} |\n"
        f"| Exp 21b: Q Table 200k + Loop Break | 200000 | 0.12->0.01 | 0.96 | {round(EPS_DECAY, 6)} | {elapsed} | {len(agent.q_table)} | "
        f"{ev_lb['avg_reward']} | {ev_lb['success_rate']}% | {ev_lb['avg_victims']} | {ev_lb['avg_steps']} |\n"
    )
    marker = "\n## Best Model Comparison Summary"
    if marker in text:
        text = text.replace(marker, "\n" + new_lines + marker, 1)
    else:
        text = text + "\n" + new_lines

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Logged Exp 21 & 21b to TRAINING_LOG.md", flush=True)


if __name__ == "__main__":
    main()
