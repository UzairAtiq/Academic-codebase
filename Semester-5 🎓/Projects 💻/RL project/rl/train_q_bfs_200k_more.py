"""Continue training BFS + Low-Battery Q-Table (Exp 23, 150k) for 200,000 more episodes (350k total)."""

import os
import sys
import time
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv
from rl.q_agent import QLearningAgent
from rl.run_final_upgrades import eval_q


def main():
    EXTRA_EPISODES = 200000
    PREV_EPISODES = 150000
    ALPHA_START, ALPHA_MIN = 0.03, 0.002
    GAMMA = 0.96
    EPS_START, EPS_MIN = 0.06, 0.005
    EPS_DECAY = (EPS_MIN / EPS_START) ** (1.0 / (EXTRA_EPISODES * 0.85))
    SEED = 2026

    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    q_path = os.path.join(models_dir, "q_table.pkl")
    q_350k_path = os.path.join(models_dir, "q_table_350k.pkl")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")

    agent = QLearningAgent.load(q_path)
    agent.gamma = GAMMA
    agent.epsilon = EPS_START
    agent.epsilon_min = EPS_MIN
    agent.epsilon_decay = EPS_DECAY

    env = DisasterEnv(use_shaping=True, use_bfs=True, seed=SEED)
    t0 = time.perf_counter()
    recent_r, recent_s, recent_v = [], [], []

    for ep in range(1, EXTRA_EPISODES + 1):
        frac = ep / EXTRA_EPISODES
        agent.alpha = max(ALPHA_MIN, ALPHA_START * (1.0 - frac) + ALPHA_MIN * frac)

        s = env.reset()
        tot = 0.0
        while not env.done:
            a = agent.choose_action(s, greedy=False)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
            tot += r

        agent.decay_epsilon()
        recent_r.append(tot)
        recent_v.append(len(env.rescued))
        recent_s.append(1 if env.status == "all_rescued" else 0)

        if ep % 50000 == 0:
            elapsed = time.perf_counter() - t0
            agent.save(q_350k_path)
            print(
                f"ep {ep:6d}/{EXTRA_EPISODES} (total {PREV_EPISODES+ep}) | {elapsed:5.1f}s "
                f"| states={len(agent.q_table)} | alpha={agent.alpha:.4f} | eps={agent.epsilon:.4f} "
                f"| r={np.mean(recent_r[-3000:]):6.1f} | rescued={np.mean(recent_v[-3000:]):.2f} "
                f"| success={100*np.mean(recent_s[-3000:]):5.1f}%",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    ev_g = eval_q(agent, episodes=300, seed=100, use_bfs=True, safe_lb=False)
    ev_lb = eval_q(agent, episodes=300, seed=100, use_bfs=True, safe_lb=True)

    agent.save(q_350k_path)
    if ev_lb["success_rate"] >= 83.0 or ev_g["success_rate"] >= 83.0:
        agent.save(q_path)
        print("NEW BEST (or tie)! Updated saved_models/q_table.pkl", flush=True)
    else:
        print("Saved to q_table_350k.pkl (kept Exp 23b in q_table.pkl)", flush=True)

    print(f"\nDONE in {elapsed}s | States: {len(agent.q_table)}", flush=True)
    print("350k Greedy  :", ev_g, flush=True)
    print("350k Safe LB :", ev_lb, flush=True)

    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_lines = (
        f"| Exp 24: BFS+Bat Q 350k (greedy) | 350000 | 0.03->0.002 | 0.96 | {round(EPS_DECAY, 6)} | {elapsed} | {len(agent.q_table)} | "
        f"{ev_g['avg_reward']} | {ev_g['success_rate']}% | {ev_g['avg_victims']} | {ev_g['avg_steps']} |\n"
        f"| Exp 24b: BFS+Bat Q 350k + Safe LB | 350000 | 0.03->0.002 | 0.96 | {round(EPS_DECAY, 6)} | {elapsed} | {len(agent.q_table)} | "
        f"{ev_lb['avg_reward']} | {ev_lb['success_rate']}% | {ev_lb['avg_victims']} | {ev_lb['avg_steps']} |\n"
    )
    marker = "\n## Best Model Comparison Summary"
    if marker in text:
        text = text.replace(marker, "\n" + new_lines + marker, 1)
    else:
        text += "\n" + new_lines

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Logged Exp 24 & 24b to TRAINING_LOG.md", flush=True)


if __name__ == "__main__":
    main()
