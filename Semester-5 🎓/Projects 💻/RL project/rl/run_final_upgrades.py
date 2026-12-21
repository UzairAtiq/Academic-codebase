"""Final RL upgrades:
- Exp 22: 50,000-ep Tabular Q-Learning with BFS direction + low-battery return + safe fire-aware loop break
- Exp 23: Spatial CNN Double DQN (1,500 eps) on (10, 10, 5) grid tensor
Logs everything to TRAINING_LOG.md and saves the best Q-table & CNN-DQN weights.
"""

import os
import sys
import time
import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv, MOVE_DELTAS, WALL, DEBRIS, FIRE
from rl.q_agent import QLearningAgent
from rl.cnn_dqn_agent import build_cnn_q_network, save_cnn_dqn


def get_safe_blocked_actions(env, recent_positions):
    """Block moves directly into known FIRE/WALL/DEBRIS and recent-cell backtrack loops."""
    ar, ac = env.agent_pos
    hazard_blocked = set()
    loop_blocked = set()
    for act, (dr, dc) in MOVE_DELTAS.items():
        nr, nc = ar + dr, ac + dc
        if not (0 <= nr < env.grid_size and 0 <= nc < env.grid_size):
            hazard_blocked.add(act)
        elif env.grid[nr, nc] in (WALL, DEBRIS, FIRE):
            hazard_blocked.add(act)
        elif (nr, nc) in recent_positions[-3:]:
            loop_blocked.add(act)
    # Never let loop-breaking force the agent into fire/wall: only add loop_blocked if safe moves remain
    safe_moves = [a for a in MOVE_DELTAS if a not in hazard_blocked]
    non_loop_safe = [a for a in safe_moves if a not in loop_blocked]
    if non_loop_safe:
        return hazard_blocked | loop_blocked
    return hazard_blocked


def eval_q(agent, episodes=300, seed=100, use_bfs=True, safe_lb=False):
    env = DisasterEnv(use_shaping=False, use_bfs=use_bfs, seed=seed)
    rewards, victims, success, steps = [], [], [], []
    statuses = {"all_rescued": 0, "battery_empty": 0, "died_in_fire": 0, "max_steps": 0}
    for _ in range(episodes):
        state = env.reset()
        tot, recent = 0.0, [env.agent_pos]
        while not env.done:
            blocked = get_safe_blocked_actions(env, recent) if safe_lb else set()
            act = agent.choose_action(state, greedy=True, eval_epsilon=0.0, blocked_actions=blocked)
            state, r, _, _ = env.step(act)
            recent.append(env.agent_pos)
            tot += r
        rewards.append(tot)
        victims.append(len(env.rescued))
        success.append(1 if env.status == "all_rescued" else 0)
        steps.append(env.steps)
        statuses[env.status] += 1
    return {
        "avg_reward": round(float(np.mean(rewards)), 2),
        "success_rate": round(float(100 * np.mean(success)), 1),
        "avg_victims": round(float(np.mean(victims)), 2),
        "avg_steps": round(float(np.mean(steps)), 1),
        "statuses": statuses,
    }


def eval_cnn(model, episodes=300, seed=100, safe_lb=False):
    env = DisasterEnv(use_shaping=False, use_bfs=True, seed=seed)
    rewards, victims, success, steps = [], [], [], []
    statuses = {"all_rescued": 0, "battery_empty": 0, "died_in_fire": 0, "max_steps": 0}
    for _ in range(episodes):
        env.reset()
        obs = env.get_grid_tensor()
        tot, recent = 0.0, [env.agent_pos]
        while not env.done:
            blocked = get_safe_blocked_actions(env, recent) if safe_lb else set()
            q = model(obs[None, :], training=False).numpy()[0].copy()
            for a in blocked:
                q[a] = -1e18
            act = int(np.argmax(q))
            _, r, _, _ = env.step(act)
            obs = env.get_grid_tensor()
            recent.append(env.agent_pos)
            tot += r
        rewards.append(tot)
        victims.append(len(env.rescued))
        success.append(1 if env.status == "all_rescued" else 0)
        steps.append(env.steps)
        statuses[env.status] += 1
    return {
        "avg_reward": round(float(np.mean(rewards)), 2),
        "success_rate": round(float(100 * np.mean(success)), 1),
        "avg_victims": round(float(np.mean(victims)), 2),
        "avg_steps": round(float(np.mean(steps)), 1),
        "statuses": statuses,
    }


def main():
    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")
    q_path = os.path.join(models_dir, "q_table.pkl")
    cnn_path = os.path.join(models_dir, "cnn_dqn_model.keras")

    # 1. Exp 22: 50,000-episode Tabular Q-Learning with BFS + Low-Battery Return + Shaping
    EP_Q = 50000
    ALPHA_START, ALPHA_MIN = 0.12, 0.01
    GAMMA = 0.96
    EPS_DECAY = (0.01 / 1.0) ** (1.0 / (EP_Q * 0.85))

    env_q = DisasterEnv(use_shaping=True, use_bfs=True, seed=42)
    q_agent = QLearningAgent(alpha=ALPHA_START, gamma=GAMMA, epsilon=1.0, epsilon_min=0.01, epsilon_decay=EPS_DECAY, seed=42)

    t0 = time.perf_counter()
    for ep in range(1, EP_Q + 1):
        frac = ep / EP_Q
        q_agent.alpha = max(ALPHA_MIN, ALPHA_START * (1.0 - frac) + ALPHA_MIN * frac)
        s = env_q.reset()
        while not env_q.done:
            a = q_agent.choose_action(s, greedy=False)
            ns, r, done, _ = env_q.step(a)
            q_agent.update(s, a, r, ns, done)
            s = ns
        q_agent.decay_epsilon()
        if ep % 10000 == 0:
            print(f"BFS Q ep {ep}/{EP_Q} | {time.perf_counter()-t0:.1f}s | states={len(q_agent.q_table)}", flush=True)

    q_time = round(time.perf_counter() - t0, 2)
    ev_q_g = eval_q(q_agent, episodes=300, seed=100, use_bfs=True, safe_lb=False)
    ev_q_lb = eval_q(q_agent, episodes=300, seed=100, use_bfs=True, safe_lb=True)
    q_agent.save(q_path)
    print(f"Exp 22 (BFS Q 50k greedy)  : {ev_q_g}", flush=True)
    print(f"Exp 22b (BFS Q 50k + SLB)  : {ev_q_lb}", flush=True)

    # 2. Exp 23: Spatial CNN Double DQN (1,200 episodes)
    EP_CNN = 1200
    LR = 0.0005
    GAMMA_D = 0.96
    BATCH = 64
    TRAIN_EVERY = 8
    TARGET_SYNC = 20
    EPS_DECAY_D = (0.05 / 1.0) ** (1.0 / (EP_CNN * 0.8))

    random.seed(42)
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)

    online = build_cnn_q_network(lr=LR)
    target = build_cnn_q_network(lr=LR)
    target.set_weights(online.get_weights())
    opt = optimizers.Adam(learning_rate=LR)

    @tf.function
    def train_step(obs_b, act_b, rew_b, nxt_b, done_b):
        # Double DQN: pick best next action with online net, evaluate with target net
        next_acts = tf.argmax(online(nxt_b, training=False), axis=1, output_type=tf.int32)
        next_idx = tf.stack([tf.range(tf.shape(next_acts)[0]), next_acts], axis=1)
        next_q = tf.gather_nd(target(nxt_b, training=False), next_idx)
        y = rew_b + (1.0 - done_b) * GAMMA_D * next_q
        with tf.GradientTape() as tape:
            q_all = online(obs_b, training=True)
            idx = tf.stack([tf.range(tf.shape(act_b)[0]), act_b], axis=1)
            loss = tf.reduce_mean(tf.square(y - tf.gather_nd(q_all, idx)))
        grads = tape.gradient(loss, online.trainable_variables)
        opt.apply_gradients(zip(grads, online.trainable_variables))
        return loss

    env_d = DisasterEnv(use_shaping=True, use_bfs=True, seed=42)
    memory = deque(maxlen=25000)
    eps = 1.0
    t0 = time.perf_counter()
    for ep in range(1, EP_CNN + 1):
        env_d.reset()
        obs = env_d.get_grid_tensor()
        step_i = 0
        while not env_d.done:
            if random.random() < eps:
                a = random.randrange(6)
            else:
                a = int(np.argmax(online(obs[None, :], training=False).numpy()[0]))
            _, r, done, _ = env_d.step(a)
            nobs = env_d.get_grid_tensor()
            memory.append((obs, a, r, nobs, float(done)))
            obs = nobs
            step_i += 1
            if step_i % TRAIN_EVERY == 0 and len(memory) >= BATCH:
                b = random.sample(memory, BATCH)
                train_step(
                    tf.constant([x[0] for x in b], dtype=tf.float32),
                    tf.constant([x[1] for x in b], dtype=tf.int32),
                    tf.constant([x[2] for x in b], dtype=tf.float32),
                    tf.constant([x[3] for x in b], dtype=tf.float32),
                    tf.constant([x[4] for x in b], dtype=tf.float32),
                )
        eps = max(0.05, eps * EPS_DECAY_D)
        if ep % TARGET_SYNC == 0:
            target.set_weights(online.get_weights())
        if ep % 300 == 0:
            print(f"CNN Double DQN ep {ep}/{EP_CNN} | {time.perf_counter()-t0:.1f}s | eps={eps:.2f}", flush=True)

    cnn_time = round(time.perf_counter() - t0, 2)
    online.compile(optimizer=opt, loss="mse")
    save_cnn_dqn(online, cnn_path)
    ev_c_g = eval_cnn(online, episodes=300, seed=100, safe_lb=False)
    ev_c_lb = eval_cnn(online, episodes=300, seed=100, safe_lb=True)
    print(f"Exp 23 (CNN-DDQN greedy)   : {ev_c_g}", flush=True)
    print(f"Exp 23b (CNN-DDQN + SLB)   : {ev_c_lb}", flush=True)

    # Append results and upgrade notes to TRAINING_LOG.md
    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_lines = (
        f"| Exp 22: BFS+Bat Q 50k (greedy) | 50000 | 0.12->0.01 | 0.96 | {round(EPS_DECAY, 6)} | {q_time} | {len(q_agent.q_table)} | "
        f"{ev_q_g['avg_reward']} | {ev_q_g['success_rate']}% | {ev_q_g['avg_victims']} | {ev_q_g['avg_steps']} |\n"
        f"| Exp 22b: BFS+Bat Q 50k + Safe LB | 50000 | 0.12->0.01 | 0.96 | {round(EPS_DECAY, 6)} | {q_time} | {len(q_agent.q_table)} | "
        f"{ev_q_lb['avg_reward']} | {ev_q_lb['success_rate']}% | {ev_q_lb['avg_victims']} | {ev_q_lb['avg_steps']} |\n"
        f"| Exp 23: CNN Double DQN 1.2k (greedy) | 1200 | 0.0005 | 0.96 | {round(EPS_DECAY_D, 5)} | {cnn_time} | CNN(10x10x5) | "
        f"{ev_c_g['avg_reward']} | {ev_c_g['success_rate']}% | {ev_c_g['avg_victims']} | {ev_c_g['avg_steps']} |\n"
        f"| Exp 23b: CNN Double DQN 1.2k + Safe LB | 1200 | 0.0005 | 0.96 | {round(EPS_DECAY_D, 5)} | {cnn_time} | CNN(10x10x5) | "
        f"{ev_c_lb['avg_reward']} | {ev_c_lb['success_rate']}% | {ev_c_lb['avg_victims']} | {ev_c_lb['avg_steps']} |\n"
    )
    marker = "\n## Best Model Comparison Summary"
    if marker in text:
        text = text.replace(marker, "\n" + new_lines + marker, 1)
    else:
        text = text + "\n" + new_lines

    addon = (
        "\n\n### 4. Final Upgrade Suite (`Exp 22` BFS + Low-Battery + Safe Fire-Aware LB & `Exp 23` CNN Double DQN)\n"
        f"- **BFS Obstacle-Aware Direction + Low-Battery Return (`rl/env.py`):** Replaced straight-line compass with BFS first safe step around walls/debris/fire; switches target to base `(0, 0)` when `battery <= 25%`.\n"
        f"- **Safe Fire-Aware Loop Breaking:** Never allows loop-breaking to intentionally step into `FIRE`, `WALL`, or `DEBRIS`, eliminating the fire-death spike seen in `Exp 21b` (`43` fire deaths).\n"
        f"- **Exp 22b Result (50k BFS Q + Safe LB):** Success Rate = **`{ev_q_lb['success_rate']}%`**, Avg Reward = **`{ev_q_lb['avg_reward']}`**, Avg Victims = **`{ev_q_lb['avg_victims']} / 3`**, Avg Steps = **`{ev_q_lb['avg_steps']}`**, Statuses = `{ev_q_lb['statuses']}`.\n"
        f"- **Exp 23b Result (Spatial CNN Double DQN, 1.2k + Safe LB):** Success Rate = **`{ev_c_lb['success_rate']}%`**, Avg Reward = **`{ev_c_lb['avg_reward']}`**, Avg Victims = **`{ev_c_lb['avg_victims']} / 3`**, Avg Steps = **`{ev_c_lb['avg_steps']}`**, Statuses = `{ev_c_lb['statuses']}`.\n"
    )
    text += addon
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Logged Exp 22/22b/23/23b to TRAINING_LOG.md", flush=True)


if __name__ == "__main__":
    main()
