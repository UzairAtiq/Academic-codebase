"""Fast local @tf.function DQN training (5,000 episodes) with evaluation & logging."""

import os
import sys
import time
import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv, MOVE_DELTAS


def build_net(obs_dim=107, num_actions=6):
    return models.Sequential([
        layers.Input(shape=(obs_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_actions, activation="linear"),
    ])


def eval_dqn(model, episodes=300, seed=100, eval_eps=0.05, anti_loop=True):
    ev_env = DisasterEnv(use_shaping=False, seed=seed)
    rewards, victims, success, steps = [], [], [], []
    statuses = {"all_rescued": 0, "battery_empty": 0, "died_in_fire": 0, "max_steps": 0}
    rng = random.Random(seed)
    for _ in range(episodes):
        ev_env.reset()
        obs = ev_env.get_obs()
        tot, recent = 0.0, [ev_env.agent_pos]
        while not ev_env.done:
            blocked = set()
            if anti_loop and len(recent) >= 2:
                ar, ac = ev_env.agent_pos
                for act, (dr, dc) in MOVE_DELTAS.items():
                    if (ar + dr, ac + dc) in recent[-3:]:
                        blocked.add(act)
            if eval_eps > 0 and rng.random() < eval_eps:
                cands = [a for a in range(6) if a not in blocked]
                act = rng.choice(cands) if cands else rng.randrange(6)
            else:
                q = model(obs[None, :], training=False).numpy()[0].copy()
                for a in blocked:
                    q[a] = -1e18
                act = int(np.argmax(q))
            _, r, _, _ = ev_env.step(act)
            obs = ev_env.get_obs()
            recent.append(ev_env.agent_pos)
            tot += r
        rewards.append(tot)
        victims.append(len(ev_env.rescued))
        success.append(1 if ev_env.status == "all_rescued" else 0)
        steps.append(ev_env.steps)
        statuses[ev_env.status] += 1
    return {
        "avg_reward": round(float(np.mean(rewards)), 2),
        "success_rate": round(float(100 * np.mean(success)), 1),
        "avg_victims": round(float(np.mean(victims)), 2),
        "avg_steps": round(float(np.mean(steps)), 1),
        "statuses": statuses,
    }


def main():
    EPISODES = 5000
    GAMMA = 0.96
    LR = 0.0005
    BATCH_SIZE = 128
    BUFFER_SIZE = 50000
    TRAIN_EVERY = 8
    TARGET_SYNC_EP = 25
    EPS_START, EPS_MIN, EPS_DECAY = 1.0, 0.02, 0.9992
    SEED = 42

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    models_dir = os.path.join(PROJECT_DIR, "saved_models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "dqn_model.keras")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")

    env = DisasterEnv(use_shaping=True, seed=SEED)
    online = build_net()
    target = build_net()
    target.set_weights(online.get_weights())
    opt = optimizers.Adam(learning_rate=LR)

    @tf.function
    def train_step(obs_b, act_b, rew_b, nxt_b, done_b):
        next_q = tf.reduce_max(target(nxt_b, training=False), axis=1)
        y = rew_b + (1.0 - done_b) * GAMMA * next_q
        with tf.GradientTape() as tape:
            q_all = online(obs_b, training=True)
            idx = tf.stack([tf.range(tf.shape(act_b)[0]), act_b], axis=1)
            q_pred = tf.gather_nd(q_all, idx)
            loss = tf.reduce_mean(tf.square(y - q_pred))
        grads = tape.gradient(loss, online.trainable_variables)
        opt.apply_gradients(zip(grads, online.trainable_variables))
        return loss

    memory = deque(maxlen=BUFFER_SIZE)
    eps = EPS_START
    hist_r, hist_v, hist_s = [], [], []
    t0 = time.perf_counter()

    for ep in range(1, EPISODES + 1):
        env.reset()
        obs = env.get_obs()
        tot, step_i = 0.0, 0
        while not env.done:
            if random.random() < eps:
                action = random.randrange(6)
            else:
                q = online(obs[None, :], training=False).numpy()[0]
                action = int(np.argmax(q))
            _, r, done, _ = env.step(action)
            next_obs = env.get_obs()
            memory.append((obs, action, r, next_obs, float(done)))
            obs = next_obs
            tot += r
            step_i += 1
            if step_i % TRAIN_EVERY == 0 and len(memory) >= BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                train_step(
                    tf.constant([b[0] for b in batch], dtype=tf.float32),
                    tf.constant([b[1] for b in batch], dtype=tf.int32),
                    tf.constant([b[2] for b in batch], dtype=tf.float32),
                    tf.constant([b[3] for b in batch], dtype=tf.float32),
                    tf.constant([b[4] for b in batch], dtype=tf.float32),
                )

        eps = max(EPS_MIN, eps * EPS_DECAY)
        if ep % TARGET_SYNC_EP == 0:
            target.set_weights(online.get_weights())

        hist_r.append(tot)
        hist_v.append(len(env.rescued))
        hist_s.append(1 if env.status == "all_rescued" else 0)

        if ep % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"ep {ep:5d}/{EPISODES} | {elapsed:6.1f}s | r={np.mean(hist_r[-200:]):6.1f} "
                f"| rescued={np.mean(hist_v[-200:]):.2f} | success={100*np.mean(hist_s[-200:]):5.1f}% | eps={eps:.3f}",
                flush=True,
            )
        if ep % 1000 == 0:
            online.save(model_path)

    total_time = round(time.perf_counter() - t0, 2)
    online.compile(optimizer=opt, loss="mse")
    online.save(model_path)

    ev_g = eval_dqn(online, episodes=300, seed=100, eval_eps=0.0, anti_loop=False)
    ev_lb = eval_dqn(online, episodes=300, seed=100, eval_eps=0.05, anti_loop=True)
    print(f"\nDONE in {total_time}s", flush=True)
    print("DQN 5k Greedy     :", ev_g, flush=True)
    print("DQN 5k Loop Break :", ev_lb, flush=True)

    # Append results to TRAINING_LOG.md
    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_lines = (
        f"| Exp 19: DQN 5k Local (greedy) | 5000 | 0.0005 | 0.96 | 0.9992 | {total_time} | MLP(107) | "
        f"{ev_g['avg_reward']} | {ev_g['success_rate']}% | {ev_g['avg_victims']} | {ev_g['avg_steps']} |\n"
        f"| Exp 19b: DQN 5k Local + Loop Break | 5000 | 0.0005 | 0.96 | 0.9992 | {total_time} | MLP(107) | "
        f"{ev_lb['avg_reward']} | {ev_lb['success_rate']}% | {ev_lb['avg_victims']} | {ev_lb['avg_steps']} |\n"
    )
    marker = "\n## Best Model Comparison Summary"
    if marker in text:
        text = text.replace(marker, "\n" + new_lines + marker, 1)
    else:
        text = text + "\n" + new_lines

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Logged Exp 19 & 19b to TRAINING_LOG.md", flush=True)


if __name__ == "__main__":
    main()
