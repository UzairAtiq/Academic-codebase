"""Continue training saved_models/dqn_model.keras for 5,000 more episodes (10k total)."""

import os
import sys
import time
import random
from collections import deque
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, optimizers

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from rl.env import DisasterEnv
from rl.train_dqn_local import build_net, eval_dqn


def main():
    EXTRA_EPISODES = 5000
    GAMMA = 0.96
    LR = 0.0003
    BATCH_SIZE = 128
    BUFFER_SIZE = 50000
    TRAIN_EVERY = 8
    TARGET_SYNC_EP = 25
    EPS_START, EPS_MIN, EPS_DECAY = 0.15, 0.02, 0.9996
    SEED = 123

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    model_path = os.path.join(PROJECT_DIR, "saved_models", "dqn_model.keras")
    log_path = os.path.join(PROJECT_DIR, "TRAINING_LOG.md")

    online = models.load_model(model_path)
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

    env = DisasterEnv(use_shaping=True, seed=SEED)
    memory = deque(maxlen=BUFFER_SIZE)
    eps = EPS_START
    hist_r, hist_v, hist_s = [], [], []
    t0 = time.perf_counter()

    for ep in range(1, EXTRA_EPISODES + 1):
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
                f"ep {ep:5d}/{EXTRA_EPISODES} (total {5000+ep}) | {elapsed:6.1f}s "
                f"| r={np.mean(hist_r[-200:]):6.1f} | rescued={np.mean(hist_v[-200:]):.2f} "
                f"| success={100*np.mean(hist_s[-200:]):5.1f}% | eps={eps:.3f}",
                flush=True,
            )
        if ep % 1000 == 0:
            online.save(model_path)

    total_time = round(time.perf_counter() - t0, 2)
    online.compile(optimizer=opt, loss="mse")
    online.save(model_path)

    ev_g = eval_dqn(online, episodes=300, seed=100, eval_eps=0.0, anti_loop=False)
    ev_lb = eval_dqn(online, episodes=300, seed=100, eval_eps=0.05, anti_loop=True)
    print(f"\nDONE in {total_time}s (10,000 total DQN episodes)", flush=True)
    print("DQN 10k Greedy     :", ev_g, flush=True)
    print("DQN 10k Loop Break :", ev_lb, flush=True)

    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    new_lines = (
        f"| Exp 20: DQN 10k Cont (greedy) | 10000 | 0.0003 | 0.96 | 0.9996 | {total_time} | MLP(107) | "
        f"{ev_g['avg_reward']} | {ev_g['success_rate']}% | {ev_g['avg_victims']} | {ev_g['avg_steps']} |\n"
        f"| Exp 20b: DQN 10k Cont + Loop Break | 10000 | 0.0003 | 0.96 | 0.9996 | {total_time} | MLP(107) | "
        f"{ev_lb['avg_reward']} | {ev_lb['success_rate']}% | {ev_lb['avg_victims']} | {ev_lb['avg_steps']} |\n"
    )
    marker = "\n## Best Model Comparison Summary"
    if marker in text:
        text = text.replace(marker, "\n" + new_lines + marker, 1)
    else:
        text = text + "\n" + new_lines

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("Logged Exp 20 & 20b to TRAINING_LOG.md", flush=True)


if __name__ == "__main__":
    main()
