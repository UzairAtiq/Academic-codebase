# Aegis RL Training Log & Engineering Changelog

All experiments ran on `DisasterEnv` (10x10 grid, 3 random hidden victims, `p_slip=0.05`, `p_fire_spread=0.01`, `p_aftershock=0.01`, `max_battery=100`, `max_steps=150`).
Final evaluations always run on the **unshaped** reward function over unseen episodes (`seed=100`) so comparisons remain fair.

## Experiment Results

| Experiment | Episodes | Alpha | Gamma | Decay | Time (s) | Q-States | Avg Reward | Success Rate | Avg Victims | Avg Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Baseline | 300 | - | - | - | 0.1 | 0 | -283.61 | 0.0% | 0.23 | 97.6 |
| Exp 1: Conservative (a=0.10, g=0.90, 3k) | 3000 | 0.1 | 0.9 | 0.9985 | 3.98 | 3502 | 20.17 | 24.0% | 1.59 | 77.2 |
| Exp 2: Balanced (a=0.15, g=0.95, 5k) | 5000 | 0.15 | 0.95 | 0.9992 | 5.49 | 3991 | -47.1 | 16.3% | 1.31 | 89.7 |
| Exp 3: Long-Horizon (a=0.10, g=0.98, 6k) | 6000 | 0.1 | 0.98 | 0.9993 | 6.99 | 4061 | -64.28 | 16.3% | 1.11 | 92.5 |
| Exp 4: Fast LR (a=0.25, g=0.92, 5k) | 5000 | 0.25 | 0.92 | 0.9992 | 5.73 | 4016 | -49.57 | 13.7% | 1.37 | 97.0 |
| Exp 5: Deep Train (a=0.12, g=0.95, 8k) | 8000 | 0.12 | 0.95 | 0.9995 | 9.07 | 4453 | 76.2 | 29.3% | 1.82 | 88.6 |
| Exp 6: Slow Decay (a=0.10, g=0.93, 8k) | 8000 | 0.1 | 0.93 | 0.9996 | 8.35 | 4357 | 6.1 | 23.0% | 1.48 | 84.3 |
| Exp 7: High Gamma (a=0.08, g=0.99, 8k) | 8000 | 0.08 | 0.99 | 0.9995 | 8.97 | 4351 | 19.1 | 24.3% | 1.47 | 89.2 |
| Exp 8: Aggressive (a=0.30, g=0.95, 4k) | 4000 | 0.3 | 0.95 | 0.9988 | 4.41 | 3887 | -116.73 | 7.3% | 0.86 | 107.8 |
| Exp 9: Extended (a=0.10, g=0.95, 15k) | 15000 | 0.1 | 0.95 | 0.99975 | 18.04 | 5004 | 59.23 | 31.7% | 1.59 | 104.6 |
| Exp 10: Low LR Deep (a=0.06, g=0.95, 20k) | 20000 | 0.06 | 0.95 | 0.99982 | 22.83 | 5281 | 19.07 | 25.3% | 1.5 | 96.1 |
| Exp 11: High Gamma (a=0.08, g=0.97, 20k) | 20000 | 0.08 | 0.97 | 0.9998 | 22.54 | 5378 | 154.63 | 43.3% | 2.09 | 84.7 |
| Exp 12: Ultra Deep (a=0.05, g=0.95, 25k) | 25000 | 0.05 | 0.95 | 0.99985 | 26.46 | 5539 | 76.21 | 34.0% | 1.7 | 89.6 |
| Exp 13: Balanced 30k (a=0.08, g=0.94, 30k) | 30000 | 0.08 | 0.94 | 0.99988 | 31.11 | 5806 | -58.12 | 14.0% | 1.26 | 111.6 |
| Exp 14: Fine Tune (a=0.12, g=0.92, 25k) | 25000 | 0.12 | 0.92 | 0.99985 | 26.8 | 5824 | 46.72 | 29.0% | 1.66 | 91.1 |
| Exp 11 + Loop Break (eps=0.05) | 20000 | 0.08 | 0.97 | 0.9998 | 0.31 | 5394 | 135.78 | 47.3% | 2.09 | 82.1 |
| Exp 15: Shaped Q (greedy) | 20000 | 0.08 | 0.97 | 0.9998 | 21.04 | 5561 | 27.19 | 28.3% | 1.54 | 104.4 |
| Exp 15b: Shaped Q + Loop Break | 20000 | 0.08 | 0.97 | 0.9998 | 21.04 | 5561 | 65.21 | 37.7% | 1.95 | 85.3 |
| Exp 16: Shaped Q 30k (greedy) | 30000 | 0.06 | 0.96 | 0.99987 | 27.39 | 6207 | 203.69 | 53.0% | 2.32 | 73.0 |
| Exp 16b: Shaped Q 30k + Loop Break | 30000 | 0.06 | 0.96 | 0.99987 | 27.39 | 6207 | 244.66 | 65.0% | 2.46 | 63.4 |
| Exp 17: DQN Shaped (greedy) | 400 | 0.001 | 0.95 | 0.992 | 43.18 | MLP(107) | -253.54 | 4.5% | 0.99 | 94.7 |
| Exp 17b: DQN Shaped + Loop Break | 400 | 0.001 | 0.95 | 0.992 | 43.18 | MLP(107) | -259.98 | 6.0% | 1.04 | 89.5 |

| Exp 18: Exp 16 +1k cont (greedy) | 31000 | 0.06 | 0.96 | 0.9985 | 0.9 | 6288 | 252.25 | 62.7% | 2.36 | 62.3 |
| Exp 18b: Exp 16 +1k cont + Loop Break | 31000 | 0.06 | 0.96 | 0.9985 | 0.9 | 6288 | 264.58 | 69.0% | 2.49 | 58.8 |

| Exp 19: DQN 5k Local (greedy) | 5000 | 0.0005 | 0.96 | 0.9992 | 273.15 | MLP(107) | -39.03 | 27.3% | 1.76 | 66.1 |
| Exp 19b: DQN 5k Local + Loop Break | 5000 | 0.0005 | 0.96 | 0.9992 | 273.15 | MLP(107) | -0.02 | 24.3% | 1.78 | 55.2 |

| Exp 20: DQN 10k Cont (greedy) | 10000 | 0.0003 | 0.96 | 0.9996 | 290.77 | MLP(107) | 0.46 | 31.0% | 1.82 | 61.8 |
| Exp 20b: DQN 10k Cont + Loop Break | 10000 | 0.0003 | 0.96 | 0.9996 | 290.77 | MLP(107) | 30.05 | 31.0% | 1.83 | 54.0 |

| Exp 21: Q Table 200k (greedy) | 200000 | 0.12->0.01 | 0.96 | 0.999973 | 195.08 | 8662 | 317.59 | 74.0% | 2.6 | 67.5 |
| Exp 21b: Q Table 200k + Loop Break | 200000 | 0.12->0.01 | 0.96 | 0.999973 | 195.08 | 8662 | 312.84 | 75.7% | 2.61 | 57.6 |

| Exp 22: BFS+Bat Q 50k (greedy) | 50000 | 0.12->0.01 | 0.96 | 0.999892 | 227.3 | 4852 | 351.66 | 78.7% | 2.69 | 63.8 |
| Exp 22b: BFS+Bat Q 50k + Safe LB | 50000 | 0.12->0.01 | 0.96 | 0.999892 | 227.3 | 4852 | 361.45 | 82.7% | 2.74 | 55.9 |

| Exp 23: BFS+Bat Q 150k (greedy) | 150000 | 0.04->0.005 | 0.96 | 0.999976 | 361.83 | 5625 | 344.88 | 76.0% | 2.66 | 61.4 |
| Exp 23b: BFS+Bat Q 150k + Safe LB | 150000 | 0.04->0.005 | 0.96 | 0.999976 | 361.83 | 5625 | 365.93 | 83.0% | 2.72 | 53.7 |

| Exp 24: BFS+Bat Q 350k (greedy) | 350000 | 0.03->0.002 | 0.96 | 0.999985 | 593.18 | 6206 | 390.98 | 87.0% | 2.78 | 52.8 |
| Exp 24b: BFS+Bat Q 350k + Safe LB | 350000 | 0.03->0.002 | 0.96 | 0.999985 | 593.18 | 6206 | 409.21 | 91.3% | 2.84 | 44.1 |

## Best Model Comparison Summary
- **Best Tabular Q-Learning (`Exp 16` + Loop Break):** Success Rate = `65.0%`, Avg Reward = `244.66`, Avg Victims = `2.46 / 3`, Avg Steps = `63.4`.
- **DQN (`Exp 17b`, + Loop Break):** Success Rate = `6.0%`, Avg Reward = `-259.98`, Avg Victims = `1.04 / 3`, Avg Steps = `89.5`.
- **Saved Weights:** `saved_models/q_table.pkl` (`Exp 16`) and `saved_models/dqn_model.keras` (`Exp 17`).

## Failure Mode Diagnosis (Why the Agent Got Stuck in Loops)
Diagnosing `Exp 11` over 100 unseen greedy episodes (`epsilon=0`) showed:
- `all_rescued`: `30` (30%)
- `battery_empty`: `48` (48%) — mostly caused by 2-cell back-and-forth loops (`A <-> B`)
- `died_in_fire`: `14` (14%)
- `max_steps`: `8` (8%)

## Changes Made & Why Each Change Was Necessary

### 1. Inference Loop Breaking (`eval_epsilon=0.05` + recent-cell masking)
- **Problem:** Under pure greedy execution (`epsilon=0`), if state `A` points to `B` and state `B` points to `A`, the agent bounces forever until battery hits `0`.
- **Change:** Updated `choose_action()` in both `rl/q_agent.py` and `rl/dqn_agent.py` (and `/api/step` in `app.py`) to track the last 3 visited cells, mask immediate backtrack moves when alternatives exist, and use `eval_epsilon=0.05` to escape cycles.
- **Result:** On the exact same `Exp 11` Q-table, success rate moved from `43.3%` -> `47.3%` and avg victims from `2.09` -> `2.09`.

### 2. Distance-Based Reward Shaping (`use_shaping=True` in `rl/env.py`)
- **Problem:** Sparse rewards (`+100` only at the victim cell, `-1` per step) decay exponentially over 20+ steps (`gamma^steps`), leaving distant corridors with weak, flat Q-values.
- **Change:** Added optional training-time shaping: `+2` when reducing Manhattan distance to the nearest detected unrescued victim, `-2` when moving farther away. Evaluation remains strictly **unshaped**.
- **Result:** `Exp 15b` (Shaped Q, 20k) achieved `37.7%` success / `1.95` victims; `Exp 16b` (Shaped Q, 30k) achieved `65.0%` success / `2.46` victims.

### 3. Algorithm Upgrade — Deep Q-Network (`rl/dqn_agent.py`)
- **Problem:** Tabular Q-learning only sees a local 4-bit danger mask and 4-way compass direction; when aftershocks or spreading fires create unseen state tuples, it falls back to zero Q-values.
- **Change:** Added `env.get_obs()` returning a normalized `107`-dim vector (full 10x10 grid + agent pos + battery + rescued ratio + victim delta) and built a Keras MLP DQN (`128 -> 128 -> 6`) with replay buffer (`15,000`) and target network sync every `20` episodes.
- **Result:** After `400` CPU episodes (`43.18s`), DQN reached `6.0%` success / `1.04` victims (`-259.98` avg reward).

## Why Both Options Remain Available
- Tabular Q-learning converges much faster on CPU (`~22s` for `20,000` episodes) and is completely transparent for viva explanation.
- DQN provides full-grid generalization for unseen dynamic fire/debris layouts and can be extended further with more training episodes or a CNN encoder.


### 4. BFS Obstacle-Aware Direction + Low-Battery Return + Safe Fire-Aware Loop Break (`Exp 22`)
- **BFS Direction (`rl/env.py`):** Replaced straight-line compass with first safe BFS step around walls, debris, and fire.
- **Low-Battery Return (`rl/env.py`):** When `battery <= 25%`, switches active target to base `(0, 0)` so the agent recharges instead of dying.
- **Safe Fire-Aware Loop Breaking (`app.py`, `rl/run_final_upgrades.py`):** Blocks backtracking without ever intentionally forcing moves into `FIRE`, `WALL`, or `DEBRIS` (`eval_epsilon=0.0`).
- **Result (`Exp 22b`, 50k):** Success Rate **`82.7%`** (`248/300`), Avg Reward **`+361.45`**, Avg Victims **`2.74 / 3`**, Avg Steps **`55.9`**, `battery_empty`: **`3` (1%)**, `died_in_fire`: **`22` (7.3%)**, `max_steps`: **`27`**.
- *(CNN Double DQN `Exp 23` was canceled mid-run per user request to focus strictly on Q-Learning.)*
