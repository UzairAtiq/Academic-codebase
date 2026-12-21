# Project Report Outline: Intelligent Autonomous Rescue Agent Using RL

## 1. Title & Problem Statement
- **Title:** Intelligent Autonomous Rescue Agent Using Tabular Q-Learning
- **Problem:** Navigate an uncertain 10×10 earthquake-hit building to locate and rescue 3 hidden victims while avoiding walls, debris, spreading fires, stochastic movement slips, and limited battery.

## 2. Environment Formulation (MDP)
- **Grid:** 10×10 building with base/charging station at `(0, 0)`, static walls, initial debris, initial fire hotspots, and 3 randomly placed hidden victims.
- **Uncertainty:**
  - Movement slip probability `p_slip = 0.05`
  - Fire spread probability `p_fire_spread = 0.01` per step (capped at 10 cells)
  - Aftershock debris probability `p_aftershock = 0.01` per step (capped at 12 cells)
- **State Space (Compact Tuple):**
  `(agent_pos, battery_bucket, has_rescued_flag, nearby_dangers_4bit, nearest_victim_dir)`
- **Action Space (6 Actions):** `up`, `down`, `left`, `right`, `rescue`, `recharge`.
- **Reward Function:**
  - Rescue victim: `+100` (plus `+200` bonus when all 3 are rescued)
  - Step cost: `-1`
  - Hit wall/debris: `-5`
  - Enter fire: `-50` (terminal)
  - Battery empty: `-100` (terminal)
  - Invalid rescue/recharge: `-2`

## 3. Tabular Q-Learning Algorithm
- Sparse dictionary Q-table (`state -> np.zeros(6)`).
- Epsilon-greedy action selection with exponential decay (`1.0 -> 0.05`).
- Bellman update: $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$.
- Persistence via `pickle` (`saved_models/q_table.pkl`).

## 4. Web Application & Visualization
- **Backend:** Flask (`app.py`) serving `/api/state`, `/api/step`, `/api/reset`, `/api/train`, `/api/load`, `/api/evaluate`.
- **Frontend:** HTML/CSS/plain JS animated 10×10 grid with live battery, reward, steps, rescued count, and hyperparameter inputs.

## 5. Experimental Evaluation (Observed Results, 3,000 Training Episodes / 200 Greedy Eval Episodes)
| Agent / Configuration | Avg Reward | Success Rate (%) | Avg Victims Rescued | Avg Steps | Q-States |
|---|---:|---:|---:|---:|---:|
| Random Agent (Baseline) | -285.36 | 0.0% | 0.23 | 99.2 | - |
| Config A (`alpha=0.1, gamma=0.90`) | **21.35** | **24.0%** | **1.59** | **76.3** | 3,492 |
| Config B (`alpha=0.2, gamma=0.95`) | -117.31 | 7.5% | 0.61 | 128.6 | 3,571 |
| Config C (`alpha=0.3, gamma=0.99`) | -86.61 | 7.0% | 1.18 | 95.8 | 3,542 |

- **Graphs:** `static/plots/evaluation.png` (reward, success rate, victims rescued, steps per episode) and `static/plots/comparison.png`.

## 6. Conclusion & Future Work
- Tabular Q-learning with `alpha=0.1, gamma=0.90` outperformed the random baseline by `+306.71` average reward and rescued nearly 7× more victims on average.
- **Limitations & Future Work:** Tabular Q-learning struggles when dynamic obstacles (aftershocks/fires) alter paths unseen during training; Deep Q-Networks (DQN) or Double DQN with a full grid observation tensor would generalize better.
