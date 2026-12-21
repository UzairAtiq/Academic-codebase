"""Flask Web Application serving the React + shadcn/ui Rescue Agent Dashboard."""

import os
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from rl.env import DisasterEnv, ACTION_NAMES, MOVE_DELTAS, WALL, DEBRIS, FIRE
from rl.q_agent import QLearningAgent, train_q_agent, run_random_agent
from rl.evaluate import evaluate_greedy, run_all_evaluations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QTABLE_PATH = os.path.join(BASE_DIR, "saved_models", "q_table.pkl")
DQN_PATH = os.path.join(BASE_DIR, "saved_models", "dqn_model.keras")
DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")
LOG_PATH = os.path.join(BASE_DIR, "TRAINING_LOG.md")

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"), static_url_path="/static")

# Global simulation state
env = DisasterEnv(use_shaping=False, use_bfs=True, seed=None)
agent = QLearningAgent.load(QTABLE_PATH) if os.path.exists(QTABLE_PATH) else QLearningAgent()
dqn_agent = None
active_model = "q_table"
current_reward = 0.0
last_event = "ready"
recent_positions = [env.agent_pos]


def _get_dqn():
    """Lazy-load saved Keras DQN model when user toggles to DQN."""
    global dqn_agent
    if dqn_agent is None and os.path.exists(DQN_PATH):
        from rl.dqn_agent import DQNAgent
        dqn_agent = DQNAgent.load(DQN_PATH)
    return dqn_agent


def _model_info_value():
    return len(agent.q_table) if active_model == "q_table" else "MLP 107"


@app.route("/")
def index():
    """Serve the built React application."""
    return send_from_directory(DIST_DIR, "index.html")


@app.route("/assets/<path:filename>")
def frontend_assets(filename):
    """Serve compiled Vite JS/CSS assets."""
    return send_from_directory(os.path.join(DIST_DIR, "assets"), filename)


@app.route("/api/state", methods=["GET"])
def api_state():
    """Return current environment state and live stats."""
    data = env.to_dict()
    data["total_reward"] = round(current_reward, 2)
    data["q_states"] = _model_info_value()
    data["active_model"] = active_model
    data["last_event"] = last_event
    return jsonify(data)


@app.route("/api/model", methods=["POST"])
def api_model():
    """Switch active inference policy between tabular Q Table and DQN."""
    global active_model, current_reward, last_event, recent_positions
    body = request.get_json(silent=True) or {}
    choice = body.get("model_type", "q_table")
    if choice not in ("q_table", "dqn"):
        return jsonify({"error": "Invalid model type"}), 400
    if choice == "dqn" and _get_dqn() is None:
        return jsonify({"error": "No saved DQN model found"}), 404

    active_model = choice
    env.reset()
    current_reward = 0.0
    recent_positions = [env.agent_pos]
    last_event = "switched to DQN" if choice == "dqn" else "switched to Q Table"
    data = env.to_dict()
    data["total_reward"] = 0.0
    data["q_states"] = _model_info_value()
    data["active_model"] = active_model
    data["last_event"] = last_event
    return jsonify(data)


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Reset the disaster grid for a fresh simulation episode."""
    global current_reward, last_event, recent_positions
    env.reset()
    current_reward = 0.0
    last_event = "reset"
    recent_positions = [env.agent_pos]
    data = env.to_dict()
    data["total_reward"] = 0.0
    data["q_states"] = _model_info_value()
    data["active_model"] = active_model
    data["last_event"] = last_event
    return jsonify(data)


@app.route("/api/step", methods=["POST"])
def api_step():
    """Advance the active agent by one step with loop-breaking."""
    global current_reward, last_event
    if env.done:
        data = env.to_dict()
        data["total_reward"] = round(current_reward, 2)
        data["q_states"] = _model_info_value()
        data["active_model"] = active_model
        data["last_event"] = f"done ({env.status})"
        return jsonify(data)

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
    safe_moves = [a for a in MOVE_DELTAS if a not in hazard_blocked]
    non_loop_safe = [a for a in safe_moves if a not in loop_blocked]
    blocked = (hazard_blocked | loop_blocked) if non_loop_safe else hazard_blocked

    if active_model == "dqn":
        active_dqn = _get_dqn()
        obs = env.get_obs()
        action = active_dqn.choose_action(obs, greedy=True, eval_epsilon=0.0, blocked_actions=blocked)
    else:
        state = env.get_state()
        action = agent.choose_action(state, greedy=True, eval_epsilon=0.0, blocked_actions=blocked)

    _, reward, _, info = env.step(action)
    recent_positions.append(env.agent_pos)
    current_reward += reward
    slip_note = " (slipped!)" if info.get("slipped") else ""
    last_event = f"{ACTION_NAMES[action]}{slip_note} -> {info.get('event')} ({reward:+d})"

    data = env.to_dict()
    data["total_reward"] = round(current_reward, 2)
    data["q_states"] = _model_info_value()
    data["active_model"] = active_model
    data["last_event"] = last_event
    return jsonify(data)


@app.route("/api/train", methods=["POST"])
def api_train():
    """Train a new shaped Q-learning agent with user-supplied hyperparameters and save Q-table."""
    global agent, current_reward, last_event, recent_positions
    body = request.get_json(silent=True) or {}
    episodes = int(body.get("episodes", 15000))
    alpha = float(body.get("alpha", 0.08))
    gamma = float(body.get("gamma", 0.96))
    epsilon = float(body.get("epsilon", 1.0))

    decay = (0.01 / max(epsilon, 0.01)) ** (1.0 / max(episodes, 1)) if epsilon > 0.01 else 1.0

    train_env = DisasterEnv(use_shaping=True, seed=42)
    agent = QLearningAgent(
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=0.01,
        epsilon_decay=decay,
        seed=42,
    )
    hist = train_q_agent(train_env, agent, episodes=episodes)
    agent.save(QTABLE_PATH)

    greedy_stats = evaluate_greedy(agent, episodes=100, seed=100)
    rand_hist = run_random_agent(DisasterEnv(seed=42), episodes=100)

    env.reset()
    current_reward = 0.0
    recent_positions = [env.agent_pos]
    last_event = f"trained {episodes} episodes"

    return jsonify({
        "status": "ok",
        "episodes": episodes,
        "q_states": len(agent.q_table),
        "train_last100_reward": round(float(np.mean(hist["rewards"][-100:])), 2),
        "greedy_eval": greedy_stats,
        "random_avg_reward": round(float(np.mean(rand_hist["rewards"])), 2),
        "state": env.to_dict(),
    })


@app.route("/api/load", methods=["POST"])
def api_load():
    """Load the saved Q-table from disk."""
    global agent, last_event
    if not os.path.exists(QTABLE_PATH):
        return jsonify({"error": "No saved Q-table found. Train first."}), 404
    agent = QLearningAgent.load(QTABLE_PATH)
    last_event = f"loaded Q-table ({len(agent.q_table)} states)"
    return jsonify({"status": "ok", "q_states": len(agent.q_table), "last_event": last_event})


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    """Regenerate evaluation plots comparing Random vs 3 Q-Learning configs."""
    summaries = run_all_evaluations(episodes=2000)
    return jsonify({"status": "ok", "summaries": summaries})


@app.route("/api/logs", methods=["GET"])
def api_logs():
    """Parse and return the Markdown table rows from TRAINING_LOG.md."""
    rows = []
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("|") and not line.startswith("| Experiment") and not line.startswith("|---"):
                    parts = [p.strip() for p in line.strip("|").split("|")]
                    if len(parts) == 11:
                        rows.append({
                            "name": parts[0],
                            "episodes": parts[1],
                            "alpha": parts[2],
                            "gamma": parts[3],
                            "decay": parts[4],
                            "time_s": parts[5],
                            "q_states": parts[6],
                            "avg_reward": parts[7],
                            "success_rate": parts[8],
                            "avg_victims": parts[9],
                            "avg_steps": parts[10],
                        })
    return jsonify({"rows": rows})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False)
