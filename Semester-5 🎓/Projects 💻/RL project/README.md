# Intelligent Autonomous Rescue Agent Using Reinforcement Learning

**Course:** Reinforcement Learning / Artificial Intelligence (BS AI, 5th Semester)

## Folder Structure
```text
RL project/
├── app.py                  # Flask backend & API endpoints
├── requirements.txt        # Python dependencies
├── README.md               # Run instructions & overview
├── REPORT_OUTLINE.md       # Project report outline with observed metrics
├── rl/
│   ├── __init__.py
│   ├── env.py              # 10x10 disaster grid environment
│   ├── q_agent.py          # Tabular Q-learning from scratch (NumPy/dict)
│   └── evaluate.py         # Random vs Q-agent comparison & Matplotlib plots
├── saved_models/
│   └── q_table.pkl         # Saved trained Q-table
├── static/
│   ├── style.css
│   ├── app.js
│   └── plots/              # evaluation.png & comparison.png
└── templates/
    └── index.html
```

## How to Run

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Test RL training & generate evaluation plots in terminal:**
   ```bash
   python rl/evaluate.py
   ```
   This trains 3 Q-learning configurations vs. a Random Agent, saves the best Q-table to `saved_models/q_table.pkl`, and writes `static/plots/evaluation.png` and `static/plots/comparison.png`.

3. **Start the Flask web app:**
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5055** in your browser.
   - Use **Train** to train with custom `episodes`, `alpha`, `gamma`, `epsilon`.
   - Use **Run Trained Agent**, **Pause**, **Reset**, and **Load Q-Table** to animate and inspect the agent live.
