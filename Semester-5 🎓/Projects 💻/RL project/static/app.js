let runTimer = null;

const CELL_WALL = 1;
const CELL_DEBRIS = 2;
const CELL_FIRE = 3;
const CELL_BASE = 4;

function posKey(r, c) { return `${r},${c}`; }

function renderState(data) {
  const gridEl = document.getElementById("grid");
  gridEl.innerHTML = "";

  const rescuedSet = new Set(data.rescued.map(p => posKey(p[0], p[1])));
  const detectedSet = new Set(data.detected.map(p => posKey(p[0], p[1])));
  const victimSet = new Set(data.victims.map(p => posKey(p[0], p[1])));
  const [ar, ac] = data.agent_pos;

  for (let r = 0; r < data.grid_size; r++) {
    for (let c = 0; c < data.grid_size; c++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      const val = data.grid[r][c];
      const key = posKey(r, c);

      if (val === CELL_WALL) {
        cell.classList.add("wall");
        cell.textContent = "🧱";
      } else if (val === CELL_DEBRIS) {
        cell.classList.add("debris");
        cell.textContent = "🪨";
      } else if (val === CELL_FIRE) {
        cell.classList.add("fire");
        cell.textContent = "🔥";
      } else if (val === CELL_BASE) {
        cell.classList.add("base");
        cell.textContent = "🔋";
      }

      if (victimSet.has(key) && !rescuedSet.has(key)) {
        cell.classList.add(detectedSet.has(key) ? "victim-detected" : "victim-hidden");
        cell.textContent = "🆘";
      }

      if (r === ar && c === ac) {
        cell.classList.add("agent");
        cell.textContent = "🤖";
      }

      gridEl.appendChild(cell);
    }
  }

  document.getElementById("stat-battery").textContent = `${data.battery} / ${data.max_battery}`;
  document.getElementById("stat-reward").textContent = data.total_reward ?? 0;
  document.getElementById("stat-steps").textContent = `${data.steps} / ${data.max_steps}`;
  document.getElementById("stat-victims").textContent = `${data.rescued.length} / ${data.victims.length}`;
  document.getElementById("stat-qstates").textContent = data.q_states ?? 0;
  document.getElementById("status-badge").textContent = data.status;
  document.getElementById("last-event").textContent = data.last_event || "-";
}

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  return res.json();
}

function stopRun() {
  if (runTimer) {
    clearInterval(runTimer);
    runTimer = null;
  }
}

document.getElementById("btn-reset").addEventListener("click", async () => {
  stopRun();
  const data = await fetchJSON("/api/reset", { method: "POST" });
  renderState(data);
});

document.getElementById("btn-pause").addEventListener("click", () => {
  stopRun();
});

document.getElementById("btn-run").addEventListener("click", () => {
  if (runTimer) return;
  runTimer = setInterval(async () => {
    const data = await fetchJSON("/api/step", { method: "POST" });
    renderState(data);
    if (data.done) stopRun();
  }, 220);
});

document.getElementById("btn-train").addEventListener("click", async () => {
  stopRun();
  const msgEl = document.getElementById("train-msg");
  msgEl.textContent = "Training Q-table... please wait.";

  const payload = {
    episodes: Number(document.getElementById("inp-episodes").value),
    alpha: Number(document.getElementById("inp-alpha").value),
    gamma: Number(document.getElementById("inp-gamma").value),
    epsilon: Number(document.getElementById("inp-epsilon").value),
  };

  const res = await fetchJSON("/api/train", { method: "POST", body: JSON.stringify(payload) });
  msgEl.textContent = `Trained ${res.episodes} eps (${res.q_states} states) | Greedy avg reward: ${res.greedy_eval.avg_reward} (Random: ${res.random_avg_reward}) | Success: ${res.greedy_eval.success_rate}%`;
  const st = await fetchJSON("/api/state");
  renderState(st);
});

document.getElementById("btn-load").addEventListener("click", async () => {
  stopRun();
  const res = await fetchJSON("/api/load", { method: "POST" });
  document.getElementById("train-msg").textContent = res.error || `Loaded Q-table (${res.q_states} states).`;
  const st = await fetchJSON("/api/state");
  renderState(st);
});

document.getElementById("btn-eval").addEventListener("click", async () => {
  const msgEl = document.getElementById("train-msg");
  msgEl.textContent = "Running 3-config evaluation & updating graphs...";
  await fetchJSON("/api/evaluate", { method: "POST" });
  const ts = Date.now();
  document.getElementById("plot-eval").src = `/static/plots/evaluation.png?t=${ts}`;
  document.getElementById("plot-comp").src = `/static/plots/comparison.png?t=${ts}`;
  msgEl.textContent = "Evaluation graphs updated!";
});

// Initial load
fetchJSON("/api/state").then(renderState);
