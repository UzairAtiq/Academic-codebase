import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Play,
  Pause,
  RotateCcw,
  Cpu,
  Download,
  BarChart3,
  Box,
  Activity,
} from "lucide-react";
import { Button } from "./components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card";
import { Badge, Input, Label } from "./components/ui/primitives";
import { DisasterGrid3D, type GridState } from "./components/DisasterGrid3D";

interface LogRow {
  name: string;
  episodes: string;
  alpha: string;
  gamma: string;
  decay: string;
  time_s: string;
  q_states: string;
  avg_reward: string;
  success_rate: string;
  avg_victims: string;
  avg_steps: string;
}

export function App() {
  const [state, setState] = useState<GridState | null>(null);
  const [running, setRunning] = useState(false);
  const [training, setTraining] = useState(false);
  const [is3D, setIs3D] = useState(true);
  const [activeTab, setActiveTab] = useState<"sim" | "eval">("sim");
  const [trainMsg, setTrainMsg] = useState("");
  const [logs, setLogs] = useState<LogRow[]>([]);
  const [plotVersion, setPlotVersion] = useState(Date.now());

  const [episodes, setEpisodes] = useState(15000);
  const [alpha, setAlpha] = useState(0.08);
  const [gamma, setGamma] = useState(0.95);
  const [epsilon, setEpsilon] = useState(1.0);

  const timerRef = useRef<number | null>(null);

  const loadState = async () => {
    const res = await fetch("/api/state");
    setState(await res.json());
  };

  const loadLogs = async () => {
    const res = await fetch("/api/logs");
    if (res.ok) {
      const data = await res.json();
      setLogs(data.rows || []);
    }
  };

  useEffect(() => {
    loadState();
    loadLogs();
  }, []);

  useEffect(() => {
    if (!running) {
      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = null;
      return;
    }
    timerRef.current = window.setInterval(async () => {
      const res = await fetch("/api/step", { method: "POST" });
      const data: GridState = await res.json();
      setState(data);
      if (data.done) setRunning(false);
    }, 210);
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [running]);

  const handleReset = async () => {
    setRunning(false);
    const res = await fetch("/api/reset", { method: "POST" });
    setState(await res.json());
  };

  const handleTrain = async () => {
    setRunning(false);
    setTraining(true);
    setTrainMsg("Training agent...");
    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ episodes, alpha, gamma, epsilon }),
      });
      const data = await res.json();
      setTrainMsg(
        `Trained ${data.episodes} eps (${data.q_states} states) | Reward: ${data.greedy_eval.avg_reward} | Success: ${data.greedy_eval.success_rate}%`
      );
      await loadState();
    } finally {
      setTraining(false);
    }
  };

  const handleSwitchModel = async (modelType: "q_table" | "dqn") => {
    setRunning(false);
    setTrainMsg(modelType === "dqn" ? "Loading DQN..." : "Switching to Q Table...");
    const res = await fetch("/api/model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_type: modelType }),
    });
    const data = await res.json();
    if (data.error) {
      setTrainMsg(data.error);
      return;
    }
    setState(data);
    setTrainMsg(modelType === "dqn" ? "Active model: DQN" : "Active model: Q Table");
  };

  const handleLoadQ = async () => {
    setRunning(false);
    const res = await fetch("/api/load", { method: "POST" });
    const data = await res.json();
    setTrainMsg(data.error || `Loaded ${data.q_states} states.`);
    await loadState();
  };

  const handleRegenPlots = async () => {
    setTrainMsg("Updating graphs...");
    await fetch("/api/evaluate", { method: "POST" });
    setPlotVersion(Date.now());
    await loadLogs();
    setTrainMsg("Graphs updated.");
  };

  const cleanText = (v?: string) => (v ? v.replaceAll("-", " ") : "");

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-50">
      <header className="border-b border-zinc-800 bg-zinc-950">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-zinc-700 bg-zinc-900">
              <Activity className="h-4 w-4 text-zinc-100" />
            </div>
            <h1 className="text-lg font-semibold tracking-tight text-zinc-50">Aegis</h1>
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant={activeTab === "sim" ? "default" : "outline"}
              size="sm"
              onClick={() => setActiveTab("sim")}
            >
              Simulation
            </Button>
            <Button
              variant={activeTab === "eval" ? "default" : "outline"}
              size="sm"
              onClick={() => setActiveTab("eval")}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Evaluation &amp; Logs
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-6">
        <AnimatePresence mode="wait">
          {activeTab === "sim" ? (
            <motion.div
              key="sim"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2 }}
              className="grid gap-6 lg:grid-cols-[1.2fr_1fr]"
            >
              <Card>
                <CardHeader className="flex-row items-center justify-between space-y-0">
                  <CardTitle>Disaster Grid</CardTitle>
                  <div className="flex items-center gap-2">
                    <div className="flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5">
                      <Button
                        variant={state?.active_model !== "dqn" ? "default" : "ghost"}
                        size="sm"
                        className="h-7 px-2.5 text-xs"
                        onClick={() => handleSwitchModel("q_table")}
                      >
                        Q Table
                      </Button>
                      <Button
                        variant={state?.active_model === "dqn" ? "default" : "ghost"}
                        size="sm"
                        className="h-7 px-2.5 text-xs"
                        onClick={() => handleSwitchModel("dqn")}
                      >
                        DQN
                      </Button>
                    </div>
                    <Button variant="outline" size="sm" onClick={() => setIs3D((v) => !v)}>
                      <Box className="h-3.5 w-3.5" />
                      {is3D ? "3D On" : "2D Flat"}
                    </Button>
                    <Badge variant="secondary">{state?.status?.replaceAll("_", " ") ?? "loading"}</Badge>
                  </div>
                </CardHeader>
                <CardContent>
                  {state ? (
                    <DisasterGrid3D state={state} is3D={is3D} />
                  ) : (
                    <div className="flex h-80 items-center justify-center text-xs text-zinc-500">
                      Loading...
                    </div>
                  )}

                  <div className="mt-4 flex flex-wrap items-center justify-center gap-4 border-t border-zinc-800 pt-3 text-xs text-zinc-400">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-white" /> Agent
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs border border-zinc-400 bg-zinc-200" /> Base
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-amber-400" /> Victim
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-emerald-500" /> Rescued
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-red-600" /> Fire
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-zinc-700" /> Wall / Debris
                    </span>
                  </div>

                  <p className="mt-2 text-center text-xs text-zinc-400">
                    Last action: <span className="font-mono text-zinc-200">{cleanText(state?.last_event)}</span>
                  </p>
                </CardContent>
              </Card>

              <div className="space-y-6">
                <Card>
                  <CardHeader>
                    <CardTitle>Live Telemetry</CardTitle>
                  </CardHeader>
                  <CardContent className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {[
                      { label: "Battery", value: state ? `${state.battery} / ${state.max_battery}` : "" },
                      { label: "Total Reward", value: state?.total_reward ?? 0 },
                      { label: "Steps", value: state ? `${state.steps} / ${state.max_steps}` : "" },
                      { label: "Victims Rescued", value: state ? `${state.rescued.length} / ${state.victims.length}` : "" },
                      { label: state?.active_model === "dqn" ? "Model" : "Q Table States", value: state?.q_states ?? 0 },
                    ].map((item) => (
                      <motion.div
                        key={item.label}
                        whileHover={{ y: -2 }}
                        className="rounded-md border border-zinc-800 bg-zinc-900/40 p-3"
                      >
                        <div className="text-[11px] text-zinc-400">{item.label}</div>
                        <div className="mt-1 font-mono text-sm font-semibold text-zinc-50">
                          {item.value}
                        </div>
                      </motion.div>
                    ))}
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>Q Learning Controls</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-2 gap-3">
                      <div className="space-y-1">
                        <Label htmlFor="ep">Episodes</Label>
                        <Input
                          id="ep"
                          type="number"
                          value={episodes}
                          onChange={(e) => setEpisodes(Number(e.target.value))}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label htmlFor="alpha">Alpha (&alpha;)</Label>
                        <Input
                          id="alpha"
                          type="number"
                          step="0.02"
                          value={alpha}
                          onChange={(e) => setAlpha(Number(e.target.value))}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label htmlFor="gamma">Gamma (&gamma;)</Label>
                        <Input
                          id="gamma"
                          type="number"
                          step="0.01"
                          value={gamma}
                          onChange={(e) => setGamma(Number(e.target.value))}
                        />
                      </div>
                      <div className="space-y-1">
                        <Label htmlFor="eps">Epsilon (&epsilon;)</Label>
                        <Input
                          id="eps"
                          type="number"
                          step="0.05"
                          value={epsilon}
                          onChange={(e) => setEpsilon(Number(e.target.value))}
                        />
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-2 pt-1">
                      <Button onClick={handleTrain} disabled={training}>
                        <Cpu className="h-3.5 w-3.5" />
                        {training ? "Training..." : "Train"}
                      </Button>
                      <Button variant="secondary" onClick={() => setRunning(true)} disabled={running || training}>
                        <Play className="h-3.5 w-3.5" />
                        Run Trained Agent
                      </Button>
                      <Button variant="outline" onClick={() => setRunning(false)} disabled={!running}>
                        <Pause className="h-3.5 w-3.5" />
                        Pause
                      </Button>
                      <Button variant="outline" onClick={handleReset}>
                        <RotateCcw className="h-3.5 w-3.5" />
                        Reset
                      </Button>
                      <Button variant="ghost" onClick={handleLoadQ}>
                        <Download className="h-3.5 w-3.5" />
                        Load Q Table
                      </Button>
                    </div>

                    {trainMsg && (
                      <p className="rounded-md border border-zinc-800 bg-zinc-900/60 px-3 py-2 font-mono text-xs text-zinc-200">
                        {trainMsg}
                      </p>
                    )}
                  </CardContent>
                </Card>
              </div>
            </motion.div>
          ) : (
            <motion.div
              key="eval"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2 }}
              className="space-y-6"
            >
              <Card>
                <CardHeader className="flex-row items-center justify-between space-y-0">
                  <CardTitle>Hyperparameter Sweep Log</CardTitle>
                  <Button variant="outline" size="sm" onClick={handleRegenPlots}>
                    Regenerate Graphs
                  </Button>
                </CardHeader>
                <CardContent className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-zinc-800 text-zinc-400">
                        <th className="py-2 pr-4 font-medium">Experiment</th>
                        <th className="py-2 pr-3 text-right font-medium">Episodes</th>
                        <th className="py-2 pr-3 text-right font-medium">Alpha</th>
                        <th className="py-2 pr-3 text-right font-medium">Gamma</th>
                        <th className="py-2 pr-3 text-right font-medium">States</th>
                        <th className="py-2 pr-3 text-right font-medium">Avg Reward</th>
                        <th className="py-2 pr-3 text-right font-medium">Success</th>
                        <th className="py-2 pr-3 text-right font-medium">Victims</th>
                        <th className="py-2 text-right font-medium">Steps</th>
                      </tr>
                    </thead>
                    <tbody>
                      {logs.map((r) => (
                        <tr key={r.name} className="border-b border-zinc-900 text-zinc-200">
                          <td className="py-2 pr-4 font-medium">{cleanText(r.name)}</td>
                          <td className="py-2 pr-3 text-right font-mono">{r.episodes}</td>
                          <td className="py-2 pr-3 text-right font-mono">{cleanText(r.alpha)}</td>
                          <td className="py-2 pr-3 text-right font-mono">{cleanText(r.gamma)}</td>
                          <td className="py-2 pr-3 text-right font-mono">{r.q_states}</td>
                          <td className="py-2 pr-3 text-right font-mono">{r.avg_reward}</td>
                          <td className="py-2 pr-3 text-right font-mono">{r.success_rate}</td>
                          <td className="py-2 pr-3 text-right font-mono">{r.avg_victims}</td>
                          <td className="py-2 text-right font-mono">{r.avg_steps}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </CardContent>
              </Card>

              <div className="grid gap-6 md:grid-cols-2">
                <Card>
                  <CardHeader>
                    <CardTitle>Training Curves</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <img
                      src={`/static/plots/evaluation.png?v=${plotVersion}`}
                      alt="Training curves"
                      className="w-full rounded-md border border-zinc-800 bg-white"
                    />
                  </CardContent>
                </Card>
                <Card>
                  <CardHeader>
                    <CardTitle>Agent Comparison</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <img
                      src={`/static/plots/comparison.png?v=${plotVersion}`}
                      alt="Agent comparison"
                      className="w-full rounded-md border border-zinc-800 bg-white"
                    />
                  </CardContent>
                </Card>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;
