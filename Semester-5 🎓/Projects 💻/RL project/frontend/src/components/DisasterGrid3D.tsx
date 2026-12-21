import React, { useState } from "react";
import { motion } from "framer-motion";
import { BatteryCharging, Flame, ShieldAlert, UserCheck, Bot, BrickWall, Mountain } from "lucide-react";

export interface GridState {
  grid_size: number;
  grid: number[][];
  agent_pos: [number, number];
  base_pos: [number, number];
  victims: [number, number][];
  rescued: [number, number][];
  detected: [number, number][];
  battery: number;
  max_battery: number;
  steps: number;
  max_steps: number;
  done: boolean;
  status: string;
  total_reward?: number;
  q_states?: number | string;
  active_model?: "q_table" | "dqn";
  last_event?: string;
}

const WALL = 1;
const DEBRIS = 2;
const FIRE = 3;
const BASE = 4;

export function DisasterGrid3D({ state, is3D }: { state: GridState; is3D: boolean }) {
  const [tilt, setTilt] = useState({ rx: 0, ry: 0 });

  const rescuedSet = new Set(state.rescued.map(([r, c]) => `${r},${c}`));
  const detectedSet = new Set(state.detected.map(([r, c]) => `${r},${c}`));
  const victimSet = new Set(state.victims.map(([r, c]) => `${r},${c}`));
  const [ar, ac] = state.agent_pos;

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!is3D) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width - 0.5;
    const py = (e.clientY - rect.top) / rect.height - 0.5;
    setTilt({ rx: -py * 12, ry: px * 12 });
  };

  return (
    <div
      className="flex flex-col items-center justify-center py-2"
      style={{ perspective: "1100px" }}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => setTilt({ rx: 0, ry: 0 })}
    >
      <motion.div
        animate={{
          rotateX: is3D ? 22 + tilt.rx : 0,
          rotateZ: is3D ? -4 : 0,
          rotateY: is3D ? tilt.ry : 0,
          scale: is3D ? 0.96 : 1,
        }}
        transition={{ type: "spring", stiffness: 180, damping: 22 }}
        style={{ transformStyle: "preserve-3d" }}
        className="grid grid-cols-10 gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950 p-3 shadow-2xl"
      >
        {state.grid.map((row, r) =>
          row.map((cellVal, c) => {
            const key = `${r},${c}`;
            const isAgent = r === ar && c === ac;
            const isVictim = victimSet.has(key) && !rescuedSet.has(key);
            const isDetected = detectedSet.has(key);
            const isRescued = rescuedSet.has(key);

            let cellStyle = "bg-zinc-900/70 border-zinc-800/90 text-zinc-600";
            let zLift = 0;
            let icon: React.ReactNode = null;

            if (cellVal === WALL) {
              cellStyle = "bg-zinc-800 border-zinc-700 text-zinc-400";
              zLift = 12;
              icon = <BrickWall className="h-3.5 w-3.5" />;
            } else if (cellVal === DEBRIS) {
              cellStyle = "bg-zinc-900 border-amber-900/60 text-amber-500/80";
              zLift = 6;
              icon = <Mountain className="h-3.5 w-3.5" />;
            } else if (cellVal === FIRE) {
              cellStyle = "bg-red-950/80 border-red-600/70 text-red-400";
              zLift = 8;
              icon = (
                <motion.div
                  animate={{ scale: [1, 1.18, 1], opacity: [0.85, 1, 0.85] }}
                  transition={{ repeat: Infinity, duration: 0.9 }}
                >
                  <Flame className="h-4 w-4" />
                </motion.div>
              );
            } else if (cellVal === BASE) {
              cellStyle = "bg-zinc-100 border-zinc-300 text-zinc-950";
              zLift = 4;
              icon = <BatteryCharging className="h-4 w-4" />;
            }

            if (isVictim) {
              cellStyle = isDetected
                ? "bg-amber-500/20 border-amber-400 text-amber-300"
                : "bg-zinc-900 border-zinc-600 text-zinc-300";
              zLift = 10;
              icon = (
                <motion.div
                  animate={{ y: [0, -2, 0] }}
                  transition={{ repeat: Infinity, duration: 1.4 }}
                >
                  <ShieldAlert className="h-4 w-4" />
                </motion.div>
              );
            } else if (isRescued) {
              cellStyle = "bg-emerald-950/50 border-emerald-700/60 text-emerald-400";
              icon = <UserCheck className="h-3.5 w-3.5" />;
            }

            return (
              <motion.div
                key={key}
                whileHover={{ z: zLift + 8, scale: 1.08 }}
                animate={{ z: is3D ? zLift : 0 }}
                transition={{ type: "spring", stiffness: 280, damping: 24 }}
                style={{ transformStyle: "preserve-3d" }}
                title={`(${r}, ${c})`}
                className={`relative flex h-9 w-9 sm:h-10 sm:w-10 items-center justify-center rounded-md border text-xs transition-colors ${cellStyle}`}
              >
                {icon}
                {isAgent && (
                  <motion.div
                    layoutId="rescue-agent-3d"
                    transition={{ type: "spring", stiffness: 360, damping: 26 }}
                    style={{ transform: is3D ? "translateZ(18px)" : "none" }}
                    className="absolute inset-0 flex items-center justify-center rounded-md border-2 border-white bg-white text-zinc-950 shadow-lg"
                  >
                    <Bot className="h-5 w-5" />
                  </motion.div>
                )}
              </motion.div>
            );
          })
        )}
      </motion.div>
    </div>
  );
}
