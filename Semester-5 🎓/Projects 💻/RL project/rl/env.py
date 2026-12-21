"""10x10 Earthquake Disaster Grid Environment for Tabular Q-Learning."""

import random
from collections import deque
import numpy as np


# Cell type codes for the 10x10 grid
EMPTY = 0
WALL = 1
DEBRIS = 2
FIRE = 3
BASE = 4

# Action indices
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3
RESCUE = 4
RECHARGE = 5

ACTION_NAMES = {
    UP: "up",
    DOWN: "down",
    LEFT: "left",
    RIGHT: "right",
    RESCUE: "rescue",
    RECHARGE: "recharge",
}

MOVE_DELTAS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}


class DisasterEnv:
    """10x10 earthquake-hit building grid with victims, fire spread, aftershocks, slip, and battery."""

    def __init__(
        self,
        grid_size=10,
        num_victims=3,
        max_battery=100,
        max_steps=150,
        p_slip=0.05,
        p_fire_spread=0.01,
        p_aftershock=0.01,
        sensor_range=12,
        use_shaping=False,
        use_bfs=False,
        seed=None,
    ):
        self.grid_size = grid_size
        self.num_victims = num_victims
        self.max_battery = max_battery
        self.max_steps = max_steps
        self.p_slip = p_slip
        self.p_fire_spread = p_fire_spread
        self.p_aftershock = p_aftershock
        self.sensor_range = sensor_range
        self.use_shaping = use_shaping
        self.use_bfs = use_bfs
        self.rng = random.Random(seed)

        self.base_pos = (0, 0)
        # Fixed building layout: walls, initial debris, and initial fire hotspots
        self.static_walls = [
            (1, 3), (2, 3), (3, 3),
            (5, 1), (5, 2),
            (6, 6), (7, 6),
            (2, 7), (3, 7),
        ]
        self.initial_debris = [(1, 7), (4, 5), (7, 2), (8, 5), (6, 8)]
        self.initial_fires = [(2, 5), (6, 3), (8, 7)]

        self.grid = None
        self.agent_pos = None
        self.battery = None
        self.steps = None
        self.victims = []           # list of (r, c)
        self.rescued = set()        # set of rescued (r, c)
        self.detected = set()       # set of detected (r, c)
        self.done = False
        self.status = "ready"

        self.reset()

    def _empty_cells(self, exclude=None):
        """Return all EMPTY cells not in exclude."""
        exclude = exclude or set()
        cells = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if self.grid[r, c] == EMPTY and (r, c) not in exclude:
                    cells.append((r, c))
        return cells

    def reset(self):
        """Reset building layout, hazards, battery, and 3 random hidden victims."""
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.grid[self.base_pos] = BASE

        for r, c in self.static_walls:
            self.grid[r, c] = WALL
        for r, c in self.initial_debris:
            self.grid[r, c] = DEBRIS
        for r, c in self.initial_fires:
            self.grid[r, c] = FIRE

        # Place 3 hidden victims at random open cells
        victim_candidates = self._empty_cells({self.base_pos})
        self.victims = self.rng.sample(victim_candidates, self.num_victims)
        self.rescued = set()
        self.detected = set()

        self.agent_pos = self.base_pos
        self.battery = self.max_battery
        self.steps = 0
        self.done = False
        self.status = "running"

        self._update_victim_detection()
        return self.get_state()

    def _update_victim_detection(self):
        """Mark any unrescued victim within sensor_range (Manhattan) as detected."""
        ar, ac = self.agent_pos
        for v in self.victims:
            if v not in self.rescued:
                dist = abs(ar - v[0]) + abs(ac - v[1])
                if dist <= self.sensor_range:
                    self.detected.add(v)

    def _battery_bucket(self):
        """Discretize battery into 0 (low), 1 (medium), 2 (high)."""
        ratio = self.battery / self.max_battery
        if ratio <= 0.25:
            return 0  # low
        if ratio <= 0.65:
            return 1  # medium
        return 2      # high

    def _nearby_dangers(self):
        """4-bit tuple (up, down, left, right): 1 if wall/debris/fire/out-of-bounds, else 0."""
        ar, ac = self.agent_pos
        dangers = []
        for action in (UP, DOWN, LEFT, RIGHT):
            dr, dc = MOVE_DELTAS[action]
            nr, nc = ar + dr, ac + dc
            if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                dangers.append(1)
            elif self.grid[nr, nc] in (WALL, DEBRIS, FIRE):
                dangers.append(1)
            else:
                dangers.append(0)
        return tuple(dangers)

    def _bfs_first_step(self, targets):
        """Return (direction, distance) to nearest target avoiding walls, debris, and fire."""
        start = self.agent_pos
        if start in targets:
            return "here", 0

        dir_map = {UP: "N", DOWN: "S", LEFT: "W", RIGHT: "E"}
        queue = deque([(start, None, 0)])
        visited = {start}
        while queue:
            (r, c), first_dir, dist = queue.popleft()
            for act, (dr, dc) in MOVE_DELTAS.items():
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                    continue
                if (nr, nc) in visited:
                    continue
                if self.grid[nr, nc] in (WALL, DEBRIS, FIRE):
                    continue
                step_dir = dir_map[act] if first_dir is None else first_dir
                if (nr, nc) in targets:
                    return step_dir, dist + 1
                visited.add((nr, nc))
                queue.append(((nr, nc), step_dir, dist + 1))
        return "none", None

    def _active_targets(self):
        """Return base when battery is low (<=25%), otherwise unrescued detected victims."""
        unrescued_detected = {v for v in self.detected if v not in self.rescued}
        if self.agent_pos in unrescued_detected:
            return unrescued_detected
        if self.use_bfs and self.battery <= int(0.25 * self.max_battery) and self.agent_pos != self.base_pos:
            return {self.base_pos}
        return unrescued_detected

    def _nearest_victim_dir(self):
        """Direction to active target: 'here', 'N', 'S', 'E', 'W', or 'none'."""
        targets = self._active_targets()
        if not targets:
            return "none"

        if self.use_bfs:
            step_dir, _ = self._bfs_first_step(targets)
            return step_dir

        ar, ac = self.agent_pos
        nearest = min(targets, key=lambda v: abs(ar - v[0]) + abs(ac - v[1]))
        if nearest == self.agent_pos:
            return "here"

        dr = nearest[0] - ar
        dc = nearest[1] - ac
        if abs(dr) >= abs(dc):
            return "S" if dr > 0 else "N"
        return "E" if dc > 0 else "W"

    def get_state(self):
        """Return compact hashable state tuple for the Q-table."""
        return (
            self.agent_pos,
            self._battery_bucket(),
            int(len(self.rescued) > 0),
            self._nearby_dangers(),
            self._nearest_victim_dir(),
        )

    def _nearest_victim_dist(self):
        """Shortest safe distance (BFS if enabled, else Manhattan) to active target."""
        targets = self._active_targets()
        if not targets:
            return None
        if self.use_bfs:
            _, dist = self._bfs_first_step(targets)
            return dist
        ar, ac = self.agent_pos
        return min(abs(ar - v[0]) + abs(ac - v[1]) for v in targets)

    def get_grid_tensor(self):
        """Return (10, 10, 5) float32 tensor for spatial CNN Double DQN."""
        t = np.zeros((self.grid_size, self.grid_size, 5), dtype=np.float32)
        t[:, :, 0] = (self.grid == WALL) | (self.grid == DEBRIS)
        t[:, :, 1] = (self.grid == FIRE)
        for vr, vc in self.detected:
            if (vr, vc) not in self.rescued:
                t[vr, vc, 2] = 1.0
        t[self.base_pos[0], self.base_pos[1], 3] = 1.0
        t[self.agent_pos[0], self.agent_pos[1], 4] = self.battery / self.max_battery
        return t

    def get_obs(self):
        """Return flat float32 vector with full grid + agent telemetry for DQN."""
        # Encode the 10x10 hazard map so DQN sees walls, debris, fire, and aftershocks
        flat_grid = self.grid.astype(np.float32).flatten() / 4.0

        ar, ac = self.agent_pos
        unrescued = [v for v in self.detected if v not in self.rescued]
        if unrescued:
            nearest = min(unrescued, key=lambda v: abs(ar - v[0]) + abs(ac - v[1]))
            dr = (nearest[0] - ar) / (self.grid_size - 1)
            dc = (nearest[1] - ac) / (self.grid_size - 1)
            at_victim = 1.0 if nearest == self.agent_pos else 0.0
        else:
            dr, dc, at_victim = 0.0, 0.0, 0.0

        extra = np.array([
            ar / (self.grid_size - 1),
            ac / (self.grid_size - 1),
            self.battery / self.max_battery,
            len(self.rescued) / self.num_victims,
            dr,
            dc,
            at_victim,
        ], dtype=np.float32)

        return np.concatenate([flat_grid, extra])

    def _spread_fire(self):
        """With small probability, spread fire to one adjacent empty cell (capped at 10 fires)."""
        fire_cells = list(zip(*np.where(self.grid == FIRE)))
        if len(fire_cells) >= 10 or self.rng.random() >= self.p_fire_spread:
            return

        neighbors = []
        protected = {self.base_pos, self.agent_pos} | set(self.victims)
        for fr, fc in fire_cells:
            for dr, dc in MOVE_DELTAS.values():
                nr, nc = fr + dr, fc + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if self.grid[nr, nc] == EMPTY and (nr, nc) not in protected:
                        neighbors.append((nr, nc))
        if neighbors:
            chosen = self.rng.choice(neighbors)
            self.grid[chosen] = FIRE

    def _trigger_aftershock(self):
        """With small probability, randomly block one empty cell with debris (capped at 12)."""
        debris_cells = list(zip(*np.where(self.grid == DEBRIS)))
        if len(debris_cells) >= 12 or self.rng.random() >= self.p_aftershock:
            return

        protected = {self.base_pos, self.agent_pos} | set(self.victims)
        candidates = self._empty_cells(protected)
        if candidates:
            chosen = self.rng.choice(candidates)
            self.grid[chosen] = DEBRIS

    def step(self, action):
        """Execute one action and return (next_state, reward, done, info)."""
        if self.done:
            return self.get_state(), 0, True, {"status": self.status}

        self.steps += 1
        self.battery -= 1
        reward = -1  # step cost
        prev_dist = self._nearest_victim_dist()
        info = {"slipped": False, "event": "step"}

        # Movement actions (with stochastic slip)
        if action in MOVE_DELTAS:
            actual_action = action
            if self.rng.random() < self.p_slip:
                other_moves = [a for a in MOVE_DELTAS if a != action]
                actual_action = self.rng.choice(other_moves)
                info["slipped"] = True

            dr, dc = MOVE_DELTAS[actual_action]
            nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc

            if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                reward += -5  # hit boundary wall
                info["event"] = "hit_wall"
            elif self.grid[nr, nc] in (WALL, DEBRIS):
                reward += -5  # hit wall or debris
                info["event"] = "hit_obstacle"
            elif self.grid[nr, nc] == FIRE:
                self.agent_pos = (nr, nc)
                reward += -50
                self.done = True
                self.status = "died_in_fire"
                info["event"] = "fire"
                return self.get_state(), reward, True, info
            else:
                self.agent_pos = (nr, nc)
                info["event"] = "moved"
                # Optional reward shaping: +2 closer to nearest victim, -2 farther away
                if self.use_shaping and prev_dist is not None:
                    new_dist = self._nearest_victim_dist()
                    if new_dist is not None:
                        if new_dist < prev_dist:
                            reward += 2
                        elif new_dist > prev_dist:
                            reward -= 2

        elif action == RESCUE:
            if self.agent_pos in self.victims and self.agent_pos not in self.rescued:
                self.rescued.add(self.agent_pos)
                self.detected.add(self.agent_pos)
                reward += 100
                info["event"] = "rescued_victim"
                if len(self.rescued) == self.num_victims:
                    reward += 200
                    self.done = True
                    self.status = "all_rescued"
                    info["event"] = "all_rescued"
                    return self.get_state(), reward, True, info
            else:
                reward += -2
                info["event"] = "nothing_to_rescue"

        elif action == RECHARGE:
            if self.agent_pos == self.base_pos:
                self.battery = self.max_battery
                info["event"] = "recharged"
            else:
                reward += -2
                info["event"] = "invalid_recharge"

        # Check battery depletion
        if self.battery <= 0:
            self.battery = 0
            reward += -100
            self.done = True
            self.status = "battery_empty"
            info["event"] = "battery_empty"
            return self.get_state(), reward, True, info

        # Environmental uncertainty: fire spread and aftershocks
        self._spread_fire()
        self._trigger_aftershock()
        self._update_victim_detection()

        # Check step limit
        if self.steps >= self.max_steps:
            self.done = True
            self.status = "max_steps"
            info["event"] = "max_steps"

        return self.get_state(), reward, self.done, info

    def to_dict(self):
        """Return JSON-serializable snapshot of the grid for the web frontend."""
        return {
            "grid_size": self.grid_size,
            "grid": self.grid.tolist(),
            "agent_pos": list(self.agent_pos),
            "base_pos": list(self.base_pos),
            "victims": [list(v) for v in self.victims],
            "rescued": [list(v) for v in self.rescued],
            "detected": [list(v) for v in self.detected],
            "battery": self.battery,
            "max_battery": self.max_battery,
            "steps": self.steps,
            "max_steps": self.max_steps,
            "done": self.done,
            "status": self.status,
        }
