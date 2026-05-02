"""A lightweight embodied grid-world navigation environment.

The environment models a goal-conditioned navigation task in a 2-D indoor
grid. The agent has an allocentric position and an orientation, but receives a
local egocentric grid observation aligned with its current heading.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


Position = Tuple[int, int]

ACTIONS: Dict[int, str] = {
    0: "move_forward",
    1: "turn_left",
    2: "turn_right",
    3: "stay",
}
ACTION_TO_ID = {name: idx for idx, name in ACTIONS.items()}
ORIENTATIONS = ("north", "east", "south", "west")
DIRS: Dict[int, Position] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}

UNKNOWN = -1
FREE = 0
OBSTACLE = 1
GOAL = 2
AGENT = 3


@dataclass
class StepInfo:
    """Diagnostic information returned by the environment."""

    success: bool
    collision: bool
    steps: int
    shortest_path_length: int
    path_length: int
    agent_pos: Position
    goal_pos: Position
    orientation: str
    collision_count: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "success": self.success,
            "collision": self.collision,
            "steps": self.steps,
            "shortest_path_length": self.shortest_path_length,
            "path_length": self.path_length,
            "agent_pos": self.agent_pos,
            "goal_pos": self.goal_pos,
            "orientation": self.orientation,
            "collision_count": self.collision_count,
        }


class GridNavEnv:
    """Goal-conditioned navigation environment with egocentric observations.

    Parameters
    ----------
    size:
        Grid width and height. A tuple can be passed for rectangular maps.
    obstacle_prob:
        Probability of placing an obstacle in each cell during random map
        generation.
    observation_size:
        Side length of the default local egocentric observation. The view is
        rotated into the agent's heading frame.
    max_steps:
        Episode time limit.
    seed:
        Seed used by the local NumPy random generator.
    step_penalty, collision_penalty, goal_reward:
        Reward terms for ordinary steps, failed forward moves, and success.
    shaping_scale:
        Optional distance-shaping coefficient. Leave at 0.0 for the default
        sparse reward used in the project description.
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        size: int | Tuple[int, int] = 15,
        obstacle_prob: float = 0.2,
        observation_size: int = 5,
        view_depth: Optional[int] = None,
        view_width: Optional[int] = None,
        max_steps: int = 200,
        seed: Optional[int] = None,
        step_penalty: float = -0.01,
        collision_penalty: float = -1.0,
        goal_reward: float = 10.0,
        shaping_scale: float = 0.0,
    ) -> None:
        if isinstance(size, int):
            self.height = size
            self.width = size
        else:
            self.height, self.width = size
        if self.height < 3 or self.width < 3:
            raise ValueError("Grid size must be at least 3x3.")

        self.obstacle_prob = obstacle_prob
        self.observation_size = max(3, int(observation_size))
        if self.observation_size % 2 == 0:
            self.observation_size += 1
        self.view_depth = max(3, int(view_depth if view_depth is not None else self.observation_size))
        self.view_width = max(3, int(view_width if view_width is not None else self.observation_size))
        if self.view_width % 2 == 0:
            self.view_width += 1
        if self.view_depth % 2 == 0:
            self.view_depth += 1
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.collision_penalty = collision_penalty
        self.goal_reward = goal_reward
        self.shaping_scale = shaping_scale
        self.rng = np.random.default_rng(seed)

        self.grid = np.zeros((self.height, self.width), dtype=np.int8)
        self.agent_pos: Position = (0, 0)
        self.start_pos: Position = (0, 0)
        self.goal_pos: Position = (0, 0)
        self.orientation = 0
        self.steps = 0
        self.collision_count = 0
        self.shortest_path_length = 0
        self.position_history: List[Position] = []
        self.action_history: List[int] = []

    def seed(self, seed: Optional[int] = None) -> None:
        """Reset the random generator seed."""

        self.rng = np.random.default_rng(seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, object]:
        """Start a new random episode and return the initial observation."""

        if seed is not None:
            self.seed(seed)
        self._generate_solvable_map()
        self.orientation = int(self.rng.integers(0, 4))
        self.steps = 0
        self.collision_count = 0
        self.position_history = [self.agent_pos]
        self.action_history = []
        return self._get_obs()

    def step(self, action: int) -> Tuple[Dict[str, object], float, bool, Dict[str, object]]:
        """Apply an action and return observation, reward, done, and info."""

        if action not in ACTIONS:
            raise ValueError(f"Unknown action id {action}. Valid ids: {list(ACTIONS)}")

        old_distance = self._manhattan(self.agent_pos, self.goal_pos)
        reward = self.step_penalty
        collision = False
        success = False

        if action == ACTION_TO_ID["move_forward"]:
            dr, dc = DIRS[self.orientation]
            next_pos = (self.agent_pos[0] + dr, self.agent_pos[1] + dc)
            if not self._is_free_or_goal(next_pos):
                reward += self.collision_penalty
                collision = True
                self.collision_count += 1
            else:
                self.agent_pos = next_pos
        elif action == ACTION_TO_ID["turn_left"]:
            self.orientation = (self.orientation - 1) % 4
        elif action == ACTION_TO_ID["turn_right"]:
            self.orientation = (self.orientation + 1) % 4
        elif action == ACTION_TO_ID["stay"]:
            pass

        self.steps += 1
        self.action_history.append(action)
        self.position_history.append(self.agent_pos)

        if self.shaping_scale > 0:
            new_distance = self._manhattan(self.agent_pos, self.goal_pos)
            reward += self.shaping_scale * float(old_distance - new_distance)

        if self.agent_pos == self.goal_pos:
            reward += self.goal_reward
            success = True

        time_limit = self.steps >= self.max_steps
        done = success or time_limit
        info = self._make_info(success=success, collision=collision)
        if time_limit and not success:
            info["time_limit"] = True
        return self._get_obs(), reward, done, info

    def get_map(self) -> np.ndarray:
        """Return a copy of the global map with free, obstacle, and goal cells."""

        return self.grid.copy()

    def get_trajectory(self) -> List[Position]:
        """Return the recorded sequence of agent positions."""

        return list(self.position_history)

    def _get_obs(self) -> Dict[str, object]:
        goal_vec = (
            self.goal_pos[0] - self.agent_pos[0],
            self.goal_pos[1] - self.agent_pos[1],
        )
        return {
            "egocentric": self._egocentric_view(),
            "position": self.agent_pos,
            "orientation": self.orientation,
            "orientation_name": ORIENTATIONS[self.orientation],
            "goal": self.goal_pos,
            "goal_vector": goal_vec,
            "grid_shape": (self.height, self.width),
            "observation_size": self.observation_size,
        }

    def _egocentric_view(self) -> np.ndarray:
        half_width = self.view_width // 2
        half_depth = self.view_depth // 2
        forward = DIRS[self.orientation]
        right = DIRS[(self.orientation + 1) % 4]
        view = np.full((self.view_depth, self.view_width), UNKNOWN, dtype=np.int8)

        for depth_idx, fwd in enumerate(range(-half_depth, half_depth + 1)):
            for side in range(-half_width, half_width + 1):
                rr = self.agent_pos[0] + fwd * forward[0] + side * right[0]
                cc = self.agent_pos[1] + fwd * forward[1] + side * right[1]
                if self._is_occluded(fwd, side):
                    value = UNKNOWN
                elif not self._in_bounds((rr, cc)):
                    value = OBSTACLE
                elif (rr, cc) == self.agent_pos:
                    value = AGENT
                else:
                    value = self.grid[rr, cc]
                view[depth_idx, side + half_width] = value
        return view

    def _is_occluded(self, fwd: int, side: int) -> bool:
        """Approximate line-of-sight occlusion behind obstacles or walls."""

        if fwd == 0 and side == 0:
            return False
        steps = max(abs(fwd), abs(side))
        if steps <= 1:
            return False
        forward = DIRS[self.orientation]
        right = DIRS[(self.orientation + 1) % 4]
        for step in range(1, steps):
            interp_fwd = int(round(fwd * step / steps))
            interp_side = int(round(side * step / steps))
            if interp_fwd == 0 and interp_side == 0:
                continue
            rr = self.agent_pos[0] + interp_fwd * forward[0] + interp_side * right[0]
            cc = self.agent_pos[1] + interp_fwd * forward[1] + interp_side * right[1]
            if not self._in_bounds((rr, cc)) or self.grid[rr, cc] == OBSTACLE:
                return True
        return False

    def _generate_solvable_map(self) -> None:
        max_attempts = 1000
        for _ in range(max_attempts):
            grid = (self.rng.random((self.height, self.width)) < self.obstacle_prob).astype(np.int8)
            free_cells = np.argwhere(grid == FREE)
            if len(free_cells) < 2:
                continue

            start_idx, goal_idx = self.rng.choice(len(free_cells), size=2, replace=False)
            start = tuple(int(x) for x in free_cells[start_idx])
            goal = tuple(int(x) for x in free_cells[goal_idx])
            distance = self._shortest_path_length(grid, start, goal)
            if distance is None:
                continue

            grid[goal] = GOAL
            self.grid = grid
            self.agent_pos = start
            self.start_pos = start
            self.goal_pos = goal
            self.shortest_path_length = distance
            return
        raise RuntimeError("Failed to generate a solvable map. Try lowering obstacle_prob.")

    def _make_info(self, success: bool, collision: bool) -> Dict[str, object]:
        path_length = max(0, len(self.position_history) - 1)
        info = StepInfo(
            success=success,
            collision=collision,
            steps=self.steps,
            shortest_path_length=self.shortest_path_length,
            path_length=path_length,
            agent_pos=self.agent_pos,
            goal_pos=self.goal_pos,
            orientation=ORIENTATIONS[self.orientation],
            collision_count=self.collision_count,
        ).as_dict()
        info["full_map"] = self.get_map()
        info["time_limit"] = False
        return info

    def _in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def _is_free_or_goal(self, pos: Position) -> bool:
        return self._in_bounds(pos) and self.grid[pos] != OBSTACLE

    @staticmethod
    def _manhattan(a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    @staticmethod
    def _shortest_path_length(grid: np.ndarray, start: Position, goal: Position) -> Optional[int]:
        if start == goal:
            return 0
        height, width = grid.shape
        visited = {start}
        queue = deque([(start, 0)])
        while queue:
            (r, c), dist = queue.popleft()
            for dr, dc in DIRS.values():
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if not (0 <= nr < height and 0 <= nc < width):
                    continue
                if nxt in visited or grid[nr, nc] == OBSTACLE:
                    continue
                if nxt == goal:
                    return dist + 1
                visited.add(nxt)
                queue.append((nxt, dist + 1))
        return None
