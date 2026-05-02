"""Common utilities for navigation agents."""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from env.grid_env import ACTION_TO_ID, DIRS, FREE, GOAL, OBSTACLE, Position, UNKNOWN
from utils.mapping import create_belief_map, update_belief_from_observation


State = Tuple[int, int, int]


class BaseAgent:
    """Base class with belief-map and grid-planning helpers."""

    name = "base"

    def __init__(self) -> None:
        self.belief_map: Optional[np.ndarray] = None
        self.plan: List[int] = []

    def reset(self, env=None) -> None:
        """Reset per-episode memory."""

        self.plan = []
        if env is not None:
            self.belief_map = create_belief_map((env.height, env.width))
        else:
            self.belief_map = None

    def act(self, observation: Dict[str, object], info: Optional[Dict[str, object]] = None) -> int:
        """Return one action. Subclasses should override this method."""

        del observation, info
        return ACTION_TO_ID["stay"]

    def update_belief(
        self,
        observation: Dict[str, object],
        info: Optional[Dict[str, object]] = None,
    ) -> Optional[np.ndarray]:
        """Update and return the allocentric belief map."""

        if self.belief_map is None:
            self.belief_map = create_belief_map(tuple(observation["grid_shape"]))  # type: ignore[arg-type]
        return update_belief_from_observation(self.belief_map, observation, info)

    @staticmethod
    def direction_to_action(current_orientation: int, target_orientation: int) -> int:
        """Choose a turn or forward action to face a target direction."""

        delta = (target_orientation - current_orientation) % 4
        if delta == 0:
            return ACTION_TO_ID["move_forward"]
        if delta == 1:
            return ACTION_TO_ID["turn_right"]
        if delta == 3:
            return ACTION_TO_ID["turn_left"]
        return ACTION_TO_ID["turn_right"]

    @staticmethod
    def orientation_between(src: Position, dst: Position) -> Optional[int]:
        """Return orientation id needed to move from ``src`` to adjacent ``dst``."""

        dr = dst[0] - src[0]
        dc = dst[1] - src[1]
        for orientation, delta in DIRS.items():
            if delta == (dr, dc):
                return orientation
        return None

    @staticmethod
    def traversable(grid: np.ndarray, pos: Position, allow_unknown: bool = False) -> bool:
        """Check whether a cell can be planned through."""

        r, c = pos
        if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]):
            return False
        if grid[r, c] == OBSTACLE:
            return False
        if grid[r, c] == UNKNOWN and not allow_unknown:
            return False
        return True

    @classmethod
    def bfs_cells(
        cls,
        grid: np.ndarray,
        start: Position,
        goals: Iterable[Position],
        allow_unknown: bool = False,
    ) -> List[Position]:
        """Find a shortest cell path from start to any goal."""

        goal_set = set(goals)
        if start in goal_set:
            return [start]
        queue = deque([start])
        parent: Dict[Position, Optional[Position]] = {start: None}
        found: Optional[Position] = None

        while queue:
            current = queue.popleft()
            for dr, dc in DIRS.values():
                nxt = (current[0] + dr, current[1] + dc)
                if nxt in parent or not cls.traversable(grid, nxt, allow_unknown=allow_unknown):
                    continue
                parent[nxt] = current
                if nxt in goal_set:
                    found = nxt
                    queue.clear()
                    break
                queue.append(nxt)

        if found is None:
            return []
        path = [found]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])  # type: ignore[arg-type]
        path.reverse()
        return path

    @classmethod
    def cell_path_to_actions(cls, path: List[Position], start_orientation: int) -> List[int]:
        """Convert an adjacent-cell path into turn/forward actions."""

        if len(path) <= 1:
            return []
        actions: List[int] = []
        orientation = start_orientation
        for src, dst in zip(path[:-1], path[1:]):
            target_orientation = cls.orientation_between(src, dst)
            if target_orientation is None:
                continue
            while orientation != target_orientation:
                delta = (target_orientation - orientation) % 4
                if delta == 1:
                    actions.append(ACTION_TO_ID["turn_right"])
                    orientation = (orientation + 1) % 4
                elif delta == 3:
                    actions.append(ACTION_TO_ID["turn_left"])
                    orientation = (orientation - 1) % 4
                else:
                    actions.append(ACTION_TO_ID["turn_right"])
                    orientation = (orientation + 1) % 4
            actions.append(ACTION_TO_ID["move_forward"])
        return actions

    @staticmethod
    def known_goal(belief_map: Optional[np.ndarray]) -> Optional[Position]:
        """Return the first observed goal location, if any."""

        if belief_map is None:
            return None
        positions = np.argwhere(belief_map == GOAL)
        if len(positions) == 0:
            return None
        return tuple(int(x) for x in positions[0])

    @staticmethod
    def frontier_cells(belief_map: np.ndarray) -> List[Position]:
        """Known free cells adjacent to at least one unknown cell."""

        frontiers: List[Position] = []
        for row in range(belief_map.shape[0]):
            for col in range(belief_map.shape[1]):
                if belief_map[row, col] not in (FREE, GOAL):
                    continue
                for dr, dc in DIRS.values():
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < belief_map.shape[0] and 0 <= nc < belief_map.shape[1]:
                        if belief_map[nr, nc] == UNKNOWN:
                            frontiers.append((row, col))
                            break
        return frontiers
