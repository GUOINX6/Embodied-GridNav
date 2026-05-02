"""Breadth-first search expert planner."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from env.grid_env import ACTION_TO_ID, DIRS, OBSTACLE, Position


State = Tuple[int, int, int]


class BFSAgent:
    """Plans shortest action sequences in the full orientation state space."""

    name = "bfs"

    def __init__(self) -> None:
        self.plan: List[int] = []

    def reset(self, env) -> None:
        self.plan = self._plan(env.grid, env.agent_pos, env.goal_pos, env.orientation)

    def act(self, observation: Dict[str, object], info: Optional[Dict[str, object]] = None) -> int:
        del observation, info
        if not self.plan:
            return ACTION_TO_ID["stay"]
        return self.plan.pop(0)

    def _plan(self, grid: np.ndarray, start: Position, goal: Position, orientation: int) -> List[int]:
        start_state: State = (start[0], start[1], orientation)
        queue = deque([start_state])
        parent: Dict[State, Tuple[Optional[State], Optional[int]]] = {start_state: (None, None)}

        goal_state: Optional[State] = None
        while queue:
            state = queue.popleft()
            if (state[0], state[1]) == goal:
                goal_state = state
                break
            for next_state, action in _successors(state, grid):
                if next_state in parent:
                    continue
                parent[next_state] = (state, action)
                queue.append(next_state)

        if goal_state is None:
            return [ACTION_TO_ID["stay"]]
        return _reconstruct_plan(parent, goal_state)


def _successors(state: State, grid: np.ndarray) -> List[Tuple[State, int]]:
    r, c, o = state
    successors: List[Tuple[State, int]] = []

    left = (r, c, (o - 1) % 4)
    right = (r, c, (o + 1) % 4)
    successors.append((left, ACTION_TO_ID["turn_left"]))
    successors.append((right, ACTION_TO_ID["turn_right"]))

    dr, dc = DIRS[o]
    nr, nc = r + dr, c + dc
    if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and grid[nr, nc] != OBSTACLE:
        successors.append(((nr, nc, o), ACTION_TO_ID["move_forward"]))
    return successors


def _reconstruct_plan(parent: Dict[State, Tuple[Optional[State], Optional[int]]], goal_state: State) -> List[int]:
    actions: List[int] = []
    state = goal_state
    while parent[state][0] is not None:
        prev_state, action = parent[state]
        if action is not None:
            actions.append(action)
        state = prev_state  # type: ignore[assignment]
    actions.reverse()
    return actions
