"""A* expert planner for goal-conditioned grid navigation."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from env.grid_env import ACTION_TO_ID, DIRS, OBSTACLE, Position


State = Tuple[int, int, int]


class AStarAgent:
    """A* planner using Manhattan distance as an admissible heuristic."""

    name = "astar"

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
        open_set: List[Tuple[float, int, State]] = []
        heapq.heappush(open_set, (_heuristic(start_state, goal), 0, start_state))
        g_score: Dict[State, float] = {start_state: 0.0}
        parent: Dict[State, Tuple[Optional[State], Optional[int]]] = {start_state: (None, None)}
        counter = 1

        while open_set:
            _, _, state = heapq.heappop(open_set)
            if (state[0], state[1]) == goal:
                return _reconstruct_plan(parent, state)

            for next_state, action, cost in _successors(state, grid):
                tentative_g = g_score[state] + cost
                if tentative_g >= g_score.get(next_state, float("inf")):
                    continue
                g_score[next_state] = tentative_g
                parent[next_state] = (state, action)
                priority = tentative_g + _heuristic(next_state, goal)
                heapq.heappush(open_set, (priority, counter, next_state))
                counter += 1

        return [ACTION_TO_ID["stay"]]


def _heuristic(state: State, goal: Position) -> float:
    return float(abs(state[0] - goal[0]) + abs(state[1] - goal[1]))


def _successors(state: State, grid: np.ndarray) -> List[Tuple[State, int, float]]:
    r, c, o = state
    successors: List[Tuple[State, int, float]] = [
        ((r, c, (o - 1) % 4), ACTION_TO_ID["turn_left"], 1.0),
        ((r, c, (o + 1) % 4), ACTION_TO_ID["turn_right"], 1.0),
    ]

    dr, dc = DIRS[o]
    nr, nc = r + dr, c + dc
    if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and grid[nr, nc] != OBSTACLE:
        successors.append(((nr, nc, o), ACTION_TO_ID["move_forward"], 1.0))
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
