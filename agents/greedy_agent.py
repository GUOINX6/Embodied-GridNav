"""Greedy goal-conditioned heuristic baseline."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .base_agent import BaseAgent
from env.grid_env import ACTION_TO_ID, OBSTACLE


class GreedyAgent(BaseAgent):
    """Move toward the goal when possible; otherwise turn to search a route."""

    name = "greedy"

    def __init__(self) -> None:
        super().__init__()

    def act(self, observation: Dict[str, object], info: Optional[Dict[str, object]] = None) -> int:
        self.update_belief(observation, info)
        goal_forward, goal_right = self._egocentric_goal(observation)
        egocentric = np.asarray(observation["egocentric"])
        center = egocentric.shape[1] // 2
        agent_row = egocentric.shape[0] // 2
        front_row = min(agent_row + 1, egocentric.shape[0] - 1)
        front_blocked = egocentric[front_row, center] == OBSTACLE

        if abs(goal_forward) >= abs(goal_right):
            if goal_forward > 0 and not front_blocked:
                return ACTION_TO_ID["move_forward"]
            if goal_forward < 0:
                return ACTION_TO_ID["turn_right"]
        if goal_right > 0:
            return ACTION_TO_ID["turn_right"]
        if goal_right < 0:
            return ACTION_TO_ID["turn_left"]
        if not front_blocked:
            return ACTION_TO_ID["move_forward"]
        return ACTION_TO_ID["turn_right"]

    @staticmethod
    def _egocentric_goal(observation: Dict[str, object]) -> tuple[int, int]:
        goal_dr, goal_dc = observation["goal_vector"]
        orientation = int(observation["orientation"])
        forward = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
        }[orientation]
        right = {
            0: (0, 1),
            1: (1, 0),
            2: (0, -1),
            3: (-1, 0),
        }[orientation]
        goal_forward = int(goal_dr * forward[0] + goal_dc * forward[1])
        goal_right = int(goal_dr * right[0] + goal_dc * right[1])
        return goal_forward, goal_right
