"""Frontier-exploration agent using a belief map and BFS planning."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .base_agent import BaseAgent
from env.grid_env import ACTION_TO_ID, FREE, OBSTACLE, Position


class FrontierExplorationAgent(BaseAgent):
    """Explore unknown space, then plan to the observed goal."""

    name = "frontier"

    def __init__(self) -> None:
        super().__init__()

    def act(self, observation: Dict[str, object], info: Optional[Dict[str, object]] = None) -> int:
        belief_map = self.update_belief(observation, info)
        if belief_map is None:
            return ACTION_TO_ID["stay"]

        current: Position = tuple(observation["position"])  # type: ignore[arg-type]
        orientation = int(observation["orientation"])

        if not self.plan:
            goal = self.known_goal(belief_map)
            if goal is not None:
                path = self.bfs_cells(belief_map, current, [goal])
            else:
                frontiers = self.frontier_cells(belief_map)
                path = self.bfs_cells(belief_map, current, frontiers)
            self.plan = self.cell_path_to_actions(path, orientation)

        if self.plan:
            return self.plan.pop(0)
        return self._local_fallback(observation)

    @staticmethod
    def _local_fallback(observation: Dict[str, object]) -> int:
        """Use local free cells when no frontier plan is available."""

        egocentric = np.asarray(observation["egocentric"])
        center = egocentric.shape[1] // 2
        agent_row = egocentric.shape[0] // 2
        front_row = min(agent_row + 1, egocentric.shape[0] - 1)
        if egocentric[front_row, center] not in (OBSTACLE,):
            return ACTION_TO_ID["move_forward"]
        if center + 1 < egocentric.shape[1] and egocentric[agent_row, center + 1] == FREE:
            return ACTION_TO_ID["turn_right"]
        return ACTION_TO_ID["turn_left"]
