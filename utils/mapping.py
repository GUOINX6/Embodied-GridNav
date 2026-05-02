"""Belief-map utilities for partial-observation navigation agents."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from env.grid_env import AGENT, DIRS, FREE, GOAL, OBSTACLE, UNKNOWN, Position


def create_belief_map(grid_shape: Tuple[int, int]) -> np.ndarray:
    """Create an unknown occupancy map."""

    return np.full(grid_shape, UNKNOWN, dtype=np.int8)


def update_belief_from_observation(
    belief_map: np.ndarray,
    observation: Dict[str, object],
    info: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    """Fuse an egocentric observation into an allocentric belief map.

    Unknown cells are kept as ``-1``. Observed agent cells are written as free
    space because the agent's pose is represented separately.
    """

    del info
    egocentric = np.asarray(observation["egocentric"], dtype=np.int8)
    agent_pos: Position = tuple(observation["position"])  # type: ignore[arg-type]
    orientation = int(observation["orientation"])
    half_width = egocentric.shape[1] // 2
    half_depth = egocentric.shape[0] // 2
    forward = DIRS[orientation]
    right = DIRS[(orientation + 1) % 4]

    for depth_idx, fwd in enumerate(range(-half_depth, half_depth + 1)):
        for side_idx, side in enumerate(range(-half_width, half_width + 1)):
            value = int(egocentric[depth_idx, side_idx])
            if value == UNKNOWN:
                continue
            row = agent_pos[0] + fwd * forward[0] + side * right[0]
            col = agent_pos[1] + fwd * forward[1] + side * right[1]
            if 0 <= row < belief_map.shape[0] and 0 <= col < belief_map.shape[1]:
                belief_map[row, col] = FREE if value == AGENT else value

    belief_map[agent_pos] = FREE
    return belief_map


def explored_ratio(belief_map: Optional[np.ndarray]) -> float:
    """Return the fraction of map cells that are no longer unknown."""

    if belief_map is None or belief_map.size == 0:
        return 0.0
    return float(np.mean(belief_map != UNKNOWN))


def known_free_mask(belief_map: np.ndarray) -> np.ndarray:
    """Cells treated as traversable by exploration planners."""

    return (belief_map == FREE) | (belief_map == GOAL)
