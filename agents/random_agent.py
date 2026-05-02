"""Random baseline agent."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from env.grid_env import ACTIONS


class RandomAgent:
    """Uniformly samples actions from the environment action set."""

    name = "random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, env=None) -> None:
        """Reset per-episode state. Kept for a common agent interface."""

    def act(self, observation: Dict[str, object], info: Optional[Dict[str, object]] = None) -> int:
        del observation, info
        return int(self.rng.integers(0, len(ACTIONS)))
