"""Tabular Q-learning baseline for the grid navigation task."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from env.grid_env import ACTIONS


State = Tuple[int, int, int, int, int]


class QLearningAgent:
    """A compact tabular Q-learning agent.

    The state uses egocentric goal offset and local obstacle flags:
    ``(goal_forward, goal_right, front_blocked, left_blocked, right_blocked)``.
    This keeps the baseline transparent while making it closer to the local
    perception used in embodied navigation.
    """

    name = "qlearning"

    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.98,
        epsilon: float = 0.1,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table: Dict[State, np.ndarray] = {}

    def reset(self, env=None) -> None:
        """Reset per-episode state. Q-learning is memoryless at inference."""

    def act(self, observation: Dict[str, object], training: bool = False) -> int:
        state = self.encode_state(observation)
        self._ensure_state(state)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, len(ACTIONS)))
        best_actions = np.flatnonzero(self.q_table[state] == np.max(self.q_table[state]))
        return int(self.rng.choice(best_actions))

    def update(
        self,
        observation: Dict[str, object],
        action: int,
        reward: float,
        next_observation: Dict[str, object],
        done: bool,
    ) -> None:
        state = self.encode_state(observation)
        next_state = self.encode_state(next_observation)
        self._ensure_state(state)
        self._ensure_state(next_state)

        target = reward
        if not done:
            target += self.gamma * float(np.max(self.q_table[next_state]))
        td_error = target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "q_table": self.q_table,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    def load(self, path: Path) -> None:
        with path.open("rb") as f:
            payload = pickle.load(f)
        self.q_table = payload["q_table"]
        self.alpha = payload.get("alpha", self.alpha)
        self.gamma = payload.get("gamma", self.gamma)
        self.epsilon = payload.get("epsilon", self.epsilon)
        self.epsilon_min = payload.get("epsilon_min", self.epsilon_min)
        self.epsilon_decay = payload.get("epsilon_decay", self.epsilon_decay)

    @staticmethod
    def encode_state(observation: Dict[str, object]) -> State:
        goal_dr, goal_dc = observation["goal_vector"]
        orientation = int(observation["orientation"])
        egocentric = observation["egocentric"]
        center = egocentric.shape[1] // 2
        agent_row = egocentric.shape[0] // 2

        forward_dirs = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
        }
        forward = forward_dirs[orientation]
        right = forward_dirs[(orientation + 1) % 4]
        goal_forward = int(np.clip(goal_dr * forward[0] + goal_dc * forward[1], -20, 20))
        goal_right = int(np.clip(goal_dr * right[0] + goal_dc * right[1], -20, 20))

        front_row = min(agent_row + 1, egocentric.shape[0] - 1)
        front_blocked = int(egocentric[front_row, center] == 1)
        left_blocked = int(center <= 0 or egocentric[agent_row, center - 1] == 1)
        right_blocked = int(center + 1 >= egocentric.shape[1] or egocentric[agent_row, center + 1] == 1)
        return goal_forward, goal_right, front_blocked, left_blocked, right_blocked

    def _ensure_state(self, state: State) -> None:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(ACTIONS), dtype=np.float32)
