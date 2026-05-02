"""Shared experiment configuration for Embodied-GridNav."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DifficultyConfig:
    """Environment parameters for one benchmark difficulty."""

    grid_size: int
    obstacle_density: float
    max_steps: int


DIFFICULTIES: Dict[str, DifficultyConfig] = {
    "easy": DifficultyConfig(grid_size=10, obstacle_density=0.15, max_steps=100),
    "medium": DifficultyConfig(grid_size=15, obstacle_density=0.25, max_steps=200),
    "hard": DifficultyConfig(grid_size=20, obstacle_density=0.32, max_steps=300),
}


def get_difficulty_config(name: str) -> DifficultyConfig:
    """Return the configuration for a named difficulty."""

    if name not in DIFFICULTIES:
        valid = ", ".join(DIFFICULTIES)
        raise ValueError(f"Unknown difficulty '{name}'. Valid options: {valid}.")
    return DIFFICULTIES[name]
