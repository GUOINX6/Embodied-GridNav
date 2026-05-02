"""Matplotlib rendering utilities for grid navigation episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .grid_env import AGENT, GOAL, OBSTACLE, UNKNOWN, Position


ORIENTATION_MARKERS = {
    0: "^",
    1: ">",
    2: "v",
    3: "<",
}


def render_trajectory(
    grid: np.ndarray,
    path: Sequence[Position],
    start: Position,
    goal: Position,
    save_path: Path,
    title: str = "Embodied-GridNav Trajectory",
    orientation: Optional[int] = None,
) -> None:
    """Save a static trajectory plot."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
    _draw_grid(ax, grid, path, start, goal, orientation)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def save_episode_gif(
    grid: np.ndarray,
    path: Sequence[Position],
    start: Position,
    goal: Position,
    save_path: Path,
    orientations: Optional[Sequence[int]] = None,
    fps: int = 4,
) -> None:
    """Save an animated GIF showing the agent trajectory."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    frames: List[np.ndarray] = []
    for idx in range(1, len(path) + 1):
        orientation = None if orientations is None else orientations[min(idx - 1, len(orientations) - 1)]
        fig, ax = plt.subplots(figsize=(5, 5), dpi=120)
        _draw_grid(ax, grid, path[:idx], start, goal, orientation)
        ax.set_title(f"Step {idx - 1}")
        fig.tight_layout()
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(frame)
        plt.close(fig)
    imageio.mimsave(save_path, frames, fps=fps)


def render_belief_map(
    belief_map: np.ndarray,
    agent_pos: Position,
    goal: Position,
    save_path: Path,
    title: str = "Belief Map",
) -> None:
    """Save a belief-map plot with unknown, free, obstacle, and goal cells."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    display = belief_map.copy()
    display[agent_pos] = AGENT
    cmap = ListedColormap(["#94a3b8", "#f8fafc", "#334155", "#22c55e", "#ef4444"])
    fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
    ax.imshow(display, cmap=cmap, vmin=UNKNOWN, vmax=AGENT)
    h, w = belief_map.shape
    ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.scatter(goal[1], goal[0], c="#16a34a", s=110, marker="*", label="goal", zorder=4)
    ax.scatter(agent_pos[1], agent_pos[0], c="#ef4444", s=90, marker="o", label="agent", zorder=5)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def _draw_grid(
    ax: plt.Axes,
    grid: np.ndarray,
    path: Sequence[Position],
    start: Position,
    goal: Position,
    orientation: Optional[int],
) -> None:
    display = np.zeros_like(grid, dtype=np.int8)
    display[grid == OBSTACLE] = 1
    display[grid == GOAL] = 2
    cmap = ListedColormap(["#f8fafc", "#334155", "#22c55e"])
    ax.imshow(display, cmap=cmap, vmin=0, vmax=2)

    h, w = grid.shape
    ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    if path:
        rows = [p[0] for p in path]
        cols = [p[1] for p in path]
        ax.plot(cols, rows, color="#2563eb", linewidth=2.0, alpha=0.9, label="path")
        current = path[-1]
        marker = "o" if orientation is None else ORIENTATION_MARKERS.get(orientation, "o")
        ax.scatter(current[1], current[0], c="#ef4444", s=90, marker=marker, label="agent", zorder=5)

    ax.scatter(start[1], start[0], c="#f59e0b", s=80, marker="s", label="start", zorder=4)
    ax.scatter(goal[1], goal[0], c="#16a34a", s=110, marker="*", label="goal", zorder=4)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
