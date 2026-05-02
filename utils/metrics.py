"""Episode rollout and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from utils.mapping import explored_ratio


@dataclass
class EpisodeResult:
    """Container for one rollout result."""

    success: bool
    steps: int
    path_length: int
    shortest_path_length: int
    collisions: int
    total_reward: float
    spl: float
    normalized_path_efficiency: float
    explored_ratio: float
    timeout: bool

    def as_dict(self) -> Dict[str, float | int | bool]:
        return {
            "success": self.success,
            "steps": self.steps,
            "path_length": self.path_length,
            "shortest_path_length": self.shortest_path_length,
            "collisions": self.collisions,
            "total_reward": self.total_reward,
            "spl": self.spl,
            "normalized_path_efficiency": self.normalized_path_efficiency,
            "explored_ratio": self.explored_ratio,
            "timeout": self.timeout,
        }


def run_episode(env, agent, seed: Optional[int] = None, training: bool = False) -> EpisodeResult:
    """Run one episode with a common interface for all agents."""

    observation = env.reset(seed=seed)
    if hasattr(agent, "reset"):
        agent.reset(env)

    total_reward = 0.0
    collisions = 0
    done = False
    final_info: Dict[str, object] = {
        "success": False,
        "steps": 0,
        "path_length": 0,
        "shortest_path_length": env.shortest_path_length,
        "time_limit": False,
    }

    while not done:
        if agent.__class__.__name__ == "QLearningAgent":
            action = agent.act(observation, training=training)
        else:
            action = agent.act(observation, final_info)
        next_observation, reward, done, info = env.step(action)

        if training and hasattr(agent, "update"):
            agent.update(observation, action, reward, next_observation, done)

        total_reward += float(reward)
        collisions += int(bool(info.get("collision", False)))
        observation = next_observation
        final_info = info

    shortest = int(final_info["shortest_path_length"])
    path_length = int(final_info["path_length"])
    success = bool(final_info["success"])
    spl = compute_spl(success, path_length, shortest)
    path_efficiency = compute_path_efficiency(success, path_length, shortest)
    agent_belief = getattr(agent, "belief_map", None)
    if agent_belief is None and getattr(agent, "name", "") in {"bfs", "astar"}:
        episode_explored_ratio = 1.0
    else:
        episode_explored_ratio = explored_ratio(agent_belief)
    return EpisodeResult(
        success=success,
        steps=int(final_info["steps"]),
        path_length=path_length,
        shortest_path_length=shortest,
        collisions=collisions,
        total_reward=total_reward,
        spl=spl,
        normalized_path_efficiency=path_efficiency,
        explored_ratio=episode_explored_ratio,
        timeout=bool(final_info.get("time_limit", False)),
    )


def compute_spl(success: bool, path_length: int, shortest_path_length: int) -> float:
    """Compute Success weighted by Path Length."""

    if not success:
        return 0.0
    if shortest_path_length <= 0:
        return 1.0
    return float(shortest_path_length / max(path_length, shortest_path_length))


def compute_path_efficiency(success: bool, path_length: int, shortest_path_length: int) -> float:
    """Compute a normalized shortest-path efficiency score."""

    if not success or path_length <= 0 or shortest_path_length <= 0:
        return 0.0
    return float(shortest_path_length / path_length)


def summarize_results(results: List[EpisodeResult]) -> Dict[str, float]:
    """Aggregate episode-level results into standard navigation metrics."""

    if not results:
        raise ValueError("Cannot summarize an empty result list.")
    successes = np.array([r.success for r in results], dtype=np.float32)
    path_lengths = np.array([r.path_length for r in results], dtype=np.float32)
    rewards = np.array([r.total_reward for r in results], dtype=np.float32)
    spl = np.array([r.spl for r in results], dtype=np.float32)
    efficiencies = np.array([r.normalized_path_efficiency for r in results], dtype=np.float32)
    explored = np.array([r.explored_ratio for r in results], dtype=np.float32)
    timeouts = np.array([r.timeout for r in results], dtype=np.float32)
    collisions = float(sum(r.collisions for r in results))
    steps = float(max(1, sum(r.steps for r in results)))

    return {
        "episodes": float(len(results)),
        "success_rate": float(successes.mean()),
        "avg_path_length": float(path_lengths.mean()),
        "average_path_length": float(path_lengths.mean()),
        "collision_rate": collisions / steps,
        "avg_reward": float(rewards.mean()),
        "average_reward": float(rewards.mean()),
        "spl": float(spl.mean()),
        "normalized_path_efficiency": float(efficiencies.mean()),
        "avg_explored_ratio": float(explored.mean()),
        "timeout_rate": float(timeouts.mean()),
    }
