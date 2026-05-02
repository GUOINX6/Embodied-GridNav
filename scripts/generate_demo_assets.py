"""Generate README demo assets for Embodied-GridNav."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents import AStarAgent, FrontierExplorationAgent  # noqa: E402
from env.grid_env import GridNavEnv  # noqa: E402
from env.renderer import render_belief_map, render_trajectory, save_episode_gif  # noqa: E402
from utils.config import get_difficulty_config  # noqa: E402
from utils.metrics import EpisodeResult, compute_path_efficiency, compute_spl, summarize_results  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate trajectory, GIF, and belief-map assets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    parser.add_argument("--fps", type=int, default=4)
    return parser.parse_args()


def make_env(seed: int, difficulty: str) -> GridNavEnv:
    config = get_difficulty_config(difficulty)
    return GridNavEnv(
        size=config.grid_size,
        obstacle_prob=config.obstacle_density,
        max_steps=config.max_steps,
        seed=seed,
        observation_size=5,
    )


def run_demo(env: GridNavEnv, agent, seed: int) -> Tuple[EpisodeResult, float, List[int]]:
    observation = env.reset(seed=seed)
    agent.reset(env)

    total_reward = 0.0
    collisions = 0
    orientations = [env.orientation]
    done = False
    info: Dict[str, object] = {
        "success": False,
        "steps": 0,
        "path_length": 0,
        "shortest_path_length": env.shortest_path_length,
        "time_limit": False,
        "full_map": env.get_map(),
    }

    while not done:
        action = agent.act(observation, info)
        observation, reward, done, info = env.step(action)
        total_reward += float(reward)
        collisions += int(bool(info.get("collision", False)))
        orientations.append(env.orientation)

    path_length = int(info["path_length"])
    shortest_path_length = int(info["shortest_path_length"])
    success = bool(info["success"])
    result = EpisodeResult(
        success=success,
        steps=int(info["steps"]),
        path_length=path_length,
        shortest_path_length=shortest_path_length,
        collisions=collisions,
        total_reward=total_reward,
        spl=compute_spl(success, path_length, shortest_path_length),
        normalized_path_efficiency=compute_path_efficiency(success, path_length, shortest_path_length),
        explored_ratio=1.0 if agent.name == "astar" else float((agent.belief_map != -1).mean()),
        timeout=bool(info.get("time_limit", False)),
    )
    return result, total_reward, orientations


def main() -> None:
    args = parse_args()
    assets_dir = PROJECT_ROOT / "assets"
    results_dir = PROJECT_ROOT / "results"
    assets_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    demos = [
        ("astar", AStarAgent(), results_dir / "trajectory_astar.png", assets_dir / "demo_astar.gif"),
        (
            "frontier",
            FrontierExplorationAgent(),
            results_dir / "trajectory_frontier.png",
            assets_dir / "demo_frontier.gif",
        ),
    ]

    frontier_env = None
    frontier_agent = None
    for idx, (name, agent, trajectory_path, gif_path) in enumerate(demos):
        env = make_env(args.seed + idx, args.difficulty)
        result, total_reward, orientations = run_demo(env, agent, args.seed + idx)
        render_trajectory(
            env.get_map(),
            env.get_trajectory(),
            env.start_pos,
            env.goal_pos,
            trajectory_path,
            title=f"{name.upper()} trajectory | success={result.success} | reward={total_reward:.2f}",
            orientation=env.orientation,
        )
        save_episode_gif(
            env.get_map(),
            env.get_trajectory(),
            env.start_pos,
            env.goal_pos,
            gif_path,
            orientations=orientations,
            fps=args.fps,
        )
        _ = summarize_results([result])
        if name == "frontier":
            frontier_env = env
            frontier_agent = agent

    if frontier_env is not None and frontier_agent is not None and frontier_agent.belief_map is not None:
        render_belief_map(
            frontier_agent.belief_map,
            frontier_env.agent_pos,
            frontier_env.goal_pos,
            results_dir / "belief_map_example.png",
            title="Frontier Exploration Belief Map",
        )

    print(f"Saved A* trajectory to {results_dir / 'trajectory_astar.png'}")
    print(f"Saved Frontier trajectory to {results_dir / 'trajectory_frontier.png'}")
    print(f"Saved A* GIF to {assets_dir / 'demo_astar.gif'}")
    print(f"Saved Frontier GIF to {assets_dir / 'demo_frontier.gif'}")
    print(f"Saved belief map to {results_dir / 'belief_map_example.png'}")


if __name__ == "__main__":
    main()
