"""Run one Embodied-GridNav demo episode and save visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents import AStarAgent, BFSAgent, QLearningAgent, RandomAgent
from env.grid_env import GridNavEnv
from env.renderer import render_trajectory, save_episode_gif


PROJECT_ROOT = Path(__file__).resolve().parent


def build_agent(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "bfs":
        return BFSAgent()
    if name == "astar":
        return AStarAgent()
    if name == "qlearning":
        agent = QLearningAgent(seed=seed, epsilon=0.0)
        q_path = PROJECT_ROOT / "results" / "q_table.pkl"
        if q_path.exists():
            agent.load(q_path)
        return agent
    raise ValueError(f"Unknown agent '{name}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a GridNav demo episode.")
    parser.add_argument("--agent", choices=["random", "bfs", "astar", "qlearning"], default="astar")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--obstacle-prob", type=float, default=0.2)
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = GridNavEnv(size=args.size, obstacle_prob=args.obstacle_prob, max_steps=args.max_steps, seed=args.seed)
    agent = build_agent(args.agent, args.seed)

    observation = env.reset(seed=args.seed)
    agent.reset(env)
    done = False
    total_reward = 0.0
    orientations = [env.orientation]
    while not done:
        if isinstance(agent, QLearningAgent):
            action = agent.act(observation, training=False)
        else:
            action = agent.act(observation)
        observation, reward, done, info = env.step(action)
        total_reward += reward
        orientations.append(env.orientation)

    results_dir = PROJECT_ROOT / "results"
    assets_dir = PROJECT_ROOT / "assets"
    render_trajectory(
        env.get_map(),
        env.get_trajectory(),
        env.start_pos,
        env.goal_pos,
        results_dir / "trajectory.png",
        title=f"{args.agent.upper()} trajectory | success={info['success']} | reward={total_reward:.2f}",
        orientation=env.orientation,
    )
    if not args.no_gif:
        save_episode_gif(
            env.get_map(),
            env.get_trajectory(),
            env.start_pos,
            env.goal_pos,
            assets_dir / "demo.gif",
            orientations=orientations,
        )

    print(f"Agent: {args.agent}")
    print(f"Success: {info['success']}")
    print(f"Steps: {info['steps']}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Saved trajectory to {results_dir / 'trajectory.png'}")
    if not args.no_gif:
        print(f"Saved demo GIF to {assets_dir / 'demo.gif'}")


if __name__ == "__main__":
    main()
