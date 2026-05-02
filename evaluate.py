"""Evaluate navigation agents and save metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from agents import AStarAgent, BFSAgent, QLearningAgent, RandomAgent
from env.grid_env import GridNavEnv
from utils.io_utils import save_json, save_metrics_csv
from utils.metrics import EpisodeResult, run_episode, summarize_results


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
        else:
            print(f"Warning: {q_path} not found. Evaluating an untrained Q-learning agent.")
        return agent
    raise ValueError(f"Unknown agent '{name}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GridNav agents.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--agents", nargs="+", default=["random", "bfs", "astar"], choices=["random", "bfs", "astar", "qlearning"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--obstacle-prob", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_metrics: Dict[str, Dict[str, float]] = {}
    csv_rows: List[Dict[str, object]] = []

    for agent_idx, agent_name in enumerate(args.agents):
        agent = build_agent(agent_name, args.seed + agent_idx)
        env = GridNavEnv(
            size=args.size,
            obstacle_prob=args.obstacle_prob,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        episode_results: List[EpisodeResult] = []
        for episode in tqdm(range(args.episodes), desc=f"Evaluating {agent_name}"):
            episode_seed = args.seed + episode
            episode_results.append(run_episode(env, agent, seed=episode_seed, training=False))

        metrics = summarize_results(episode_results)
        all_metrics[agent_name] = metrics
        row = {"agent": agent_name}
        row.update(metrics)
        csv_rows.append(row)

    results_dir = PROJECT_ROOT / "results"
    save_json(all_metrics, results_dir / "metrics.json")
    save_metrics_csv(csv_rows, results_dir / "metrics.csv")

    print("\nEvaluation summary")
    for row in csv_rows:
        print(
            f"{row['agent']:>9} | success={row['success_rate']:.3f} | "
            f"path={row['average_path_length']:.2f} | collision={row['collision_rate']:.3f} | "
            f"reward={row['average_reward']:.2f} | SPL={row['spl']:.3f}"
        )
    print(f"\nSaved metrics to {results_dir / 'metrics.json'} and {results_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
