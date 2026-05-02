"""Evaluate navigation agents and save metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from agents import AStarAgent, BFSAgent, FrontierExplorationAgent, GreedyAgent, QLearningAgent, RandomAgent
from env.grid_env import GridNavEnv
from utils.config import DIFFICULTIES, get_difficulty_config
from utils.io_utils import save_json, save_metrics_csv
from utils.metrics import EpisodeResult, run_episode, summarize_results


PROJECT_ROOT = Path(__file__).resolve().parent


def build_agent(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "greedy":
        return GreedyAgent()
    if name == "bfs":
        return BFSAgent()
    if name == "astar":
        return AStarAgent()
    if name == "frontier":
        return FrontierExplorationAgent()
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
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["random", "bfs", "astar"],
        choices=["random", "greedy", "bfs", "astar", "frontier", "qlearning"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"], default="medium")
    parser.add_argument("--size", type=int, default=None, help="Override difficulty grid size.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override difficulty step budget.")
    parser.add_argument("--obstacle-prob", type=float, default=None, help="Override difficulty obstacle density.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_metrics: Dict[str, Dict[str, float]] = {}
    csv_rows: List[Dict[str, object]] = []
    difficulties = list(DIFFICULTIES) if args.difficulty == "all" else [args.difficulty]

    for difficulty in difficulties:
        config = get_difficulty_config(difficulty)
        size = args.size if args.size is not None else config.grid_size
        obstacle_prob = args.obstacle_prob if args.obstacle_prob is not None else config.obstacle_density
        max_steps = args.max_steps if args.max_steps is not None else config.max_steps

        for agent_idx, agent_name in enumerate(args.agents):
            agent = build_agent(agent_name, args.seed + agent_idx)
            env = GridNavEnv(
                size=size,
                obstacle_prob=obstacle_prob,
                max_steps=max_steps,
                seed=args.seed,
                observation_size=5,
            )
            episode_results: List[EpisodeResult] = []
            desc = f"{difficulty}/{agent_name}"
            for episode in tqdm(range(args.episodes), desc=desc):
                episode_seed = args.seed + episode
                episode_results.append(run_episode(env, agent, seed=episode_seed, training=False))

            metrics = summarize_results(episode_results)
            key = agent_name if args.difficulty != "all" else f"{difficulty}/{agent_name}"
            all_metrics[key] = metrics
            row = {"difficulty": difficulty, "agent": agent_name}
            row.update(metrics)
            csv_rows.append(row)

    results_dir = PROJECT_ROOT / "results"
    if args.difficulty == "all":
        by_difficulty: Dict[str, Dict[str, Dict[str, float]]] = {}
        for row in csv_rows:
            difficulty = str(row["difficulty"])
            agent = str(row["agent"])
            by_difficulty.setdefault(difficulty, {})[agent] = {
                key: float(value)
                for key, value in row.items()
                if key not in {"difficulty", "agent"}
            }
        save_json(by_difficulty, results_dir / "metrics_by_difficulty.json")
        save_metrics_csv(csv_rows, results_dir / "metrics_by_difficulty.csv")
    save_json(all_metrics, results_dir / "metrics.json")
    save_metrics_csv(csv_rows, results_dir / "metrics.csv")

    print("\nEvaluation summary")
    for row in csv_rows:
        print(
            f"{row['difficulty']:>6} | {row['agent']:>9} | success={row['success_rate']:.3f} | "
            f"path={row['avg_path_length']:.2f} | collision={row['collision_rate']:.3f} | "
            f"reward={row['avg_reward']:.2f} | SPL={row['spl']:.3f} | timeout={row['timeout_rate']:.3f}"
        )
    print(f"\nSaved metrics to {results_dir / 'metrics.json'} and {results_dir / 'metrics.csv'}")
    if args.difficulty == "all":
        print(f"Saved difficulty metrics to {results_dir / 'metrics_by_difficulty.json'} and {results_dir / 'metrics_by_difficulty.csv'}")


if __name__ == "__main__":
    main()
