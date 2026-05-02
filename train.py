"""Train a tabular Q-learning agent for Embodied-GridNav."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from agents import QLearningAgent
from env.grid_env import GridNavEnv
from utils.config import get_difficulty_config
from utils.io_utils import save_json
from utils.metrics import run_episode, summarize_results


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Q-learning GridNav agent.")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    parser.add_argument("--size", type=int, default=None, help="Override difficulty grid size.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override difficulty step budget.")
    parser.add_argument("--obstacle-prob", type=float, default=None, help="Override difficulty obstacle density.")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--shaping-scale", type=float, default=0.03)
    parser.add_argument("--quick", action="store_true", help="Use 100 episodes for a fast smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = 100 if args.quick else args.episodes
    config = get_difficulty_config(args.difficulty)
    size = args.size if args.size is not None else config.grid_size
    obstacle_prob = args.obstacle_prob if args.obstacle_prob is not None else config.obstacle_density
    max_steps = args.max_steps if args.max_steps is not None else config.max_steps
    env = GridNavEnv(
        size=size,
        obstacle_prob=obstacle_prob,
        max_steps=max_steps,
        seed=args.seed,
        observation_size=5,
        shaping_scale=args.shaping_scale,
    )
    agent = QLearningAgent(
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        seed=args.seed,
    )

    recent_results = []
    for episode in tqdm(range(episodes), desc="Training Q-learning"):
        result = run_episode(env, agent, seed=args.seed + episode, training=True)
        agent.decay_epsilon()
        recent_results.append(result)
        if len(recent_results) > 100:
            recent_results.pop(0)

    results_dir = PROJECT_ROOT / "results"
    q_path = results_dir / "q_table.pkl"
    agent.save(q_path)
    train_summary = summarize_results(recent_results)
    train_summary["episodes_trained"] = float(episodes)
    train_summary["final_epsilon"] = float(agent.epsilon)
    train_summary["q_table_states"] = float(len(agent.q_table))
    save_json({"qlearning_train": train_summary}, results_dir / "training_summary.json")

    print(f"Saved Q-table to {q_path}")
    print(
        "Recent training summary: "
        f"success={train_summary['success_rate']:.3f}, "
        f"reward={train_summary['average_reward']:.2f}, "
        f"SPL={train_summary['spl']:.3f}, "
        f"epsilon={agent.epsilon:.3f}"
    )


if __name__ == "__main__":
    main()
