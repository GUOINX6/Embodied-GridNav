"""Generate README demo assets for Embodied-GridNav.

Running this script creates:

- results/trajectory.png
- assets/demo.gif
- results/metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents import AStarAgent  # noqa: E402
from env.grid_env import GridNavEnv  # noqa: E402
from env.renderer import render_trajectory, save_episode_gif  # noqa: E402
from utils.metrics import EpisodeResult, compute_spl, summarize_results  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate README trajectory, GIF, and metrics assets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--obstacle-prob", type=float, default=0.2)
    parser.add_argument("--fps", type=int, default=4)
    return parser.parse_args()


def run_astar_demo(args: argparse.Namespace) -> tuple[GridNavEnv, EpisodeResult, float, List[int]]:
    env = GridNavEnv(
        size=args.size,
        obstacle_prob=args.obstacle_prob,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    agent = AStarAgent()

    observation = env.reset(seed=args.seed)
    agent.reset(env)

    total_reward = 0.0
    collisions = 0
    orientations = [env.orientation]
    done = False
    final_info: Dict[str, object] = {
        "success": False,
        "steps": 0,
        "path_length": 0,
        "shortest_path_length": env.shortest_path_length,
    }

    while not done:
        action = agent.act(observation)
        observation, reward, done, info = env.step(action)
        total_reward += float(reward)
        collisions += int(bool(info.get("collision", False)))
        orientations.append(env.orientation)
        final_info = info

    path_length = int(final_info["path_length"])
    shortest_path_length = int(final_info["shortest_path_length"])
    success = bool(final_info["success"])
    result = EpisodeResult(
        success=success,
        steps=int(final_info["steps"]),
        path_length=path_length,
        shortest_path_length=shortest_path_length,
        collisions=collisions,
        total_reward=total_reward,
        spl=compute_spl(success, path_length, shortest_path_length),
    )
    return env, result, total_reward, orientations


def save_metrics_csv(row: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    assets_dir = PROJECT_ROOT / "assets"
    results_dir = PROJECT_ROOT / "results"
    assets_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    env, episode_result, total_reward, orientations = run_astar_demo(args)

    render_trajectory(
        env.get_map(),
        env.get_trajectory(),
        env.start_pos,
        env.goal_pos,
        results_dir / "trajectory.png",
        title=f"A* trajectory | success={episode_result.success} | reward={total_reward:.2f}",
        orientation=env.orientation,
    )
    save_episode_gif(
        env.get_map(),
        env.get_trajectory(),
        env.start_pos,
        env.goal_pos,
        assets_dir / "demo.gif",
        orientations=orientations,
        fps=args.fps,
    )

    metrics = summarize_results([episode_result])
    metrics_row: Dict[str, object] = {"agent": AStarAgent.name}
    metrics_row.update(metrics)
    save_metrics_csv(metrics_row, results_dir / "metrics.csv")

    print(f"Saved trajectory to {results_dir / 'trajectory.png'}")
    print(f"Saved demo GIF to {assets_dir / 'demo.gif'}")
    print(f"Saved metrics to {results_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
