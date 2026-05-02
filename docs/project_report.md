# Embodied-GridNav Project Report

## Abstract

Embodied-GridNav is an educational and research-oriented mini-benchmark for goal-conditioned embodied navigation. The project implements a lightweight 2D grid environment with egocentric partial observation, unknown-map exploration, belief-map construction, planning baselines, a frontier exploration agent, and a compact Q-learning baseline. The goal is not to report strong performance claims, but to provide a clear and reproducible platform for studying perception-action loops, mapping, planning, and learning in embodied AI.

## Introduction

Embodied AI studies agents that make decisions through interaction with an environment. Navigation is a core task because the agent must connect perception, memory, action, and goal-directed planning. Large simulators such as Habitat and AI2-THOR are powerful, but they can be heavy for a small learning project or summer school application.

Embodied-GridNav keeps the environment simple while preserving important concepts: local observation, orientation, partial observability, collision handling, online mapping, exploration, planning, learning, and quantitative evaluation.

## Task Definition

Each episode contains a randomly generated grid map with free cells, obstacles, one start position, one goal position, and one oriented agent. The task is to reach the goal within a fixed step budget. The environment checks that the generated map has at least one valid path from start to goal.

Difficulty levels define the grid size, obstacle density, and maximum step count:

| Difficulty | Grid Size | Obstacle Density | Max Steps |
| --- | ---: | ---: | ---: |
| easy | 10 | 0.15 | 100 |
| medium | 15 | 0.25 | 200 |
| hard | 20 | 0.32 | 300 |

## Environment Design

The environment is a discrete indoor-like grid world. The full map is available in diagnostic `info` for expert planners and visualization, but ordinary agents should rely on the local observation and their internal memory.

Map generation uses a seeded NumPy random generator, making experiments reproducible. Obstacles are sampled by density, then start and goal cells are selected from free space. A shortest-path check rejects unsolvable maps.

## Observation and Action Space

The observation includes a local egocentric grid with default size 5x5. It rotates with the agent orientation, so the same global scene can produce different local observations depending on the heading. The observation uses unknown, free, obstacle, goal, and agent labels.

The action space is:

- `move_forward`
- `turn_left`
- `turn_right`
- `stay`

Forward motion can fail when the next cell is outside the map or blocked by an obstacle. Such events are counted as collisions.

## Agents and Algorithms

**RandomAgent** samples actions uniformly and acts as a lower-bound baseline.

**GreedyAgent** uses the relative goal vector and tries to reduce the distance to the goal. It is simple and does not build a full plan.

**BFSAgent** is an expert planner over `(row, col, orientation)` states. It uses the full map and returns a shortest action sequence under unit action costs.

**AStarAgent** uses the same state space as BFS with Manhattan distance as an admissible heuristic. It is a planning baseline rather than a learned policy.

**FrontierExplorationAgent** starts with an unknown belief map. It updates known cells from egocentric observations, searches for frontier cells adjacent to unknown space, and plans to them using BFS over known free cells. Once the goal is observed, it plans to the goal.

**QLearningAgent** is a tabular learning baseline. Its state representation uses egocentric goal direction and local obstacle flags. It is intentionally small and transparent.

## Evaluation Metrics

The evaluation script reports:

- success rate
- average path length
- average reward
- collision rate
- SPL
- normalized path efficiency
- average explored ratio
- timeout rate

Metrics are saved as JSON and CSV files. When `--difficulty all` is used, the script also saves `metrics_by_difficulty.json` and `metrics_by_difficulty.csv`.

## Experiments

The standard evaluation command is:

```bash
python evaluate.py --episodes 50 --agents random greedy bfs astar frontier --difficulty all --seed 42
```

The project also supports a Q-learning workflow:

```bash
python train.py --episodes 1000 --difficulty medium --seed 42
python evaluate.py --episodes 50 --agents random greedy bfs astar frontier qlearning --difficulty medium --seed 42
```

Visualization scripts generate trajectory plots, animated GIFs, belief-map examples, and metric comparison charts.

## Results and Analysis

In small seeded smoke tests, BFS and A* usually reach the goal reliably because they use the full map. Frontier exploration performs worse than expert planners but is more aligned with partial observability because it must discover the map online. Greedy can solve some easy episodes but often gets stuck in harder maps. Random is mainly useful as a sanity-check baseline.

These results are expected for this design. The project demonstrates method differences rather than broad superiority.

## Limitations

The environment is a 2D grid world, not a photorealistic simulator. It does not include RGB-D perception, continuous control, semantic objects, language instructions, sensor noise, or realistic robot dynamics. The Q-learning baseline is simple and may not generalize well across randomly generated maps.

## Future Work

Future extensions could include visual navigation from rendered observations, semantic mapping, object-goal navigation, vision-language navigation, noisy actuation, DQN or PPO policies, integration with Habitat or AI2-THOR, and LLM-based embodied planning agents.
