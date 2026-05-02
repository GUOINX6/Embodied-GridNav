# Embodied-GridNav: A Lightweight Benchmark for Goal-Conditioned Embodied Navigation

## Overview

Embodied-GridNav is a lightweight **Embodied AI** mini-benchmark for **goal-conditioned navigation** in a 2D grid environment. It focuses on the core perception-action loop: an oriented agent receives an **egocentric partial observation**, updates its belief about an unknown map, and chooses actions to reach a target goal.

The project is designed as an educational and research-oriented GitHub project for comparing **planning**, **heuristic**, **exploration**, and **learning** baselines under reproducible evaluation settings. It intentionally avoids heavy simulators and large dependencies.

## Key Features

- Grid-based embodied navigation environment
- Egocentric partial observation
- Belief map construction
- Goal-conditioned navigation
- Planning baselines: BFS / A*
- Heuristic baselines: Random / Greedy
- Exploration baseline: Frontier Exploration
- Learning baseline: Q-learning
- Reproducible evaluation metrics
- Trajectory and belief-map visualization

## Task Formulation

**State.** The full simulator state contains the grid map, agent position, agent orientation, goal position, step count, and collision history. Expert planners can access the full map through `info["full_map"]`.

**Observation.** The policy receives a local egocentric observation with default `observation_size=5`. The view rotates with the agent orientation and uses:

| Value | Meaning |
| ---: | --- |
| `-1` | unknown |
| `0` | free |
| `1` | obstacle |
| `2` | goal |
| `3` | agent |

**Action space.** The agent chooses one of four discrete actions: `move_forward`, `turn_left`, `turn_right`, or `stay`.

**Reward.** Reaching the goal gives `+10`, each step gives `-0.01`, and collisions give `-1`. Q-learning training can optionally add distance shaping.

**Termination.** An episode ends when the agent reaches the goal or exceeds the difficulty-specific step budget.

**Metrics.** Evaluation reports `success_rate`, `avg_path_length`, `avg_reward`, `collision_rate`, `spl`, `normalized_path_efficiency`, `avg_explored_ratio`, and `timeout_rate`.

## Methods

**Random baseline.** Samples uniformly from all actions and provides a lower-bound sanity check.

**Greedy baseline.** Uses the relative goal direction and tries to move closer to the target. If forward motion is blocked, it turns toward a better heading.

**BFS planner.** Plans over the full `(row, col, orientation)` state space using the full map. It is an expert planning baseline.

**A* planner.** Uses the same orientation-aware state space as BFS with Manhattan distance as the heuristic.

**Frontier exploration.** Maintains a belief map initialized as unknown. It updates the map from egocentric observations, moves toward frontier cells on the boundary between known free space and unknown space, and switches to BFS planning when the goal is observed.

**Q-learning baseline.** Uses a compact tabular state built from egocentric goal direction and local obstacle flags. It demonstrates the learning loop without adding deep learning dependencies.

## Quick Start

```bash
pip install -r requirements.txt
python main.py --agent astar --difficulty medium --seed 42
python evaluate.py --episodes 50 --agents random greedy bfs astar frontier --difficulty all --seed 42
python scripts/plot_results.py
python scripts/generate_demo_assets.py
```

Train and evaluate Q-learning:

```bash
python train.py --episodes 1000 --difficulty medium --seed 42
python evaluate.py --episodes 50 --agents random greedy bfs astar frontier qlearning --difficulty medium --seed 42
```

## Results

The table below is from a small smoke evaluation generated with:

```bash
python evaluate.py --episodes 10 --agents random greedy bfs astar frontier --difficulty all --seed 42
```

Run `evaluate.py` with more episodes to reproduce or update results.

| Agent | Easy Success / SPL | Medium Success / SPL | Hard Success / SPL |
| --- | ---: | ---: | ---: |
| random | 0.00 / 0.000 | 0.20 / 0.012 | 0.00 / 0.000 |
| greedy | 0.50 / 0.326 | 0.20 / 0.133 | 0.00 / 0.000 |
| bfs | 1.00 / 0.800 | 1.00 / 0.704 | 1.00 / 0.728 |
| astar | 1.00 / 0.800 | 1.00 / 0.704 | 1.00 / 0.728 |
| frontier | 0.90 / 0.506 | 1.00 / 0.413 | 0.90 / 0.275 |

## Visualization

![A* trajectory](results/trajectory_astar.png)

![Frontier trajectory](results/trajectory_frontier.png)

![Belief map example](results/belief_map_example.png)

![Success rate comparison](results/success_rate_comparison.png)

![SPL comparison](results/spl_comparison.png)

## What I Learned

- I learned how to formulate an embodied navigation task.
- I implemented egocentric observation and partial observability.
- I compared planning-based, heuristic-based, exploration-based, and learning-based agents.
- I practiced reproducible evaluation and visualization.
- I understood the role of perception-action loops in embodied intelligence.

## Limitations and Future Work

- The current environment is a 2D grid world.
- It does not use real visual input.
- It is not integrated with Habitat or AI2-THOR.
- The Q-learning baseline is intentionally simple.
- Future work can extend the project toward visual navigation, VLN, semantic mapping, and LLM-based embodied agents.

## Project Structure

```text
Embodied-GridNav/
|-- agents/
|-- env/
|-- utils/
|-- scripts/
|-- docs/
|-- assets/
|-- results/
|-- main.py
|-- train.py
|-- evaluate.py
|-- requirements.txt
`-- README.md
```

## Application Description

项目名称：Embodied-GridNav: A Lightweight Benchmark for Goal-Conditioned Embodied Navigation

项目简介：
该项目是一个面向具身智能方向的轻量级目标导航实验平台，围绕智能体在局部观测条件下的目标导航任务展开。项目构建了二维室内网格环境，支持自我中心局部观测、未知地图探索、belief map 构建、路径规划与强化学习 baseline。项目实现并比较了 Random、Greedy、BFS、A*、Frontier Exploration 和 Q-learning 等方法，并提供成功率、SPL、路径长度、碰撞率、探索比例等评估指标和轨迹可视化。通过该项目，我系统实践了具身智能中的智能体-环境交互、感知-动作闭环、目标条件导航、规划与学习方法对比以及可复现实验评估。
