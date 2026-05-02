# Embodied-GridNav

A lightweight **Embodied AI** project for **goal-conditioned navigation** with **egocentric observation** in a 2-D grid world.

In this project, an oriented agent is placed in a grid-based indoor scene. At each step, it receives a local first-person observation aligned with its current heading and chooses an action to move toward a target goal while avoiding obstacles. The project is intentionally small and reproducible, focusing on the core navigation loop rather than large-scale simulation.

## Project Summary

Embodied-GridNav implements a compact navigation environment, several baseline agents, trajectory visualization, and standard navigation metrics. It is suitable as a learning-oriented project for demonstrating:

- agent-environment interaction
- goal-conditioned navigation
- egocentric local observation
- path planning baselines
- a simple reinforcement learning baseline
- reproducible evaluation and visualization

The project is designed to show a clear implementation workflow and a basic understanding of embodied navigation, rather than to serve as a competitive benchmark.

## Chinese Project Introduction

本项目实现了一个轻量级的具身智能导航环境。智能体在二维网格场景中根据自身朝向获得局部第一视角观测，并通过离散动作与环境交互，完成从起点到目标点的导航任务。项目包含随机策略、BFS、A* 路径规划以及基于 Q-learning 的强化学习基线，并提供轨迹可视化、GIF 动画和成功率、路径长度、碰撞率、SPL 等导航评估指标。通过该项目，我系统学习了智能体-环境交互、感知-动作闭环、目标条件导航、路径规划方法、强化学习基线和导航任务评估流程。

## Method Overview

The environment contains free cells, obstacles, an oriented agent, and a target goal. The agent can execute four discrete actions:

- `move_forward`
- `turn_left`
- `turn_right`
- `stay`

Each observation includes:

- local egocentric grid view aligned with the agent heading
- agent position and orientation
- goal position
- relative goal vector

Implemented agents:

| Agent | Role |
| --- | --- |
| `RandomAgent` | Random action baseline |
| `BFSAgent` | Breadth-first planning baseline over position-orientation states |
| `AStarAgent` | Heuristic planner using Manhattan distance |
| `QLearningAgent` | Tabular reinforcement learning baseline |

Reward design:

- reaching the goal: `+10`
- ordinary step: `-0.01`
- collision with wall or obstacle: `-1`
- optional shaping during Q-learning training

## Project Structure

```text
Embodied-GridNav/
|-- README.md
|-- requirements.txt
|-- main.py
|-- train.py
|-- evaluate.py
|-- scripts/
|   `-- generate_demo_assets.py
|-- agents/
|   |-- astar_agent.py
|   |-- bfs_agent.py
|   |-- q_learning_agent.py
|   `-- random_agent.py
|-- env/
|   |-- grid_env.py
|   `-- renderer.py
|-- utils/
|   |-- io_utils.py
|   `-- metrics.py
|-- assets/
|   `-- demo.gif
|-- results/
|   |-- trajectory.png
|   |-- metrics.csv
|   `-- metrics.json
`-- docs/
    `-- project_report.md
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run an A* demo episode and save visualizations:

```bash
python main.py --agent astar --seed 42
```

Generate README assets in one command:

```bash
python scripts/generate_demo_assets.py
```

This creates or updates:

- `results/trajectory.png`
- `assets/demo.gif`
- `results/metrics.csv`

## Visualization

The static plot shows obstacles, start cell, goal cell, trajectory, and final agent pose.

![Trajectory](results/trajectory.png)

The GIF shows the A* agent moving from start to goal over the full episode.

![Demo](assets/demo.gif)

## Training

Train the Q-learning baseline:

```bash
python train.py --episodes 1000 --seed 42
```

For a fast smoke test:

```bash
python train.py --quick --seed 42
```

The trained Q-table is saved to:

```text
results/q_table.pkl
```

## Evaluation

Evaluate planning and random baselines:

```bash
python evaluate.py --episodes 100 --agents random bfs astar --seed 42
```

Evaluate all methods after training Q-learning:

```bash
python evaluate.py --episodes 100 --agents random bfs astar qlearning --seed 42
```

Metrics are saved to:

- `results/metrics.json`
- `results/metrics.csv`

## Results

The following table is an example generated locally with:

```bash
python scripts/generate_demo_assets.py
```

| Agent | Episodes | Success Rate | Avg. Path Length | Collision Rate | Avg. Reward | SPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A* | 1 | 1.00 | 22.00 | 0.00 | 9.78 | 0.64 |

For broader comparison, run `evaluate.py` with multiple agents. The exact values depend on random seed, obstacle density, map size, and whether Q-learning has been trained.

## Metrics

| Metric | Meaning |
| --- | --- |
| Success Rate | Fraction of episodes where the agent reaches the goal |
| Average Path Length | Average number of executed environment steps |
| Collision Rate | Collision count divided by total steps |
| Average Reward | Mean episode return |
| SPL | Success weighted by path length |

## What I Learned

Through this project, I learned how to implement and evaluate a small embodied navigation system end to end:

- **Agent-environment interaction:** designing reset, step, reward, termination, and diagnostic information.
- **Perception-action loop:** using egocentric observations and repeated actions instead of a single static prediction.
- **Path planning:** implementing BFS and A* over position-orientation states.
- **Reinforcement learning baseline:** building a tabular Q-learning agent as a simple learning-based comparison.
- **Navigation evaluation metrics:** reporting success rate, path length, collision rate, reward, and SPL.

## Scope

This is a compact educational and portfolio-style project. It is intended to demonstrate core concepts in embodied navigation with clear code and reproducible outputs. It is not a benchmark system or a replacement for large embodied AI simulators such as Habitat, AI2-THOR, or Isaac Sim.

## Future Work

- Replace tabular Q-learning with DQN or PPO.
- Train neural policies directly from raw egocentric grid observations.
- Add object categories and semantic goal descriptions.
- Add partial observability and online map building.
- Compare learned policies with planning under noisy perception or dynamics.
