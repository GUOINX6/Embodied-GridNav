# Embodied-GridNav Project Report

## 1. Motivation

Embodied AI focuses on agents that perceive, act, and learn through interaction with an environment. Many modern embodied navigation benchmarks require large simulators and heavy assets, which can be difficult to run in a small portfolio or summer school application setting. Embodied-GridNav aims to keep the core ideas visible while remaining lightweight and reproducible on a local CPU.

The project implements a grid-based indoor navigation task where an oriented agent must reach a target object. Although the world is simple, the agent still needs to handle pose, actions, collisions, local observation, planning, learning, trajectory visualization, and quantitative evaluation.

## 2. Task Definition

The task is goal-conditioned navigation. Each episode contains:

- a 2-D grid map
- free cells and obstacle cells
- one start position
- one goal object position
- an agent orientation from north, east, south, and west

The action space is discrete:

- `move_forward`
- `turn_left`
- `turn_right`
- `stay`

At each step, the environment returns an observation, reward, done flag, and diagnostic information. The episode terminates when the agent reaches the goal or when the maximum step budget is exhausted.

## 3. Environment Design

The default grid size is 15x15. Obstacles, start, and goal are randomly generated with a seeded NumPy random generator. During generation, the environment verifies that at least one valid path exists from the start to the goal. This avoids unsolvable evaluation episodes.

The observation contains a local egocentric view. The view is aligned with the agent orientation, so the same world layout can produce different observations depending on where the agent is facing. This represents the perception-action loop in an embodied navigation setting.

Reward terms are intentionally simple:

- `+10` for reaching the goal
- `-0.01` per step
- `-1` for collision
- optional shaping during Q-learning training

The default maximum episode length is 200 steps.

## 4. Algorithm Design

### RandomAgent

The random policy samples uniformly from all actions. It provides a lower-bound baseline and helps validate the environment.

### BFSAgent

BFS is implemented as an expert planner over the full state `(row, col, orientation)`. This is important because reaching a cell is not enough; the agent's next action depends on its heading. BFS returns the shortest action sequence under unit action costs.

### AStarAgent

A* uses the same state space as BFS and applies Manhattan distance to the goal as the heuristic. The heuristic ignores orientation and obstacles, which makes it simple and efficient for this grid-world setting.

### QLearningAgent

The Q-learning baseline uses a tabular state representation based on egocentric geometry:

```text
(goal_forward, goal_right, front_blocked, left_blocked, right_blocked)
```

This is not meant to be a high-performing neural policy. Its purpose is to demonstrate a complete reinforcement learning loop: local perception, exploration, TD update, epsilon decay, saving a Q-table, and later evaluation.

## 5. Experimental Setup

Evaluation runs multiple seeded episodes and computes:

- success rate
- average path length
- collision rate
- average reward
- SPL

The same episode seed is reused across agents, so the generated maps are comparable. Results are written to `results/metrics.json` and `results/metrics.csv`.

Example commands:

```bash
python main.py --agent astar --seed 42
python evaluate.py --episodes 100 --agents random bfs astar --seed 42
python train.py --episodes 1000 --seed 42
python evaluate.py --episodes 100 --agents random bfs astar qlearning --seed 42
```

## 6. Experimental Results

This repository does not include fabricated benchmark numbers. Users should run the evaluation commands locally to generate reproducible metrics on their own machine.

Expected qualitative behavior:

- BFS and A* should achieve high success because they have access to the global map.
- A* should usually expand less search space than BFS, although this project reports navigation metrics rather than planner expansion counts.
- RandomAgent should have low success and many inefficient episodes.
- Q-learning should demonstrate learning workflow, but may not match planners because it is tabular and trained on randomly generated maps.

## 7. Analysis and Limitations

The project captures several key embodied AI ideas: local observation, orientation-aware action, environment feedback, goal-conditioned behavior, planning-learning comparison, and trajectory visualization. However, it remains a simplified educational environment.

Main limitations:

- The grid world is discrete and does not model continuous robot dynamics.
- The planning agents use global map access, while the observation is local.
- The Q-learning state is compact and not purely visual.
- There is only one goal object and no semantic instruction language.
- Sensor noise and actuation uncertainty are not modeled.

These limitations are intentional for a lightweight demo, but they also point to natural extensions.

## 8. Future Directions

Potential improvements include:

- train a DQN from egocentric observations
- add semantic goals such as object categories
- introduce partial observability with online map memory
- add noisy sensors and stochastic actions
- compare planning and learning under map uncertainty
- implement curriculum learning over obstacle density and map size

## 9. Statement

Embodied-GridNav is a lightweight teaching and research-entry project. It is not presented as a SOTA navigation benchmark. The goal is to provide a clean, runnable, and extensible platform for demonstrating core embodied AI navigation concepts.
