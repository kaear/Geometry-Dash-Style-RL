# Geometry Dash RL

A simplified **Geometry Dash-inspired game environment** for a CS 175 reinforcement learning project. The goal is to investigate how **curriculum learning** and **reward shaping** affect an agent's ability to learn jump timing and complete unseen levels.

**Current status: Milestone 1 — basic environment, PPO training, and visualization.** The initial game is working; the planned controlled experiments have **not** been implemented or run yet.

## Features implemented

- **Custom Gymnasium environment** (`geometry_env.py`) with automatic forward movement, gravity, jumping, landing, spike collision, and level completion
- **Two discrete actions:** `0` = wait and `1` = jump when grounded
- **Seven-dimensional observation vector:** player height, vertical velocity, grounded indicator, and distance and height for each of the next two obstacles
- **Fixed introductory level** containing three spikes; episodes terminate on collision or completion, or truncate at a step limit
- **Two reward modes:** sparse terminal rewards (`+1` for completion, `-1` for collision) and shaped rewards (the same terminal rewards plus `0.01 × distance advanced / reference distance` on nonterminal steps by default)
- **Random and heuristic baselines** and a Gymnasium API check (`smoke_test.py`)
- **Initial PPO training** using Stable-Baselines3 (`train_ppo.py`)
- **Pygame viewer** for manual play or watching random, heuristic, and PPO agents (`view_game.py`)

The environment is a lightweight **original Python simulator**, not a port of the original Geometry Dash game or a direct adaptation of a JavaScript clone. Its physics and collision detection are intentionally simplified.

## Project files

| File | Purpose |
| --- | --- |
| `geometry_env.py` | Game simulation, observations, actions, rewards, and Gymnasium API |
| `smoke_test.py` | API validation and 20-episode random/heuristic baseline tests |
| `train_ppo.py` | Train PPO on the fixed level and save a checkpoint |
| `evaluate_policy.py` | Report completion, collisions, progress, and return for random, heuristic, or PPO play |
| `view_game.py` | Pygame viewer with manual, random, heuristic, and PPO modes |
| `requirements.txt` | Python dependencies |

## Installation

Python 3.10+ is recommended, provided compatible dependency wheels are available for your platform.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

## Run the project

### Check the environment and baseline agents

```bash
python smoke_test.py
```

This validates the Gymnasium interface and runs 20 episodes each with random and heuristic actions.

### Play manually

```bash
python view_game.py --mode manual
```

Press **Space** or **Up Arrow** to jump. Other controls: **R** to restart, **P** to pause/resume, and **Esc** to close.

### Watch baseline agents

```bash
python view_game.py --mode random
python view_game.py --mode heuristic
```

### Train PPO

```bash
python train_ppo.py
```

The training script defaults to seed 42 and requests 50,000 environment steps. PPO collects full rollouts, so this run collects 51,200 steps. Training uses **sparse rewards** on the fixed level and saves the seven-feature policy to `models/ppo_fixed_level_v2.zip`. Use `--timesteps`, `--seed`, and `--output` to configure the run.

### Evaluate on the fixed level

```bash
python evaluate_policy.py --mode random
python evaluate_policy.py --mode heuristic
python evaluate_policy.py --mode ppo
```

The random baseline defaults to 20 attempts with a seeded action sampler. The heuristic and PPO default to one attempt because their actions and the fixed layout are deterministic. Use `--stochastic` to sample PPO actions over 20 attempts by default. The evaluator also accepts `--episodes`, `--seed`, `--reward-mode`, and `--model`.

### Watch the PPO agent

```bash
python view_game.py --mode ppo
```

To slow playback, add `--fps 20`. The viewer uses the same simulator as training. Train the current checkpoint locally before running PPO mode. The tracked `models/ppo_fixed_level.zip` is a legacy nine-feature checkpoint that requires the older simulator.

## Initial tests

Headless evaluation on the fixed level with sparse rewards:

| Agent | Episodes completed | Average progress |
| --- | ---: | ---: |
| Random (action seed 1000) | 2 / 20 (10%) | 69.4% |
| Heuristic | 1 / 1 (100%) | 100.0% |
| PPO, deterministic (51,200 steps) | 0 / 1 (0%) | 51.0% |
| PPO, sampled (51,200 steps) | 4 / 20 (20%) | 62.9% |
| PPO, deterministic (151,552 steps) | 0 / 1 (0%) | 51.0% |
| PPO, sampled (151,552 steps) | 5 / 20 (25%) | 72.7% |

Both PPO runs used training seed 42. The deterministic policies collided at the second spike. The longer run used `python train_ppo.py --timesteps 150000 --output models/ppo_fixed_level_150k.zip`. Sampled evaluations used action seed 1000. These runs check behavior on the training layout. Generalization requires the planned held-out levels.

## Planned work

1. Implement seeded procedural generation of physically feasible easy, medium, and hard levels
2. Create separate training, validation, and held-out test level sets
3. Implement curriculum learning and a direct-hard-training baseline
4. Compare sparse and progress-shaped rewards in a controlled **2 × 2 PPO experiment** with matched training budgets and multiple seeds
5. Plot learning curves and compare completion rate, progress, sample efficiency, and generalization
6. Optionally compare DQN if time permits

## Implementation notes and limitations

- The three-spike level and physics constants are provisional. The simulator is not intended as an exact reproduction of the original game.
- Collisions are checked using simplified obstacle geometry rather than pixel-perfect sprite hitboxes.
- Because forward speed is fixed, shaping gives the same bonus on each nonterminal step and rewards surviving longer. The default reference distance is the level length.
- Procedural level generation, curriculum scheduling, held-out evaluation, experiment comparison, and DQN are **not implemented yet**.
- The Pygame window is for inspection and demonstration. Headless Gymnasium stepping is used for training.

## Tools and attribution

- [Gymnasium](https://gymnasium.farama.org/) — environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [Pygame](https://www.pygame.org/) — game visualization and manual controls
- [Geometry Dash](https://www.robtopgames.com/) — gameplay inspiration

The [anaygoenka/GeometryDash](https://github.com/anaygoenka/GeometryDash) browser clone was discussed as a potential gameplay reference, but **no code from that repository was incorporated into this starter**. Attribute any third-party source code you add in the future.
