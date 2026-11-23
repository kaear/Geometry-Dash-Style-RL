# Geometry Dash RL

A simplified **Geometry Dash-inspired game environment** for a CS 175 reinforcement learning project. The goal is to investigate how **curriculum learning** and **reward shaping** affect an agent's ability to learn jump timing and complete unseen levels.

**Current status: Milestone 1 — basic environment, PPO training, and visualization.** The initial game is working; the planned controlled experiments have **not** been implemented or run yet.

## Features implemented

- **Custom Gymnasium environment** (`geometry_env.py`) with automatic forward movement, gravity, jumping, landing, spike collision, and level completion
- **Two discrete actions:** `0` = wait and `1` = jump when grounded
- **Nine-dimensional observation vector:** player height, vertical velocity, grounded indicator, and distance/width/height of each of the next two obstacles
- **Fixed introductory level** containing three spikes; episodes terminate on collision or completion, or truncate at a step limit
- **Two reward modes:** sparse terminal rewards (`+1` for completion, `-1` for collision) and shaped rewards (the same terminal rewards plus `+0.01` on nonterminal steps)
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

The training script requests 50,000 environment steps and saves the policy to `models/ppo_fixed_level.zip` (the number of collected steps may be slightly higher due to PPO rollout batches). Training runs with **sparse rewards** on the fixed level.

### Watch the PPO agent

```bash
python view_game.py --mode ppo --model models/ppo_fixed_level.zip
```

To slow playback, add `--fps 20`. The viewer runs the same `GeometryDashEnv` state transitions as training. It only adds visualization; it does not change the underlying physics or rewards. Saved models are **not included** with the starter files, so train one first or copy over your earlier checkpoint.

## Initial tests

From one local smoke-test run on the fixed level:

| Agent | Episodes completed | Average progress |
| --- | ---: | ---: |
| Random | 2 / 20 (10%) | 75.1% |
| Heuristic | 20 / 20 (100%) | 100.0% |

A first PPO training run also completed and saved a checkpoint after **51,200** collected environment steps. **PPO success rate has not been separately measured**; successful training and model saving do not establish that the learned policy completes the level reliably.

These results are preliminary checks of the starter environment, **not** results from the planned research experiments. The fixed level is deterministic, so replaying the same deterministic PPO policy can repeat the same behavior.

## Planned work

1. Add a quantitative PPO evaluation script (completion rate, average progress, episode reward)
2. Implement seeded procedural generation of physically feasible easy, medium, and hard levels
3. Create separate training, validation, and held-out test level sets
4. Implement curriculum learning and a direct-hard-training baseline
5. Compare sparse and progress-shaped rewards in a controlled **2 × 2 PPO experiment** with matched training budgets and multiple seeds
6. Plot learning curves and compare completion rate, progress, sample efficiency, and generalization
7. Optionally compare DQN if time permits

## Implementation notes and limitations

- The three-spike level and physics constants are provisional. The simulator is not intended as an exact reproduction of the original game.
- Collisions are checked using simplified obstacle geometry rather than pixel-perfect sprite hitboxes.
- The current shaped reward adds a small positive amount each nonterminal step while the player moves forward at a fixed speed; it will need to be examined carefully when designing the final experiment.
- Procedural level generation, curriculum scheduling, held-out evaluation, experiment comparison, and DQN are **not implemented yet**.
- The Pygame window is for inspection and demonstration. Headless Gymnasium stepping is used for training.

## Tools and attribution

- [Gymnasium](https://gymnasium.farama.org/) — environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [Pygame](https://www.pygame.org/) — game visualization and manual controls
- [Geometry Dash](https://www.robtopgames.com/) — gameplay inspiration

The [anaygoenka/GeometryDash](https://github.com/anaygoenka/GeometryDash) browser clone was discussed as a potential gameplay reference, but **no code from that repository was incorporated into this starter**. Attribute any third-party source code you add in the future.
