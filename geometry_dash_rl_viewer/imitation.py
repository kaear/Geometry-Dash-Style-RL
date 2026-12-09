"""Warm-start a PPO policy from solver demonstrations on training layouts."""
import numpy as np
import torch

from geometry_env import GeometryDashEnv
from levels import find_solution


def collect_demonstrations(training_env):
    replay = GeometryDashEnv(distance_mode=training_env.distance_mode,
                             observation_mode=training_env.observation_mode)
    observations, actions = [], []
    for level in training_env.levels:
        replay.obstacles = level.obstacles
        solution = find_solution(replay)
        if solution is None:
            raise ValueError(f"No solution found for training layout {level.id}")
        observation, info = replay.reset()
        for action in solution:
            # Airborne actions do not affect the simulation.
            if observation[2]:
                observations.append(observation)
                actions.append(action)
            observation, _, terminated, truncated, info = replay.step(action)
            if terminated or truncated:
                break
        if not info["success"]:
            raise ValueError(f"Solver replay failed for training layout {level.id}")
    replay.close()
    return np.stack(observations), np.asarray(actions, dtype=np.int64)


def warm_start(model, training_env, epochs, seed):
    observations, actions = collect_demonstrations(training_env)
    print(f"Solver demonstrations: {len(training_env.levels)} training layouts, "
          f"{len(actions)} grounded decisions, {int(actions.sum())} jumps")
    observations = torch.as_tensor(observations, device=model.device)
    actions = torch.as_tensor(actions, device=model.device)
    # Keep the supervised optimizer separate so PPO starts with fresh optimizer state.
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    model.policy.set_training_mode(True)
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for batch in torch.randperm(len(actions), generator=generator).split(64):
            batch = batch.to(model.device)
            distribution = model.policy.get_distribution(observations[batch])
            # Jump labels are much rarer than wait labels.
            weights = 1 + actions[batch]
            loss = -(weights * distribution.log_prob(actions[batch])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"Imitation epoch {epoch}/{epochs} | weighted loss {loss_sum / len(actions):.4f}")
