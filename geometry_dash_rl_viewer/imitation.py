"""Warm-start a PPO policy from solver demonstrations on training layouts."""
import numpy as np
import torch

from geometry_env import GeometryDashEnv
from levels import find_solution

RECOVERY_EPOCHS = 20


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


def collect_recovery(model, training_env):
    """Label recoverable grounded states from the current policy's training-level play."""
    replay = GeometryDashEnv(distance_mode=training_env.distance_mode,
                             observation_mode=training_env.observation_mode)
    observations, actions = [], []
    skipped = 0
    for level in training_env.levels:
        replay.obstacles = level.obstacles
        observation, _ = replay.reset()
        while True:
            if observation[2]:
                solution = find_solution(replay, from_current=True)
                if solution:
                    observations.append(observation)
                    actions.append(solution[0])
                else:
                    skipped += 1
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, _ = replay.step(int(action))
            if terminated or truncated:
                break
    replay.close()
    return observations, actions, skipped


def fit_policy(model, observations, actions, optimizer, generator, epochs, samples_per_epoch, label):
    observations = torch.as_tensor(observations, device=model.device)
    actions = torch.as_tensor(actions, device=model.device)
    model.policy.set_training_mode(True)
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        order = torch.randperm(len(actions), generator=generator)[:samples_per_epoch]
        for batch in order.split(64):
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
            print(f"{label} epoch {epoch}/{epochs} | weighted loss {loss_sum / len(order):.4f}")


def warm_start(model, training_env, epochs, seed, recovery_rounds=0):
    observations, actions = collect_demonstrations(training_env)
    print(f"Solver demonstrations: {len(training_env.levels)} training layouts, "
          f"{len(actions)} grounded decisions, {int(actions.sum())} jumps")
    # Keep the supervised optimizer separate so PPO starts with fresh optimizer state.
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    samples_per_epoch = len(actions)
    fit_policy(model, observations, actions, optimizer, generator, epochs,
               samples_per_epoch, "Imitation")
    for round_number in range(1, recovery_rounds + 1):
        extra_obs, extra_actions, skipped = collect_recovery(model, training_env)
        print(f"Recovery round {round_number}: {len(extra_actions)} labeled decisions, "
              f"{sum(extra_actions)} jumps, {skipped} unrecoverable states skipped")
        if extra_actions:
            observations = np.concatenate((observations, np.stack(extra_obs)))
            actions = np.concatenate((actions, np.asarray(extra_actions, dtype=np.int64)))
        # Match the number of supervised updates to training on the original
        # dataset for the same number of epochs.
        fit_policy(model, observations, actions, optimizer, generator, RECOVERY_EPOCHS,
                   samples_per_epoch, f"Recovery round {round_number}")
