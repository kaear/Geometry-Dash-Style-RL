"""Evaluate a policy on the fixed introductory level without opening a window."""
import argparse
from pathlib import Path
from statistics import mean

from stable_baselines3 import PPO

from geometry_env import GeometryDashEnv
from smoke_test import heuristic_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("random", "heuristic", "ppo"), required=True)
    parser.add_argument("--model", type=Path, default=Path("models/ppo_fixed_level_v2.zip"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--stochastic", action="store_true", help="sample PPO actions")
    parser.add_argument("--reward-mode", choices=("sparse", "shaped"), default="sparse")
    args = parser.parse_args()
    if args.stochastic and args.mode != "ppo":
        parser.error("--stochastic requires --mode ppo")
    default_episodes = 20 if args.mode == "random" or args.stochastic else 1
    episodes = args.episodes if args.episodes is not None else default_episodes
    if episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")

    env = GeometryDashEnv(reward_mode=args.reward_mode)
    env.action_space.seed(args.seed)
    if args.mode == "random":
        def choose_action(observation):
            return env.action_space.sample()
    elif args.mode == "heuristic":
        choose_action = heuristic_action
    else:
        if not args.model.is_file():
            parser.error(f"checkpoint not found: {args.model}")
        model = PPO.load(args.model, device="cpu")
        if model.observation_space != env.observation_space:
            parser.error(
                f"checkpoint expects observations with shape {model.observation_space.shape}; "
                f"environment provides {env.observation_space.shape}"
            )
        if args.stochastic:
            model.set_random_seed(args.seed)

        def choose_action(observation):
            action, _ = model.predict(observation, deterministic=not args.stochastic)
            return int(action)

    outcomes, returns = [], []
    for episode in range(episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        episode_return = 0.0
        while True:
            observation, reward, terminated, truncated, info = env.step(choose_action(observation))
            episode_return += reward
            if terminated or truncated:
                outcomes.append(info)
                returns.append(episode_return)
                break

    completions = sum(info["success"] for info in outcomes)
    collisions = sum(info["collision"] for info in outcomes)
    policy = "ppo (sampled actions)" if args.stochastic else args.mode
    print(f"{policy} | fixed level | {args.reward_mode} rewards | seed {args.seed}")
    print(f"Completion: {completions}/{episodes} ({completions / episodes:.1%})")
    print(f"Collisions: {collisions}/{episodes} ({collisions / episodes:.1%})")
    print(f"Mean progress: {mean(info['progress'] for info in outcomes):.1%}")
    print(f"Mean return: {mean(returns):.4f}")
    env.close()


if __name__ == "__main__":
    main()
