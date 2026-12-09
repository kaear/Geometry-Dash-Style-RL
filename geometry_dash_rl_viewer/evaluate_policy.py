"""Evaluate a policy on the introductory level or a fixed set of generated levels."""
import argparse
from pathlib import Path
from statistics import mean

from stable_baselines3 import DQN, PPO

from geometry_env import DEFAULT_SHAPING_COEF, REWARD_MODES, GeometryDashEnv
from levels import DIFFICULTIES, SPLIT_SEEDS, load_split
from smoke_test import heuristic_action
from timing_agent import TimingController

MODEL_TYPES = {"ppo": PPO, "dqn": DQN}


def evaluate(env, choose_action, levels, seed=1000):
    completions = collisions = 0
    progresses, returns, spike_counts = [], [], []
    for episode, level in enumerate(levels):
        if level is not None:
            env.obstacles = level.obstacles
        observation, _ = env.reset(seed=seed + episode)
        episode_return = 0.0
        while True:
            observation, reward, terminated, truncated, info = env.step(choose_action(observation))
            episode_return += reward
            if terminated or truncated:
                completions += info["success"]
                collisions += info["collision"]
                progresses.append(info["progress"])
                returns.append(episode_return)
                spike_counts.append(info["spikes_cleared"])
                break
    return {
        "episodes": len(returns),
        "completions": completions,
        "collisions": collisions,
        "completion_rate": completions / len(returns),
        "mean_progress": mean(progresses),
        "mean_return": mean(returns),
        "mean_spikes_cleared": mean(spike_counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("random", "heuristic", "timing", *MODEL_TYPES), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--stochastic", action="store_true", help="use a trained agent's exploration policy")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default="sparse")
    parser.add_argument("--difficulty", choices=DIFFICULTIES)
    parser.add_argument("--split", choices=SPLIT_SEEDS)
    args = parser.parse_args()
    if args.stochastic and args.mode not in MODEL_TYPES:
        parser.error("--stochastic requires --mode ppo or dqn")
    if args.mode == "dqn" and args.model is None:
        parser.error("--mode dqn requires --model")
    if bool(args.difficulty) != bool(args.split):
        parser.error("--difficulty and --split must be supplied together")
    if args.split and args.episodes is not None:
        parser.error("split evaluation runs exactly one episode per level")
    default_episodes = 20 if args.mode == "random" or args.stochastic else 1
    episodes = args.episodes if args.episodes is not None else default_episodes
    if episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")

    model = None
    if args.mode in MODEL_TYPES:
        model_path = args.model or Path("models/ppo_fixed_level_v2.zip")
        if not model_path.is_file():
            parser.error(f"checkpoint not found: {model_path}")
        model = MODEL_TYPES[args.mode].load(model_path, device="cpu")
    distance_mode = getattr(model, "distance_mode", "normalized")
    env = GeometryDashEnv(reward_mode=args.reward_mode, distance_mode=distance_mode,
                          observation_mode=getattr(model, "observation_mode", "local"),
                          progress_coef=getattr(model, "shaping_coef", DEFAULT_SHAPING_COEF))
    levels = load_split(args.difficulty, args.split) if args.split else (None,) * episodes
    env.action_space.seed(args.seed)
    if args.mode == "random":
        def choose_action(observation):
            return env.action_space.sample()
    elif args.mode == "heuristic":
        choose_action = heuristic_action
    elif args.mode == "timing":
        choose_action = TimingController()
    else:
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

    result = evaluate(env, choose_action, levels, seed=args.seed)
    episodes = result["episodes"]
    collisions = result["collisions"]
    policy = f"{args.mode} (sampled actions)" if args.stochastic else args.mode
    layout = f"{args.difficulty} {args.split} split" if args.split else "fixed level"
    print(f"{policy} | {layout} | {args.reward_mode} rewards | seed {args.seed}")
    print(f"Completion: {result['completions']}/{episodes} ({result['completion_rate']:.1%})")
    print(f"Collisions: {collisions}/{episodes} ({collisions / episodes:.1%})")
    print(f"Mean progress: {result['mean_progress']:.1%}")
    print(f"Mean return: {result['mean_return']:.4f}")
    print(f"Mean spikes cleared: {result['mean_spikes_cleared']:.2f}")
    env.close()


if __name__ == "__main__":
    main()
