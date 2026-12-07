"""Train PPO on the fixed beginner level or on one difficulty's training split."""
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from geometry_env import GeometryDashEnv
from levels import DIFFICULTIES, TrainingLevelEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--difficulty", choices=DIFFICULTIES)
    parser.add_argument("--reward-mode", choices=("sparse", "shaped"), default="sparse")
    args = parser.parse_args()
    if args.timesteps < 1 or args.seed < 0:
        parser.error("timesteps must be positive and seed must be nonnegative")
    if args.output is None and (args.difficulty or args.reward_mode != "sparse"):
        parser.error("--output is required for generated levels or shaped rewards")
    output = args.output or Path("models/ppo_fixed_level_v2.zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.difficulty:
        env = TrainingLevelEnv(args.difficulty, reward_mode=args.reward_mode)
    else:
        env = GeometryDashEnv(reward_mode=args.reward_mode)
    env = Monitor(env)
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, device="cpu")
    model.learn(total_timesteps=args.timesteps)
    model.save(output)
    print(f"Saved {output} after {model.num_timesteps:,} environment steps")
    env.close()
