"""Train a first PPO policy on the fixed beginner level."""
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from geometry_env import GeometryDashEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/ppo_fixed_level_v2.zip"))
    args = parser.parse_args()
    if args.timesteps < 1 or args.seed < 0:
        parser.error("timesteps must be positive and seed must be nonnegative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = Monitor(GeometryDashEnv(reward_mode="sparse"))
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, device="cpu")
    model.learn(total_timesteps=args.timesteps)
    model.save(args.output)
    print(f"Saved {args.output} after {model.num_timesteps:,} environment steps")
    env.close()
