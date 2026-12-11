"""Train DQN directly on a generated difficulty and select by hard validation."""
import argparse
from math import isfinite
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from geometry_env import DEFAULT_SHAPING_COEF, REWARD_MODES
from levels import DIFFICULTIES, TrainingLevelEnv
from training_validation import TrainingValidation

TRAIN_FREQUENCY = 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="hard")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default="sparse")
    parser.add_argument("--shaping-coef", type=float, default=DEFAULT_SHAPING_COEF)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=153_600)
    parser.add_argument("--eval-every", type=int, default=10_240)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(value <= 0 or value % TRAIN_FREQUENCY for value in (args.timesteps, args.eval_every)):
        parser.error(f"step counts must be positive multiples of {TRAIN_FREQUENCY}")
    if args.seed < 0 or not isfinite(args.shaping_coef) or args.shaping_coef < 0:
        parser.error("seed and shaping coefficient must be finite and nonnegative")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = TrainingLevelEnv(args.difficulty, reward_mode=args.reward_mode,
                           progress_coef=args.shaping_coef)
    monitored_env = Monitor(env)
    model = DQN(
        "MlpPolicy", monitored_env, seed=args.seed, device="cpu", verbose=1,
        policy_kwargs={"net_arch": [64, 64]},
        buffer_size=100_000, learning_starts=4096, train_freq=TRAIN_FREQUENCY,
        gradient_steps=1, exploration_fraction=0.5,
    )
    model.algorithm = "dqn"
    model.observation_mode = env.observation_mode
    model.distance_mode = env.distance_mode
    model.shaping_coef = env.progress_coef
    log_path = args.output.with_suffix(".validation.csv")
    with log_path.open("w", newline="") as log_file:
        callback = TrainingValidation(
            env, False, args.eval_every, log_file, args.seed,
            best_checkpoint=args.output.with_suffix(".best.zip"),
        )
        model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save(args.output)
    print(f"Saved {args.output} after {model.num_timesteps:,} environment steps")
    print(f"Saved validation results to {log_path}")
    monitored_env.close()


if __name__ == "__main__":
    main()
