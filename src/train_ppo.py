"""Train PPO on the fixed level, one difficulty, or an advancing curriculum."""
import argparse
from math import isfinite
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from geometry_env import (
    DEFAULT_SHAPING_COEF, DISTANCE_MODES, OBSERVATION_MODES, REWARD_MODES, GeometryDashEnv,
)
from imitation import warm_start
from levels import DIFFICULTIES, TrainingLevelEnv
from training_validation import TrainingValidation

ROLLOUT_STEPS = 2048

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--difficulty", choices=DIFFICULTIES)
    layout.add_argument("--curriculum", action="store_true")
    parser.add_argument("--curriculum-steps", type=int, nargs=2, metavar=("MEDIUM", "HARD"),
                        help="advance the curriculum at two fixed training step counts")
    parser.add_argument("--length-curriculum-steps", type=int, nargs=2, metavar=("SEVEN", "FULL"),
                        help="train on four-spike, seven-spike, then full courses at one difficulty")
    parser.add_argument("--eval-every", type=int, default=5 * ROLLOUT_STEPS,
                        help="validation interval in environment steps for generated levels")
    parser.add_argument("--save-best", action="store_true",
                        help="also save the checkpoint with the best hard-validation score")
    parser.add_argument("--imitation-epochs", type=int, default=0,
                        help="warm-start the policy from solver demonstrations before PPO")
    parser.add_argument("--recovery-rounds", type=int, default=0,
                        help="collect and learn from solver labels on states reached by the policy")
    parser.add_argument("--late-timing-demo", action="store_true",
                        help="include timing decisions from after the first spike during imitation")
    parser.add_argument("--checkpoint-start-prob", type=float, default=0.0,
                        help="probability of a solver-verified mid-level start during training")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default="sparse")
    parser.add_argument("--shaping-coef", type=float, default=DEFAULT_SHAPING_COEF,
                        help="maximum shaping bonus per level")
    parser.add_argument("--early-jump-penalty", type=float, default=0.0,
                        help="penalty for jumping too early to clear the first spike during training")
    parser.add_argument("--distance-mode", choices=DISTANCE_MODES, default="normalized")
    parser.add_argument("--observation-mode", choices=OBSERVATION_MODES, default="local")
    args = parser.parse_args()
    if args.timesteps < 1 or args.seed < 0:
        parser.error("timesteps must be positive and seed must be nonnegative")
    if not isfinite(args.shaping_coef) or args.shaping_coef < 0:
        parser.error("--shaping-coef must be finite and nonnegative")
    if not isfinite(args.early_jump_penalty) or args.early_jump_penalty < 0:
        parser.error("--early-jump-penalty must be finite and nonnegative")
    if args.curriculum_steps:
        if not args.curriculum:
            parser.error("--curriculum-steps requires --curriculum")
        medium_step, hard_step = args.curriculum_steps
        if not 0 < medium_step < hard_step < args.timesteps:
            parser.error("curriculum steps must be positive, increasing, and below the budget")
        if medium_step % ROLLOUT_STEPS or hard_step % ROLLOUT_STEPS:
            parser.error(f"curriculum steps must be multiples of {ROLLOUT_STEPS}")
    if args.length_curriculum_steps:
        if not args.difficulty:
            parser.error("--length-curriculum-steps requires --difficulty")
        seven_step, full_step = args.length_curriculum_steps
        if not 0 < seven_step < full_step < args.timesteps:
            parser.error("course-length transition steps must be positive, increasing, and below the budget")
        if seven_step % ROLLOUT_STEPS or full_step % ROLLOUT_STEPS:
            parser.error(f"course-length transition steps must be multiples of {ROLLOUT_STEPS}")
    difficulty = "easy" if args.curriculum else args.difficulty
    if not 0 <= args.checkpoint_start_prob <= 1 or (args.checkpoint_start_prob and not difficulty):
        parser.error("--checkpoint-start-prob must be between 0 and 1 and requires generated levels")
    if args.imitation_epochs < 0 or (args.imitation_epochs and not difficulty):
        parser.error("--imitation-epochs must be nonnegative and requires generated levels")
    if args.recovery_rounds < 0 or (args.recovery_rounds and not args.imitation_epochs):
        parser.error("--recovery-rounds must be nonnegative and requires --imitation-epochs")
    if args.late_timing_demo and (not args.imitation_epochs or args.distance_mode != "normalized"
                                 or args.observation_mode != "local"):
        parser.error("--late-timing-demo requires imitation and normalized two-spike observations")
    if args.save_best and not difficulty:
        parser.error("--save-best requires --curriculum or --difficulty")
    if args.output is None and (difficulty or args.reward_mode != "sparse"
                                or args.distance_mode != "normalized" or args.observation_mode != "local"
                                or args.early_jump_penalty):
        parser.error("--output is required for generated levels, reward shaping, or adjusted observations")
    if args.eval_every < ROLLOUT_STEPS or args.eval_every % ROLLOUT_STEPS:
        parser.error(f"--eval-every must be a positive multiple of {ROLLOUT_STEPS}")
    output = args.output or Path("models/ppo_fixed_level_v2.zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    env_options = dict(reward_mode=args.reward_mode, distance_mode=args.distance_mode,
                       observation_mode=args.observation_mode, progress_coef=args.shaping_coef,
                       early_jump_penalty=args.early_jump_penalty)
    if difficulty:
        env = TrainingLevelEnv(difficulty, checkpoint_start_prob=args.checkpoint_start_prob,
                               **env_options)
    else:
        env = GeometryDashEnv(**env_options)
    monitored_env = Monitor(env)
    model = PPO("MlpPolicy", monitored_env, seed=args.seed, n_steps=ROLLOUT_STEPS,
                verbose=1, device="cpu")
    model.distance_mode = args.distance_mode
    model.observation_mode = args.observation_mode
    model.shaping_coef = args.shaping_coef
    if args.checkpoint_start_prob:
        model.checkpoint_start_prob = args.checkpoint_start_prob
    if args.early_jump_penalty:
        model.early_jump_penalty = args.early_jump_penalty
    if args.imitation_epochs:
        model.imitation_epochs = args.imitation_epochs
        model.recovery_rounds = args.recovery_rounds
        model.late_timing_demo = args.late_timing_demo
        warm_start(model, env, args.imitation_epochs, args.seed, args.recovery_rounds,
                   late_timing_demo=args.late_timing_demo)
        imitation_checkpoint = output.with_suffix(".imitation.zip")
        model.save(imitation_checkpoint)
        print(f"Saved imitation-only checkpoint to {imitation_checkpoint}")
    if args.curriculum_steps:
        model.curriculum_steps = args.curriculum_steps
    if args.length_curriculum_steps:
        model.length_curriculum_steps = args.length_curriculum_steps
    if difficulty:
        log_path = output.with_suffix(".validation.csv")
        best_checkpoint = output.with_suffix(".best.zip") if args.save_best else None
        with log_path.open("w", newline="") as log_file:
            callback = TrainingValidation(
                env, args.curriculum, args.eval_every, log_file, args.seed,
                best_checkpoint=best_checkpoint, curriculum_steps=args.curriculum_steps,
                length_steps=args.length_curriculum_steps,
            )
            model.learn(total_timesteps=args.timesteps, callback=callback)
        print(f"Saved validation results to {log_path}")
    else:
        model.learn(total_timesteps=args.timesteps)
    model.save(output)
    print(f"Saved {output} after {model.num_timesteps:,} environment steps")
    monitored_env.close()
