"""Log full-level validation and advance the training curricula."""
import csv

from stable_baselines3.common.callbacks import BaseCallback

from evaluate_policy import evaluate
from geometry_env import GeometryDashEnv
from levels import DIFFICULTIES, load_split


class TrainingValidation(BaseCallback):
    STAGES = tuple(DIFFICULTIES)
    PASS_RATE = 0.80
    FIELDS = (
        "timesteps", "seed", "strategy", "reward_mode", "training_difficulty",
        "validation_difficulty", "next_difficulty", "episodes", "completions",
        "collisions", "completion_rate", "mean_progress", "mean_return", "mean_spikes_cleared",
        "training_spike_limit", "next_spike_limit",
    )

    def __init__(self, env, curriculum, every, log_file, seed, best_checkpoint=None,
                 curriculum_steps=None, length_steps=None):
        super().__init__()
        self.env = env
        self.curriculum = curriculum
        self.schedule = dict(zip(curriculum_steps, self.STAGES[1:])) if curriculum_steps else {}
        self.length_schedule = dict(zip(length_steps, (7, None))) if length_steps else {}
        self.strategy = "curriculum" if curriculum else "direct"
        if self.schedule:
            self.strategy = "fixed-curriculum"
        if self.length_schedule:
            self.strategy += " + length curriculum"
            self.env.spike_limit = 4
        self.every = every
        self.seed = seed
        self.best_checkpoint = best_checkpoint
        self.best_score = None
        self.writer = csv.DictWriter(log_file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.log_file = log_file
        difficulties = self.STAGES if curriculum else dict.fromkeys((env.difficulty, "hard"))
        self.validation_levels = {
            difficulty: load_split(difficulty, "validation") for difficulty in difficulties
        }
        self.validation_env = GeometryDashEnv(reward_mode=env.reward_mode,
                                              distance_mode=env.distance_mode,
                                              observation_mode=env.observation_mode,
                                              progress_coef=env.progress_coef)

    def _on_rollout_start(self):
        # The agent has finished updating on the preceding rollout at this point.
        if self.num_timesteps and self.num_timesteps % self.every == 0:
            self._validate(allow_advance=True)
        elif self.num_timesteps in self.schedule:
            self._advance(self.schedule[self.num_timesteps])
        elif self.num_timesteps in self.length_schedule:
            self._extend_level(self.length_schedule[self.num_timesteps])

    def _on_step(self):
        return True

    def _on_training_end(self):
        self._validate(allow_advance=False)
        self.validation_env.close()

    def _predict(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

    def _advance(self, next_stage):
        stage = self.env.difficulty
        self.env.set_difficulty(next_stage)
        print(f"Curriculum advanced from {stage} to {next_stage} at {self.num_timesteps:,} steps")

    def _extend_level(self, spike_limit):
        self.env.spike_limit = spike_limit
        stage = f"{spike_limit} spikes" if spike_limit is not None else "full levels"
        print(f"Course-length curriculum switched to {stage} at {self.num_timesteps:,} steps")

    def _validate(self, allow_advance):
        stage = self.env.difficulty
        spike_limit = self.env.spike_limit
        # Hard validation is the shared learning curve across all conditions.
        # When the current stage is already hard, use the same evaluation once.
        results = {
            difficulty: evaluate(self.validation_env, self._predict, self.validation_levels[difficulty])
            for difficulty in dict.fromkeys((stage, "hard"))
        }
        if self.best_checkpoint is not None:
            hard = results["hard"]
            score = (hard["completion_rate"], hard["mean_progress"])
            if self.best_score is None or score > self.best_score:
                self.model.save(self.best_checkpoint)
                self.best_score = score
                print(f"Saved best hard-validation checkpoint at {self.num_timesteps:,} steps "
                      f"to {self.best_checkpoint}")
        next_stage = stage
        if allow_advance:
            if self.schedule:
                next_stage = self.schedule.get(self.num_timesteps, stage)
            elif (self.curriculum and stage != self.STAGES[-1]
                  and results[stage]["completion_rate"] >= self.PASS_RATE):
                next_stage = self.STAGES[self.STAGES.index(stage) + 1]
            if next_stage != stage:
                self._advance(next_stage)
            if self.num_timesteps in self.length_schedule:
                self._extend_level(self.length_schedule[self.num_timesteps])

        strategy = self.strategy
        if getattr(self.model, "algorithm", "ppo") == "dqn":
            strategy += " + DQN"
        elif getattr(self.model, "recovery_rounds", 0):
            strategy += " + recovery"
        elif getattr(self.model, "imitation_epochs", 0):
            strategy += " + imitation"
        if getattr(self.model, "late_timing_demo", False):
            strategy += " + late timing"
        if getattr(self.model, "checkpoint_start_prob", 0):
            strategy += " + checkpoint starts"
        if getattr(self.model, "early_jump_penalty", 0):
            strategy += " + early jump penalty"
        for difficulty, result in results.items():
            self.writer.writerow({
                "timesteps": self.num_timesteps,
                "seed": self.seed,
                "strategy": strategy,
                "reward_mode": self.env.reward_mode,
                "training_difficulty": stage,
                "validation_difficulty": difficulty,
                "next_difficulty": next_stage,
                "training_spike_limit": spike_limit if spike_limit is not None else "full",
                "next_spike_limit": self.env.spike_limit if self.env.spike_limit is not None else "full",
                **result,
            })
            print(f"Validation at {self.num_timesteps:,} steps on {difficulty}: "
                  f"{result['completions']}/{result['episodes']} completed, "
                  f"{result['mean_progress']:.1%} mean progress")
        self.log_file.flush()
