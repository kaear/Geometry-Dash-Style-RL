"""Generate reproducible layouts and export the proposed experiment splits."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

from geometry_env import DEFAULT_SHAPING_COEF, SPIKE_WIDTH, GeometryDashEnv


@dataclass(frozen=True)
class Difficulty:
    start_spacing: tuple[int, int]  # tenths of a world unit between groups
    double_chance: float
    minimum_groups: int


DIFFICULTIES = {
    "easy": Difficulty((48, 60), 0.0, 4),
    "medium": Difficulty((36, 47), 0.4, 5),
    "hard": Difficulty((24, 35), 0.6, 6),
}
SPLIT_SEEDS = {
    "train": range(1000, 1032),
    "validation": range(2000, 2016),
    "test": range(3000, 3032),
}


@dataclass(frozen=True)
class Level:
    difficulty: str
    seed: int
    obstacles: tuple[tuple[float, float, float], ...]

    @property
    def id(self):
        return f"{self.difficulty}-{self.seed}"


def find_solution(env, *, from_current=False, first_action=None):
    """Find a legal route from spawn or the current live state without changing it."""
    x, y, vy = (env.x, env.y, env.vy) if from_current else (0.0, 0.0, 0.0)
    remaining_steps = env.max_steps - env.steps if from_current else env.max_steps
    initial = (y, vy)
    reachable = {initial: None}
    history = []
    for step in range(remaining_steps):
        next_reachable = {}
        # At a given step x is identical for every path. Equal vertical states
        # have the same possible futures, so only one path to each is needed.
        for state in reachable:
            y, vy = state
            actions = (0, 1) if y == 0.0 else (0,)
            if step == 0 and first_action is not None:
                actions = (first_action,)
            for action in actions:
                next_x, next_y, next_vy, collided = env.advance(x, y, vy, action)
                if not collided:
                    next_reachable.setdefault((next_y, next_vy), (state, action))
        if not next_reachable:
            return None
        history.append(next_reachable)
        if next_x >= env.level_end:
            state = next(iter(next_reachable))
            actions = []
            for parents in reversed(history):
                state, action = parents[state]
                actions.append(action)
            return tuple(reversed(actions))
        reachable = next_reachable
        x = next_x
    return None


def generate_level(difficulty, seed):
    """Generate a reachable level using a local random stream for this seed."""
    profile = DIFFICULTIES[difficulty]
    rng = Random(seed)
    for _ in range(100):
        start = rng.randint(35, 45)
        obstacles = []
        groups = doubles = 0
        while start <= 224:
            obstacles.append((start / 10, SPIKE_WIDTH, 0.6))
            groups += 1
            if rng.random() < profile.double_chance:
                # Keep both spikes visible with the existing observation features.
                obstacles.append(((start + 8) / 10, SPIKE_WIDTH, 0.6))
                doubles += 1
            start += rng.randint(*profile.start_spacing)
        if groups < profile.minimum_groups:
            continue
        if profile.double_chance and not 0 < doubles < groups:
            continue
        obstacles = tuple(obstacles)
        if find_solution(GeometryDashEnv(obstacles=obstacles)) is not None:
            return Level(difficulty, seed, obstacles)
    raise RuntimeError(f"Could not generate a feasible {difficulty} level for seed {seed}")


def load_split(difficulty, split):
    return tuple(generate_level(difficulty, seed) for seed in SPLIT_SEEDS[split])


def checkpoint_positions(level):
    """Pick grounded positions near the quarter marks along a successful replay."""
    env = GeometryDashEnv(obstacles=level.obstacles)
    solution = find_solution(env)
    if solution is None:
        raise ValueError(f"No solution found for training layout {level.id}")
    env.reset()
    positions = []
    last_spike = level.obstacles[-1][0]
    for action in solution:
        if 0.0 < env.x < last_spike and env.y == 0.0:
            positions.append(env.x)
        env.step(action)
    env.close()
    if not positions:
        return ()
    targets = (env.level_end * fraction for fraction in (0.25, 0.5, 0.75))
    return tuple(dict.fromkeys(
        min(positions, key=lambda x: abs(x - target)) for target in targets
    ))


class TrainingLevelEnv(GeometryDashEnv):
    """Sample a layout from a single difficulty's training split at each reset."""

    def __init__(self, difficulty, reward_mode="sparse", distance_mode="normalized",
                 observation_mode="local", progress_coef=DEFAULT_SHAPING_COEF,
                 checkpoint_start_prob=0.0, early_jump_penalty=0.0):
        if not 0 <= checkpoint_start_prob <= 1:
            raise ValueError("checkpoint_start_prob must be between 0 and 1")
        self.checkpoint_start_prob = checkpoint_start_prob
        self.set_difficulty(difficulty)
        super().__init__(reward_mode=reward_mode, obstacles=self.levels[0].obstacles,
                         distance_mode=distance_mode, observation_mode=observation_mode,
                         progress_coef=progress_coef, early_jump_penalty=early_jump_penalty)
        self.full_level_end = self.level_end
        self.spike_limit = None

    def set_difficulty(self, difficulty):
        """Change the layout pool for future resets."""
        self.levels = load_split(difficulty, "train")
        self.difficulty = difficulty
        if self.checkpoint_start_prob:
            self.checkpoints = {level.id: checkpoint_positions(level) for level in self.levels}

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        level = self.levels[self.np_random.integers(len(self.levels))]
        self.obstacles = level.obstacles
        self.level_end = self.full_level_end
        if self.spike_limit is not None:
            self.obstacles = self.obstacles[:self.spike_limit]
            pos, width, _ = self.obstacles[-1]
            self.level_end = min(self.full_level_end, pos + width + 2 * self.speed)
        self.reference_distance = self.level_end
        if self.checkpoint_start_prob and self.np_random.random() < self.checkpoint_start_prob:
            positions = self.checkpoints[level.id]
            if self.spike_limit is not None:
                positions = tuple(x for x in positions if x < self.obstacles[-1][0])
            if positions:
                self.x = float(self.np_random.choice(positions))
        info.update(progress=self.x / self.level_end, level_id=level.id)
        return self._obs(), info


def build_manifest():
    """Return all splits and verify that their layouts are distinct."""
    manifest = {}
    seen = {}
    for split in SPLIT_SEEDS:
        manifest[split] = {}
        for difficulty in DIFFICULTIES:
            levels = load_split(difficulty, split)
            for level in levels:
                if level.obstacles in seen:
                    raise RuntimeError(f"{level.id} duplicates {seen[level.obstacles]}")
                seen[level.obstacles] = level.id
            manifest[split][difficulty] = [
                {"id": level.id, "seed": level.seed,
                 "obstacles": [list(obstacle) for obstacle in level.obstacles]}
                for level in levels
            ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON file to write")
    args = parser.parse_args()
    manifest = build_manifest()
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    count = sum(len(levels) for split in manifest.values() for levels in split.values())
    print(f"Exported {count} distinct, feasible levels to {args.output}")


if __name__ == "__main__":
    main()
