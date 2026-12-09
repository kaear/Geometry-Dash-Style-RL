"""Hand-designed test layouts that probe specific failure modes.

These layouts are never used for training or tuning. Each is checked with the
same solver that screens generated levels, so every layout can be completed.
"""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from geometry_env import DEFAULT_SHAPING_COEF, GeometryDashEnv
from levels import build_manifest, find_solution
from smoke_test import heuristic_action

SPIKE_WIDTH, SPIKE_HEIGHT = 0.7, 0.6
PAIR_OFFSET = 0.8  # same offset the generator uses for double spikes
RANDOM_EPISODES = 50
RANDOM_SEED = 1000


@dataclass(frozen=True)
class HandLevel:
    name: str
    purpose: str
    obstacles: tuple


def layout(*fronts, doubles=()):
    """Spike fronts in world units; fronts listed in `doubles` get an adjacent second spike."""
    spikes = []
    for front in fronts:
        spikes.append((front, SPIKE_WIDTH, SPIKE_HEIGHT))
        if front in doubles:
            spikes.append((round(front + PAIR_OFFSET, 1), SPIKE_WIDTH, SPIKE_HEIGHT))
    return tuple(spikes)


HAND_LEVELS = (
    HandLevel("single-spike", "Sanity check: one spike, one jump.",
              layout(8.0)),
    HandLevel("wide-spacing", "Easy control: five spikes 4.4 units apart, about one jump each.",
              layout(5.0, 9.4, 13.8, 18.2, 22.6)),
    HandLevel("early-spike", "A spike 2 units from spawn tests jump timing right at the start.",
              layout(2.0, 9.0)),
    HandLevel("double-pair", "Adjacent spike pairs must be cleared with one jump.",
              layout(8.0, 15.0, doubles=(8.0, 15.0))),
    HandLevel("two-in-one-jump", "The second spike is inside the first jump's flight; the landing spot matters.",
              layout(6.0, 9.0)),
    HandLevel("spacing-3.0", "Six spikes 3.0 apart, inside the generator's hard spacing range (2.4-3.5).",
              layout(5.0, 8.0, 11.0, 14.0, 17.0, 20.0)),
    HandLevel("tight-2.4", "Four spikes at the tightest hard spacing (2.4).",
              layout(5.0, 7.4, 9.8, 12.2)),
    HandLevel("dense-2.4-long", "Eight spikes at 2.4 spacing: sustained planning with no recovery time.",
              layout(4.0, 6.4, 8.8, 11.2, 13.6, 16.0, 18.4, 20.8)),
    HandLevel("gap-then-cluster", "A long quiet stretch, then a tight cluster; tests waiting vs jumping early.",
              layout(5.0, 14.0, 16.4, 18.8)),
)


def check_levels():
    """Verify feasibility and that no layout duplicates a generated one. Returns problem strings."""
    problems = []
    generated = {}
    for split, by_difficulty in build_manifest().items():
        for difficulty, rows in by_difficulty.items():
            for row in rows:
                generated[tuple(tuple(o) for o in row["obstacles"])] = f"{difficulty}-{row['seed']}"
    names = [level.name for level in HAND_LEVELS]
    if len(set(names)) != len(names):
        problems.append("duplicate level names")
    for level in HAND_LEVELS:
        if find_solution(GeometryDashEnv(obstacles=level.obstacles)) is None:
            problems.append(f"{level.name}: not completable")
        if level.obstacles in generated:
            problems.append(f"{level.name}: duplicates generated level {generated[level.obstacles]}")
    return problems


def run_episode(env, choose_action, level, seed):
    env.obstacles = tuple(sorted(level.obstacles))
    observation, _ = env.reset(seed=seed)
    while True:
        observation, _, terminated, truncated, info = env.step(choose_action(observation))
        if terminated or truncated:
            return {"success": bool(info["success"]), "collision": bool(info["collision"]),
                    "progress": info["progress"], "end_x": round(env.x, 2),
                    "spikes_cleared": info["spikes_cleared"]}


def ppo_policy(model):
    def choose_action(observation):
        action, _ = model.predict(observation, deterministic=True)
        return int(action)
    return choose_action


def env_for_model(model):
    """Rebuild the observation format the checkpoint was trained with."""
    return GeometryDashEnv(distance_mode=getattr(model, "distance_mode", "normalized"),
                           observation_mode=getattr(model, "observation_mode", "local"),
                           progress_coef=getattr(model, "shaping_coef", DEFAULT_SHAPING_COEF))


def condition_name(label):
    """'direct-sparse-44' -> 'direct-sparse'. Other labels are kept as they are."""
    parts = label.split("-")
    return "-".join(parts[:2]) if len(parts) == 3 and parts[2].isdigit() else label


def evaluate_all(model_paths):
    rows = []
    env = GeometryDashEnv()
    env.action_space.seed(RANDOM_SEED)
    for level in HAND_LEVELS:
        for episode in range(RANDOM_EPISODES):
            result = run_episode(env, lambda _: env.action_space.sample(), level, RANDOM_SEED + episode)
            rows.append({"policy": "random", "condition": "random", "level": level.name,
                         "episode": episode, **result})
        result = run_episode(env, heuristic_action, level, RANDOM_SEED)
        rows.append({"policy": "heuristic", "condition": "heuristic", "level": level.name,
                     "episode": 0, **result})
    env.close()
    if model_paths:
        from stable_baselines3 import PPO  # imported here so --check works without it
        for path in model_paths:
            model = PPO.load(path, device="cpu")
            label = path.parent.name if path.name == "policy.zip" else path.stem
            model_env = env_for_model(model)
            if model.observation_space != model_env.observation_space:
                raise ValueError(f"{path}: checkpoint observations do not match the environment")
            for level in HAND_LEVELS:
                result = run_episode(model_env, ppo_policy(model), level, RANDOM_SEED)
                rows.append({"policy": label, "condition": condition_name(label),
                             "level": level.name, "episode": 0, **result})
            model_env.close()
    return rows


def print_table(rows):
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    width = max(len(level.name) for level in HAND_LEVELS)
    print("Completions / attempts, and mean progress, per hand-designed level")
    print(f"{'level':<{width}} | " + " | ".join(f"{c:^17}" for c in conditions))
    for level in HAND_LEVELS:
        cells = []
        for condition in conditions:
            group = [r for r in rows if r["condition"] == condition and r["level"] == level.name]
            cells.append(f"{sum(r['success'] for r in group):>3}/{len(group):<3} {mean(r['progress'] for r in group):>6.1%}")
        print(f"{level.name:<{width}} | " + " | ".join(f"{c:^17}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify layouts and exit")
    parser.add_argument("--models", type=Path, nargs="*", default=[], help="PPO checkpoints to evaluate")
    parser.add_argument("--output", type=Path, help="CSV file for per-episode results")
    args = parser.parse_args()
    problems = check_levels()
    if problems:
        parser.exit(1, "Layout problems:\n  " + "\n  ".join(problems) + "\n")
    print(f"{len(HAND_LEVELS)} hand-designed layouts are completable and distinct from all generated levels.")
    if args.check:
        for level in HAND_LEVELS:
            print(f"  {level.name:<18} {level.purpose}")
        return
    missing = [path for path in args.models if not path.is_file()]
    if missing:
        parser.error(f"checkpoint not found: {missing[0]}")
    rows = evaluate_all(args.models)
    print_table(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()