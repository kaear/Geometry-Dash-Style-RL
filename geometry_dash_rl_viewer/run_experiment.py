"""Run the matched PPO study and evaluate its final checkpoints in a separate phase."""
import argparse
import csv
import json
import os
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

from stable_baselines3 import PPO

from evaluate_policy import evaluate
from geometry_env import GeometryDashEnv
from levels import Level, build_manifest
from smoke_test import heuristic_action
from train_ppo import ROLLOUT_STEPS

HERE = Path(__file__).resolve().parent
CONDITIONS = tuple(product(("direct", "curriculum"), ("sparse", "shaped")))
BASELINE_SEED = 1000


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_paths(directory, config):
    for strategy, reward_mode in CONDITIONS:
        for seed in config["seeds"]:
            yield strategy, reward_mode, seed, directory / f"{strategy}-{reward_mode}-{seed}"


def verify_validation(path, config, strategy, reward_mode, seed):
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["validation_difficulty"] == "hard"]
    expected = list(range(config["eval_every"], config["timesteps"], config["eval_every"]))
    expected.append(config["timesteps"])
    if [int(row["timesteps"]) for row in rows] != expected or any(
        (row["strategy"], row["reward_mode"], int(row["seed"])) != (strategy, reward_mode, seed)
        for row in rows
    ):
        raise ValueError(f"{path}: validation schedule or run metadata does not match the study")
    return rows


def train(directory, config):
    config_path = directory / "experiment.json"
    manifest_path = directory / "level_splits.json"
    manifest = build_manifest()
    directory.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("This directory contains a different experiment. Use another --output-dir.")
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Generated layouts differ from the saved experiment splits.")
    else:
        if any(directory.iterdir()):
            raise ValueError("Use an empty --output-dir for a new experiment.")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    logs = []
    for strategy, reward_mode, seed, path in run_paths(directory, config):
        if path.exists():
            if not (path / "policy.zip").is_file():
                raise ValueError(f"{path}: missing checkpoint")
            verify_validation(path / "policy.validation.csv", config, strategy, reward_mode, seed)
            print(f"Skipping completed training run {path.name}", flush=True)
        else:
            strategy_args = ["--curriculum"] if strategy == "curriculum" else ["--difficulty", "hard"]
            print(f"Training {path.name}", flush=True)
            with TemporaryDirectory(dir=directory) as temporary:
                staging = Path(temporary) / path.name
                staging.mkdir()
                command = [
                    sys.executable, str(HERE / "train_ppo.py"), *strategy_args,
                    "--reward-mode", reward_mode, "--seed", str(seed),
                    "--timesteps", str(config["timesteps"]), "--eval-every", str(config["eval_every"]),
                    "--output", str(staging / "policy.zip"),
                ]
                environment = {**os.environ, "OMP_NUM_THREADS": "1"}
                try:
                    with (staging / "training.log").open("w") as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, check=True)
                except subprocess.CalledProcessError as error:
                    raise ValueError((staging / "training.log").read_text()[-3000:]) from error
                verify_validation(staging / "policy.validation.csv", config, strategy, reward_mode, seed)
                staging.rename(path)
        logs.append(str(path / "policy.validation.csv"))

    subprocess.run(
        [sys.executable, str(HERE / "plot_validation.py"), "--output",
         str(directory / "hard-validation.png"), *logs],
        check=True,
    )


def evaluate_study(directory, split):
    config = json.loads((directory / "experiment.json").read_text())
    manifest = json.loads((directory / "level_splits.json").read_text())
    levels = [
        Level("hard", row["seed"], tuple(tuple(obstacle) for obstacle in row["obstacles"]))
        for row in manifest[split]["hard"]
    ]
    runs = list(run_paths(directory, config))
    validation_logs = {}
    for strategy, reward_mode, seed, path in runs:
        validation_logs[path] = verify_validation(
            path / "policy.validation.csv", config, strategy, reward_mode, seed
        )
        if not (path / "policy.zip").is_file():
            raise ValueError(f"{path}: missing checkpoint")

    env = GeometryDashEnv()  # Score all policies with the same sparse evaluation reward.
    env.action_space.seed(BASELINE_SEED)
    rows = []
    for strategy, policy in (("random", lambda _: env.action_space.sample()),
                             ("heuristic", heuristic_action)):
        rows.append({"strategy": strategy, "reward_mode": "", "training_seed": "",
                     "final_difficulty": "", "medium_at_step": "", "hard_at_step": "",
                     **evaluate(env, policy, levels, seed=BASELINE_SEED)})
    for strategy, reward_mode, seed, path in runs:
        model = PPO.load(path / "policy.zip", device="cpu")
        if model.num_timesteps != config["timesteps"] or model.seed != seed:
            raise ValueError(f"{path}: checkpoint budget or seed does not match the study")
        if (model.observation_space != env.observation_space
                or getattr(model, "distance_mode", "normalized") != env.distance_mode):
            raise ValueError(f"{path}: checkpoint observations do not match the study environment")

        def policy(observation):
            action, _ = model.predict(observation, deterministic=True)
            return int(action)

        validation = validation_logs[path]
        advances = {row["next_difficulty"]: int(row["timesteps"]) for row in validation
                    if row["training_difficulty"] != row["next_difficulty"]}
        rows.append({"strategy": strategy, "reward_mode": reward_mode, "training_seed": seed,
                     "final_difficulty": validation[-1]["training_difficulty"],
                     "medium_at_step": advances.get("medium", ""),
                     "hard_at_step": 0 if strategy == "direct" else advances.get("hard", ""),
                     **evaluate(env, policy, levels, seed=BASELINE_SEED)})
    env.close()
    summary = []
    for strategy, reward_mode in (*CONDITIONS, ("random", ""), ("heuristic", "")):
        group = [row for row in rows if (row["strategy"], row["reward_mode"]) == (strategy, reward_mode)]
        result = {"strategy": strategy, "reward_mode": reward_mode, "runs": len(group),
                  "levels_per_run": len(levels)}
        for metric in ("completion_rate", "mean_progress"):
            values = [row[metric] for row in group]
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_std"] = stdev(values) if len(values) > 1 else ""
        summary.append(result)
        label = f"{strategy} + {reward_mode}" if reward_mode else strategy
        print(f"{label}: {result['completion_rate_mean']:.1%} completion, "
              f"{result['mean_progress_mean']:.1%} mean progress")
    write_csv(directory / f"hard-{split}-per-run.csv", rows)
    write_csv(directory / f"hard-{split}-summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    training = phases.add_parser("train")
    training.add_argument("--output-dir", required=True, type=Path)
    training.add_argument("--timesteps", type=int, default=512_000)
    training.add_argument("--eval-every", type=int, default=10_240)
    training.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    evaluation = phases.add_parser("evaluate")
    evaluation.add_argument("--output-dir", required=True, type=Path)
    evaluation.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    try:
        if args.phase == "evaluate":
            evaluate_study(directory, args.split)
        else:
            if any(value <= 0 or value % ROLLOUT_STEPS for value in (args.timesteps, args.eval_every)):
                parser.error(f"step counts must be positive multiples of {ROLLOUT_STEPS}")
            if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
                parser.error("training seeds must be unique and nonnegative")
            config = {"timesteps": args.timesteps, "eval_every": args.eval_every, "seeds": args.seeds}
            train(directory, config)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
