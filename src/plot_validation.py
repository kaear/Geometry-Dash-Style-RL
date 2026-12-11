"""Plot hard-validation learning curves from training logs."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def load_runs(paths):
    conditions = {}
    for path in paths:
        with path.open(newline="") as file:
            rows = [
                row for row in csv.DictReader(file)
                if row["validation_difficulty"] == "hard"
            ]
        if not rows:
            raise ValueError(f"{path}: no hard-validation rows")
        first = rows[0]
        identity = (first["strategy"], first["reward_mode"], first["seed"])
        if any((row["strategy"], row["reward_mode"], row["seed"]) != identity for row in rows):
            raise ValueError(f"{path}: expected one training run per CSV file")
        strategy, reward_mode, seed = identity
        by_seed = conditions.setdefault((strategy, reward_mode), {})
        if seed in by_seed:
            raise ValueError(f"{path}: duplicate seed {seed} for {strategy} + {reward_mode}")
        steps = [int(row["timesteps"]) for row in rows]
        if steps != sorted(set(steps)):
            raise ValueError(f"{path}: steps must be unique and increasing")
        by_seed[seed] = rows
    return conditions


def plot_metric(axis, steps, runs, metric, label, linestyle, color):
    samples = list(zip(*([float(row[metric]) for row in run] for run in runs)))
    averages = [mean(values) for values in samples]
    axis.plot(steps, averages, label=label, linestyle=linestyle, color=color)
    if len(runs) > 1:
        deviations = [stdev(values) for values in samples]
        axis.fill_between(
            steps,
            [max(0, avg - dev) for avg, dev in zip(averages, deviations)],
            [min(1, avg + dev) for avg, dev in zip(averages, deviations)],
            color=color,
            alpha=0.14,
        )
    return averages[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        conditions = load_runs(args.logs)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    schedules = {
        tuple(int(row["timesteps"]) for row in run)
        for by_seed in conditions.values()
        for run in by_seed.values()
    }
    if len(schedules) != 1:
        parser.error("logs must have matching validation steps and final budgets")
    steps = schedules.pop()

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    metrics = (("completion_rate", "Levels completed"), ("mean_progress", "Mean progress"))
    for (strategy, reward_mode), by_seed in sorted(conditions.items()):
        runs = list(by_seed.values())
        seed_label = "1 seed" if len(runs) == 1 else f"{len(runs)} seeds"
        name = {"direct": "Direct PPO", "direct + DQN": "Direct DQN"}.get(strategy, strategy.title())
        label = f"{name} + {reward_mode} ({seed_label})"
        linestyle = "--" if reward_mode == "shaped" else "-"
        color = "#196b8b" if strategy == "curriculum" else "#b34d37"
        if strategy.endswith(" + imitation"):
            color = "#28714a" if strategy.startswith("direct") else "#6953a0"
        elif strategy.endswith(" + recovery"):
            color = "#196b8b"
        elif strategy == "direct + DQN":
            color = "#6953a0"
        elif strategy.endswith(" + checkpoint starts"):
            color = "#28714a"
        elif strategy.endswith(" + early jump penalty"):
            color = "#196b8b" if " + checkpoint starts" in strategy else "#6953a0"
        elif strategy.endswith(" + late timing"):
            color = "#6953a0"
        elif strategy.endswith(" + length curriculum"):
            color = "#28714a"
        finals = []
        for axis, (metric, title) in zip(axes, metrics):
            finals.append(plot_metric(axis, steps, runs, metric, label, linestyle, color))
            axis.set(xlabel="Training environment steps", ylabel=title, ylim=(-0.025, 1))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(axis="y", alpha=0.25)
        print(f"{label} | final completion {finals[0]:.1%} | final progress {finals[1]:.1%}")

    figure.suptitle("Learning curves on hard validation levels")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
