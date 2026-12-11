""" Compares shaped and sparse reward for each training strategy, paired by training seed, using either the
per-run results file written by run_experiment.py or the validation logs in a study folder.
"""
import argparse
import csv
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

CONDITIONS = tuple(product(("direct", "curriculum"), ("sparse", "shaped")))
RUN_NAME = re.compile(r"^(direct|curriculum)-(sparse|shaped)-(\d+)$")
HUE = {"direct": "#257de0", "curriculum": "#f47230"}


def name(condition):
    return f"{condition[0]} + {condition[1]}"


def mean_sd(values):
    values = [v for v in values if v == v]
    if not values:
        return float("nan"), float("nan")
    return mean(values), (stdev(values) if len(values) > 1 else float("nan"))


def pm(values):
    m, s = mean_sd(values)
    if m != m:
        return "-"
    return f"{m:.1%} ± {s:.1%}" if s == s else f"{m:.1%}"


def write_csv(path, rows):
    if not path or not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def summary_row(strategy, reward, seed, episodes, completions, mean_progress):
    failures = episodes - completions
    # A completed attempt always ends at progress 1.0, so the average progress of the *failed* attempts
    fail_progress = (mean_progress * episodes - completions) / failures if failures else float("nan")
    return {"strategy": strategy, "reward": reward, "seed": seed, "episodes": episodes,
            "completions": completions, "completion_rate": completions / episodes,
            "mean_progress": mean_progress, "fail_progress": fail_progress}


def rows_from_csv(path):
    rows = []
    with Path(path).open(newline="") as file:
        for row in csv.DictReader(file):
            if row["strategy"] in ("direct", "curriculum") and row["reward_mode"] in ("sparse", "shaped"):
                rows.append(summary_row(row["strategy"], row["reward_mode"], int(row["training_seed"]),
                                        int(row["episodes"]), int(row["completions"]), float(row["mean_progress"])))
    return rows


def rows_from_logs(study_dir):
    root = Path(study_dir)
    if not root.is_dir():
        raise SystemExit(f"study folder not found: {root}")
    rows = []
    for path in sorted(root.iterdir()):
        match = RUN_NAME.match(path.name)
        if not (match and path.is_dir()):
            continue
        log = path / "policy.validation.csv"
        if not log.is_file():
            raise SystemExit(f"missing validation log: {log}")
        with log.open(newline="") as file:
            hard = [row for row in csv.DictReader(file) if row["validation_difficulty"] == "hard"]
        if not hard:
            raise SystemExit(f"{log}: no hard-validation rows")
        final = hard[-1]
        rows.append(summary_row(match.group(1), match.group(2), int(match.group(3)), int(final["episodes"]),
                                int(final["completions"]), float(final["mean_progress"])))
    if not rows:
        raise SystemExit(f"no run folders such as direct-sparse-44 found in {root}")
    return rows


def by_condition(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["strategy"], row["reward"])].append(row)
    return groups


def dot_plot(path, rows, panels, title):
    """One dot per training seed, a bar at the mean. Filled = shaped reward, hollow = sparse reward."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.6), layout="constrained")
    axes = [axes] if len(panels) == 1 else list(axes)
    groups = by_condition(rows)
    for axis, (key, label) in zip(axes, panels):
        top = 0.0
        for i, condition in enumerate(CONDITIONS):
            values = [r[key] for r in groups.get(condition, []) if r[key] == r[key]]
            if not values:
                continue
            color, hollow = HUE[condition[0]], condition[1] == "sparse"
            spread = [(j - (len(values) - 1) / 2) * 0.09 for j in range(len(values))]
            axis.scatter([i + s for s in spread], values, s=64, zorder=3, linewidths=1.8,
                         facecolors="white" if hollow else color, edgecolors=color)
            axis.hlines(mean(values), i - 0.3, i + 0.3, color=color, linewidth=2, zorder=2)
            axis.annotate(f"{mean(values):.1%}", (i + 0.34, mean(values)), va="center", fontsize=9)
            top = max(top, max(values))
        axis.set_xticks(range(len(CONDITIONS)))
        axis.set_xticklabels([f"{c[0].capitalize()}\n{c[1]}" for c in CONDITIONS], fontsize=9)
        axis.set_xlim(-0.6, len(CONDITIONS) - 0.1)
        axis.set_ylim(0, max(top * 1.25, 0.05))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_title(label, fontsize=11, loc="left")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#555555", markerfacecolor="#555555", label="shaped reward"),
        Line2D([], [], marker="o", linestyle="", color="#555555", markerfacecolor="white", label="sparse reward"),
        Line2D([], [], marker="s", linestyle="", color=HUE["direct"], label="direct training"),
        Line2D([], [], marker="s", linestyle="", color=HUE["curriculum"], label="curriculum training"),
        Line2D([], [], color="#555555", linewidth=2, label="mean of seeds"),
    ]
    figure.suptitle(title, fontsize=12)
    figure.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--study-dir", type=Path, help="study folder; uses final-checkpoint hard-validation results")
    source.add_argument("--per-run", type=Path, help="a per-run results file such as hard-test-per-run.csv")
    parser.add_argument("--output", type=Path, help="CSV file for the underlying numbers")
    parser.add_argument("--plot", type=Path, help="PNG file for a figure")
    args = parser.parse_args()

    if args.per_run:
        rows, source_text = rows_from_csv(args.per_run), f"{args.per_run}"
    else:
        rows, source_text = rows_from_logs(args.study_dir), f"final-checkpoint hard-validation results in {args.study_dir}"
    if not rows:
        raise SystemExit("no sparse/shaped runs found")
    groups = by_condition(rows)
    print(f"Shaping vs. survival. Source: {source_text}\n")
    print(f"{'condition':<22}{'runs':>5}  {'completed':>11}  {'completion rate':>18}  {'mean progress':>18}  {'progress when failing':>22}")
    for condition in CONDITIONS:
        group = groups.get(condition, [])
        if not group:
            continue
        done, total = sum(r["completions"] for r in group), sum(r["episodes"] for r in group)
        print(f"{name(condition):<22}{len(group):>5}  {f'{done}/{total}':>11}  "
              f"{pm(r['completion_rate'] for r in group):>18}  {pm(r['mean_progress'] for r in group):>18}  "
              f"{pm(r['fail_progress'] for r in group):>22}")

    metrics = (("completion_rate", "completion rate"), ("mean_progress", "mean progress"),
               ("fail_progress", "progress when failing"))
    print("\nShaped minus sparse, paired by training seed (percentage points)")
    print(f"{'training':<11}{'metric':<24}{'per-seed differences':<30}{'mean':>8}  {'shaped higher':>14}")
    for strategy in ("direct", "curriculum"):
        sparse = {r["seed"]: r for r in groups.get((strategy, "sparse"), [])}
        shaped = {r["seed"]: r for r in groups.get((strategy, "shaped"), [])}
        seeds = sorted(set(sparse) & set(shaped))
        for key, label in metrics:
            diffs = [100 * (shaped[s][key] - sparse[s][key]) for s in seeds
                     if shaped[s][key] == shaped[s][key] and sparse[s][key] == sparse[s][key]]
            if not diffs:
                continue
            higher = sum(d > 0 for d in diffs)
            text = " ".join(f"{d:+.1f}" for d in diffs)
            print(f"{strategy:<11}{label:<24}{text:<30}{mean(diffs):>+8.1f}  {f'{higher} of {len(diffs)} seeds':>14}")

    write_csv(args.output, rows)
    if args.plot:
        dot_plot(args.plot, rows, (("completion_rate", "Levels completed"), ("mean_progress", "Mean progress"),
                                   ("fail_progress", "Progress when failing")),
                 "Shaped vs. sparse reward: one dot per training seed")


if __name__ == "__main__":
    main()