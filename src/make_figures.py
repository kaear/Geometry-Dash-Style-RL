"""Build the report and slide figures from saved results. Run from the repo root: python src/make_figures.py"""
import csv, shutil
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures"
OUT.mkdir(exist_ok=True)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------- Figure 1: held-out hard test results ----------
rows = list(csv.DictReader(open(REPO / "results/final-study/hard-test-per-run.csv")))
order = [("direct", "sparse", "Direct +\nsparse"), ("direct", "shaped", "Direct +\nshaped"),
         ("curriculum", "sparse", "Curriculum +\nsparse"), ("curriculum", "shaped", "Curriculum +\nshaped"),
         ("random", "", "Random"), ("heuristic", "", "Jump\nheuristic")]
fig, ax = plt.subplots(figsize=(10, 5.6))
for i, (s, r, label) in enumerate(order):
    runs = [x for x in rows if x["strategy"] == s and x["reward_mode"] == r]
    prog = [float(x["mean_progress"]) * 100 for x in runs]
    comp = sum(int(x["completions"]) for x in runs)
    eps = sum(int(x["episodes"]) for x in runs)
    mean = sum(prog) / len(prog)
    color = BLUE if s in ("direct", "curriculum") else GRAY
    ax.bar(i, mean, width=0.6, color=color, zorder=2)
    if len(prog) > 1:
        ax.scatter([i] * len(prog), prog, s=46, color="white", edgecolor=TEXT, linewidth=1.2, zorder=3)
    ax.text(i, mean + 2.5 if len(prog) == 1 else max(prog) + 2.5, f"{mean:.1f}%", ha="center", fontsize=13, fontweight="bold")
    order[i] = (s, r, f"{label}\n{comp}/{eps} finished")
ax.set_xticks(range(len(order)), [o[2] for o in order])
ax.tick_params(axis="x", length=0, pad=6)
ax.set_ylim(0, 60); ax.set_ylabel("Mean progress through level (%)")
ax.yaxis.grid(True, color=GRID, zorder=0); ax.spines["bottom"].set_color(GRAY)
ax.set_title("Held-out hard test levels: mean progress and finishes", loc="left", fontsize=15, fontweight="bold")
fig.text(0.01, 0.01, "32 unseen hard layouts. PPO: 3 seeds × 512k steps each (dots = individual seeds). "
         "Curriculum + shaped low seed (46) regressed late in training.", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "01_heldout_test_results.png", dpi=200); plt.close(fig)

# ---------- Figure 2: follow-up pilots, change vs their own control ----------
# (label, treatment progress, control progress, treatment finishes, control finishes) on fresh layouts, /96
pilots = [
    ("Train from mid-level checkpoints", 16.8, 40.6, 0, 4),
    ("Full-screen observation (52 features)", 25.7, 44.3, 0, 3),
    ("DQN instead of PPO", 22.5, 40.8, 0, 5),
    ("Distance measured in steps", 34.6, 47.1, 0, 10),
    ("Fixed curriculum schedule", 45.6, 45.9, 3, 3),
    ("Late-timing demonstrations", 43.9, 43.9, 5, 6),
    ("Four-spike lookahead", 44.5, 44.4, 3, 3),
    ("Recovery demonstrations (DAgger-style)", 36.8, 36.3, 3, 3),
    ("Early-jump penalty", 42.0, 41.1, 2, 2),
    ("Spike-clearance reward", 44.7, 42.9, 7, 4),
    ("Course-length curriculum", 42.8, 40.7, 5, 2),
    ("Solver imitation warm start", 43.2, 38.6, 0, 0),
]
fig, ax = plt.subplots(figsize=(11, 6.4))
for i, (label, t, c, ft, fc) in enumerate(pilots):
    d = t - c
    color = BLUE if d > 1 else ORANGE if d < -1 else GRAY
    ax.barh(i, d, height=0.62, color=color, zorder=2)
    ax.text(d + (0.6 if d >= 0 else -0.6), i, f"{d:+.1f}", va="center", ha="left" if d >= 0 else "right", fontsize=11)
    ax.text(16.5, i, f"{ft} vs {fc}", va="center", ha="right", fontsize=11, color=TEXT2)
ax.text(16.5, len(pilots) - 0.45, "Finishes /96\n(new vs control)", ha="right", va="bottom", fontsize=10, color=TEXT2)
ax.set_yticks(range(len(pilots)), [p[0] for p in pilots]); ax.tick_params(axis="y", length=0)
ax.axvline(0, color=TEXT2, linewidth=1, zorder=3)
ax.set_xlim(-28, 17); ax.set_ylim(-0.6, len(pilots) + 0.9)
ax.xaxis.grid(True, color=GRID, zorder=0)
ax.set_xlabel("Change in mean progress on fresh hard layouts (percentage points)")
ax.set_title("Follow-up pilots vs. their matched controls", loc="left", fontsize=15, fontweight="bold")
fig.text(0.01, 0.01, "Each pilot: 3 seeds (44–46), 32 newly generated hard layouts, its own matched control. "
         "Differences within ±1 pt shown gray.", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "02_followup_pilots.png", dpi=200); plt.close(fig)

# ---------- Figure 3: hand-designed levels ----------
hand = list(csv.DictReader(open(REPO / "results/hand-levels.csv")))
levels = ["single-spike", "wide-spacing", "early-spike", "double-pair", "two-in-one-jump",
          "gap-then-cluster", "tight-2.4", "spacing-3.0", "dense-2.4-long"]
conds = [("direct-sparse", "Direct\nsparse"), ("direct-shaped", "Direct\nshaped"),
         ("curriculum-sparse", "Curric.\nsparse"), ("curriculum-shaped", "Curric.\nshaped"),
         ("heuristic", "Heuristic"), ("random", "Random")]
agg = defaultdict(lambda: [0, 0])
for r in hand:
    a = agg[(r["condition"], r["level"])]; a[0] += r["success"] == "True"; a[1] += 1
cmap = LinearSegmentedColormap.from_list("seq", ["#f2f6fc", "#9ec5f2", "#257de0", "#0d3f80"])
fig, ax = plt.subplots(figsize=(9.5, 6.2))
for yi, lv in enumerate(levels):
    for xi, (c, _) in enumerate(conds):
        s, n = agg[(c, lv)]; rate = s / n
        ax.add_patch(plt.Rectangle((xi + 0.03, yi + 0.03), 0.94, 0.94, color=cmap(rate), zorder=2))
        ax.text(xi + 0.5, yi + 0.5, f"{s}/{n}", ha="center", va="center", fontsize=12,
                color="white" if rate > 0.55 else TEXT)
ax.set_xlim(0, len(conds)); ax.set_ylim(len(levels), 0)
ax.set_xticks([i + 0.5 for i in range(len(conds))], [c[1] for c in conds]); ax.xaxis.tick_top()
ax.set_yticks([i + 0.5 for i in range(len(levels))], levels)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Hand-designed probe levels: finishes / attempts", loc="left", fontsize=15, fontweight="bold", pad=48)
fig.text(0.01, 0.01, "PPO: one deterministic attempt per seed (3 seeds per condition). Random: 50 sampled attempts. "
         "Levels never used for training.", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "03_hand_levels.png", dpi=200); plt.close(fig)

shutil.copy(REPO / "results/final-study/hard-validation.png", OUT / "04_learning_curves.png")
print("wrote", sorted(p.name for p in OUT.iterdir()))
