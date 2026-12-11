# Curriculum Learning and Reward Shaping in a Geometry Dash-Style Game

CS 175 final project (team 34): Leo Siu and Kay Ear. We train PPO agents in our own Geometry Dash-style Gymnasium simulator and test whether an easy-to-hard curriculum and a per-step progress bonus help them clear unseen hard levels.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute project.ipynb   # or open it in Jupyter; runs in about 10 s
```

Run every script from this folder, for example `python src/evaluate_policy.py --mode ppo --difficulty hard --split test --model models/final-study/direct-shaped-44.zip`.

## Files

| File | Description |
| --- | --- |
| `README.md` | This file: project summary and a one-line description of each file. |
| `project.ipynb` | Demo notebook: loads the level data and the 12 trained policies, reproduces the main results table, and plots example runs. |
| `project.html` | The notebook exported to HTML with all cell outputs. |
| `requirements.txt` | Python packages needed to run the notebook and the scripts. |
| `data/level_splits.json` | All 240 solver-verified level layouts (train/validation/test × easy/medium/hard) used in the study. |
| `models/final-study/*.zip` | The 12 final PPO policies of the 2×2 study, named `<curriculum or direct>-<sparse or shaped>-<seed>.zip`. |
| `models/ppo_fixed_level_v2.zip` | Early PPO policy trained on the single introductory level; the default model for `evaluate_policy.py` and `view_game.py`. |
| `results/final-study/experiment.json` | Settings of the main study (training steps, validation interval, seeds). |
| `results/final-study/hard-test-per-run.csv` | Held-out hard-test results for each of the 12 runs and the two baselines. |
| `results/final-study/hard-test-summary.csv` | The same results averaged per condition. |
| `results/final-study/hard-validation.png` | Learning curves (hard-validation completion and progress) for the four conditions. |
| `results/hand-levels.csv` | Per-attempt results on the nine hand-designed probe levels. |
| `results/shaping.csv` | Shaped-vs-sparse comparison for each strategy and seed on the hard test split (from `analyze_shaping.py`). |
| `results/shaping.png` | Plot of the shaped-vs-sparse differences per seed. |
| `docs/EXPERIMENT_LOG.md` | Detailed development log: commands and results for the main study and every follow-up pilot. |
| `src/geometry_env.py` | The Gymnasium simulator: physics, collisions, observations and the sparse, shaped and clearance reward modes. |
| `src/levels.py` | Seeded level generator, breadth-first-search feasibility solver and train/validation/test splits. |
| `src/hand_levels.py` | Nine hand-designed probe levels and the script that scores agents on them. |
| `src/train_ppo.py` | Trains PPO (direct or curriculum, any reward mode) with all follow-up options. |
| `src/train_dqn.py` | Trains DQN for the follow-up comparison. |
| `src/training_validation.py` | Training callback: periodic validation, curriculum advancement and best-checkpoint saving. |
| `src/imitation.py` | Warm-starts PPO from solver demonstrations, with DAgger-style recovery and late-timing labels. |
| `src/timing_agent.py` | Non-learning physics timing controller that plans jumps from the 7-number observation. |
| `src/smoke_test.py` | Gymnasium API check plus the random and distance-heuristic baselines. |
| `src/evaluate_policy.py` | Scores a random, heuristic, timing, PPO or DQN agent on the fixed level or any split. |
| `src/run_experiment.py` | Runs the 12-run 2×2 study and evaluates its final checkpoints on held-out levels. |
| `src/analyze_shaping.py` | Compares each shaped-reward run with its sparse partner at the same seed and plots the differences. |
| `src/plot_validation.py` | Plots hard-validation learning curves from training logs. |
| `src/view_game.py` | Pygame viewer for manual play or watching any agent. |
| `src/make_figures.py` | Builds the report and presentation figures from the saved results (writes `figures/`). |
| `src/render_demo.py` | Renders a gameplay demo video of trained agents without a screen (needs ffmpeg; writes `demo/`). |

## Notes

- Training outputs (`runs/`, other `models/`) are not included; `python src/run_experiment.py train --output-dir runs/final-study` retrains the main study (about 6.1M steps in total).
- The simulator is original code inspired by Geometry Dash; it does not use code, art or levels from the game or from any clone.
