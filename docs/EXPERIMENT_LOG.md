# Geometry Dash RL: experiment log

> Detailed development and experiment notes. All commands run from the repository root (scripts are in `src/`). See the top-level `README.md` for the file list.

A simplified **Geometry Dash-inspired game environment** for a CS 175 reinforcement learning project. The goal is to investigate how **curriculum learning** and **reward shaping** affect an agent's ability to learn jump timing and complete unseen levels.

**Current status:** The final 12-run PPO study and held-out evaluation are complete. PPO agents generally reached farther than both baselines, but hard-level completions were rare across all four conditions.

## Features implemented

- **Custom Gymnasium environment** (`geometry_env.py`) with automatic forward movement, gravity, jumping, landing, spike collision, and level completion
- **Two discrete actions:** `0` = wait and `1` = jump when grounded
- **Seven-dimensional observation vector:** player height, vertical velocity, grounded indicator, and distance and height for each of the next two obstacles
- **Fixed introductory level** containing three spikes; episodes terminate on collision or completion, or truncate at a step limit
- **Seeded easy, medium, and hard levels** with feasibility checks and separate train, validation, and test splits
- **Three reward modes:** sparse terminal rewards (`+1` for completion, `-1` for collision), forward-progress shaping (`shaped`), and spike-clearance shaping (`clearance`). The default shaping budget is 0.01 per level.
- **Random and heuristic baselines** and a Gymnasium API check (`smoke_test.py`)
- **Initial PPO training** using Stable-Baselines3 (`train_ppo.py`)
- **Pygame viewer** for manual play or watching random, heuristic, and PPO agents (`view_game.py`)

The environment is a lightweight **original Python simulator**, not a port of the original Geometry Dash game or a direct adaptation of a JavaScript clone. Its physics and collision detection are intentionally simplified.

## Project files

| File | Purpose |
| --- | --- |
| `geometry_env.py` | Game simulation, observations, actions, rewards, and Gymnasium API |
| `smoke_test.py` | API validation and 20-episode random/heuristic baseline tests |
| `levels.py` | Generate layouts, find feasible action sequences, and export split membership and obstacle coordinates |
| `train_ppo.py` | Train PPO on the fixed level, one difficulty, or the curriculum and save a checkpoint |
| `train_dqn.py` | Train DQN at one difficulty and select a checkpoint by hard validation |
| `timing_agent.py` | Plan jumps from the two upcoming spikes and the simulator physics |
| `imitation.py` | Pretrain PPO's action policy on solver demonstrations from training layouts |
| `training_validation.py` | Record validation results and advance the curriculum |
| `plot_validation.py` | Plot hard validation completion and progress by training strategy and reward mode |
| `run_experiment.py` | Run the matched PPO study and evaluate its final checkpoints |
| `evaluate_policy.py` | Report completion, collisions, progress, and return for random, heuristic, or PPO play on the fixed level or a generated split |
| `view_game.py` | Pygame viewer with manual, random, heuristic, and PPO modes |
| `hand_levels.py` | Nine hand-designed test layouts for specific failure modes, checked for feasibility |
| `analyze_shaping.py` | Compare each shaped-reward run with its sparse partner at the same seed and plot the differences |
| `requirements.txt` | Python dependencies |

## Installation

Python 3.10+ is recommended, provided compatible dependency wheels are available for your platform.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

## Run the project

### Check the environment and baseline agents

```bash
python src/smoke_test.py
```

This validates the Gymnasium interface and runs 20 episodes each with random and heuristic actions.

### Play manually

```bash
python src/view_game.py --mode manual
```

Press **Space** or **Up Arrow** to jump. Other controls: **R** to restart, **P** to pause/resume, and **Esc** to close.

### Watch baseline agents

```bash
python src/view_game.py --mode random
python src/view_game.py --mode heuristic
```

### Train PPO

```bash
python src/train_ppo.py
```

The training script defaults to seed 42 and requests 50,000 environment steps. PPO collects full rollouts, so this run collects 51,200 steps. Training uses **sparse rewards** on the fixed level and saves the seven-feature policy to `models/ppo_fixed_level_v2.zip`. Use `--timesteps`, `--seed`, and `--output` to configure the run.

### Evaluate on the fixed level

```bash
python src/evaluate_policy.py --mode random
python src/evaluate_policy.py --mode heuristic
python src/evaluate_policy.py --mode ppo
```

The random baseline defaults to 20 attempts with a seeded action sampler. The heuristic and PPO default to one attempt because their actions and the fixed layout are deterministic. Use `--stochastic` to sample PPO actions over 20 attempts by default. The evaluator also accepts `--episodes`, `--seed`, `--reward-mode`, and `--model`.

### Watch the PPO agent

```bash
python src/view_game.py --mode ppo
```

To slow playback, add `--fps 20`. The viewer uses the same simulator as training. Train the current checkpoint locally before running PPO mode.

## Initial tests

Headless evaluation on the fixed level with sparse rewards:

| Agent | Episodes completed | Average progress |
| --- | ---: | ---: |
| Random (action seed 1000) | 2 / 20 (10%) | 69.4% |
| Heuristic | 1 / 1 (100%) | 100.0% |
| PPO, deterministic (51,200 steps) | 0 / 1 (0%) | 51.0% |
| PPO, sampled (51,200 steps) | 4 / 20 (20%) | 62.9% |
| PPO, deterministic (151,552 steps) | 0 / 1 (0%) | 51.0% |
| PPO, sampled (151,552 steps) | 5 / 20 (25%) | 72.7% |

Both PPO runs used training seed 42. The deterministic policies collided at the second spike. The longer run used `python src/train_ppo.py --timesteps 150000 --output models/ppo_fixed_level_150k.zip`. Sampled evaluations used action seed 1000. These runs check behavior on the training layout. Generalization requires the planned held-out levels.

## Generated levels

Easy levels use widely spaced single spikes. Medium and hard levels mix single spikes with adjacent pairs, and hard levels use tighter spacing. Each spike in a pair occupies its own observation slot when it is among the next two obstacles, so the seven-feature observation and existing checkpoints still work. A search over legal jump and wait actions uses the same physics as the environment to reject layouts that cannot be completed.

Seed ranges apply separately to each difficulty. Training samples from only the requested difficulty's training split, with the training seed controlling the sequence of layouts. Evaluation runs one episode per layout in the selected split.

| Split | Level seeds | Levels per difficulty |
| --- | --- | ---: |
| Train | 1000–1031 | 32 |
| Validation | 2000–2015 | 16 |
| Test | 3000–3031 | 32 |

```bash
python src/levels.py level_splits.json
python src/view_game.py --mode manual --difficulty hard --level-seed 1000
python src/train_ppo.py --difficulty hard --output models/ppo_hard_sparse.zip
python src/evaluate_policy.py --mode ppo --difficulty hard --split validation --model models/ppo_hard_sparse.zip
```

The export checks that all 240 layouts are distinct and records the actual obstacles. Archive the export with the experiment results. Use validation for development and reserve the test split for the final comparison. For the shaped-reward direct baseline, run training with `--reward-mode shaped` and a different output path.

## Curriculum training

1. Run a short curriculum smoke check.

   ```bash
   python src/train_ppo.py --curriculum --timesteps 4096 --eval-every 2048 --output models/curriculum_smoke.zip
   ```

2. Open `models/curriculum_smoke.validation.csv`. At each check, PPO plays the current difficulty's 16 validation layouts with deterministic actions. A score of at least 13/16 moves training from easy to medium or medium to hard. The new difficulty starts at the next episode reset, and the PPO policy and optimizer carry over. If the agent stays below the threshold, it continues at the same difficulty until the budget is exhausted.
3. Compare a curriculum run with a direct hard run using the same seed, budget, and validation interval. Repeat with `--reward-mode shaped` and new output paths for the other two conditions.

   ```bash
   python src/train_ppo.py --curriculum --timesteps 51200 --seed 42 --output models/curriculum_sparse_42.zip
   python src/train_ppo.py --difficulty hard --timesteps 51200 --seed 42 --output models/direct_sparse_42.zip
   ```

Both modes log hard validation results for a common learning curve. For curriculum advancement, only the current difficulty's results count. Each CSV includes the training and validation difficulties, the difficulty selected for future resets, completions, collisions, mean progress, mean return, and actual training steps. The default interval is 10,240 steps, and an evaluation always runs after the final PPO update. PPO collects full 2,048-step rollouts. Choose a multiple of 2,048 for an exact budget. Validation interactions do not count toward training. The example budgets exercise the workflow and have yet to be selected for the final study.

To compare logs from a set of matched runs, pass their CSVs to the plotter:

```bash
python src/plot_validation.py --output runs/hard-validation.png models/curriculum_sparse_42.validation.csv models/direct_sparse_42.validation.csv
```

The plot averages results across training seeds within each strategy and reward setting. Shading shows one sample standard deviation when a setting has multiple seeds. Use separate figures for runs with different budgets or validation schedules.

## Validation pilots

We ran direct-hard and curriculum PPO with sparse and shaped rewards at two matched budgets, using training seed 42. Every run used deterministic evaluation on the same 16 hard validation levels every 10,240 training steps. We reserved the 32 hard test levels for the final study.

At **102,400 steps**, both curriculum runs completed 16/16 easy validation levels at the final check. Neither had training time left to enter medium. In the **307,200-step** pilot, both entered medium at 102,400 steps. The sparse curriculum reached hard at 184,320 steps, and the shaped curriculum reached hard at 296,960 steps.

Final hard validation at 307,200 steps:

| Condition | Levels completed | Mean progress |
| --- | ---: | ---: |
| Direct + sparse | 1/16 | 45.2% |
| Direct + shaped | 1/16 | 45.2% |
| Curriculum + sparse | 1/16 | 46.6% |
| Curriculum + shaped | 1/16 | 47.0% |

The simple jump heuristic completed 0/16 hard validation levels with 27.9% mean progress. The random baseline completed 0/16 with 17.3% mean progress. The longer pilot exercised every curriculum stage, and all four conditions tied on final completion with this seed.

Local pilot CSVs, checkpoints, learning curves, and the exported level layouts are under `runs/validation-pilot/` (102,400 steps) and `runs/validation-pilot-307200/` (307,200 steps). To regenerate the longer pilot, use `--timesteps 307200 --eval-every 10240 --seed 42`. Run each combination of `--difficulty hard` or `--curriculum` with `--reward-mode sparse` or `--reward-mode shaped`, and give each run its own `--output` path.

### Follow-up pilot with seed 43

We repeated all four conditions at **512,000 training steps**, with the same 10,240-step validation interval. The sparse curriculum entered medium at 81,920 steps and hard at 419,840. The shaped curriculum entered medium at 71,680 steps and hard at 174,080. At the shared 307,200-step checkpoint, the seed-43 sparse curriculum was still on medium and completed 0/16 hard layouts. The other three seed-43 runs completed 1/16, matching seed 42.

| Condition | Hard completions at 512,000 steps | Mean progress |
| --- | ---: | ---: |
| Direct + sparse | 1/16 | 45.2% |
| Direct + shaped | 1/16 | 48.8% |
| Curriculum + sparse | 0/16 | 43.6% |
| Curriculum + shaped | 1/16 | 46.0% |

No seed-43 run exceeded 1/16 hard completions at any validation checkpoint. The longer budget let both curriculum runs reach hard and exposed how much stage timing varied across seeds. It gave little additional separation on completion, so the final study should report mean progress alongside its primary completion metric.

The follow-up pilot artifacts are under `runs/validation-pilot-512000-seed43/`. The two-seed plot at the shared budget is `runs/validation-pilot-matched-307200/hard-validation.png`. To reproduce the follow-up, use the same four commands as above with `--seed 43 --timesteps 512000`. No held-out test policies were evaluated in this pilot.

## Final experiment

From this directory with the virtual environment active, launch the full training batch:

```bash
python src/run_experiment.py train --output-dir runs/final-study
```

The defaults are **512,000 training steps**, validation every **10,240 steps**, and seeds **44, 45, 46** for each of the four conditions. The runner saves all 12 final checkpoints, their training and validation logs, the study settings, the exported level layouts, and the shared hard-validation learning curves. If interrupted, rerun the same command to skip completed runs and restart the unfinished run. Use a new output directory to change the settings.

Once training is complete and the settings are locked, evaluate the final checkpoints and baselines:

```bash
python src/run_experiment.py evaluate --output-dir runs/final-study --split test
```

Each policy plays the same **32 archived hard test layouts**. PPO uses deterministic actions and the random baseline uses action seed 1000. The per-run CSV records completion, collisions, progress, common sparse evaluation return, and curriculum advancement steps. The summary CSV reports mean completion and progress and their sample standard deviations across seeds. Training only evaluates validation levels.

To verify the complete workflow quickly, use a separate directory and the validation split:

```bash
python src/run_experiment.py train --output-dir runs/study-smoke --timesteps 2048 --eval-every 2048 --seeds 44
python src/run_experiment.py evaluate --output-dir runs/study-smoke --split validation
```

### Final results

All 12 runs completed 512,000 training steps. All six curriculum runs reached hard. The final checkpoint from each run played the same 32 held-out hard layouts, for 96 attempts per PPO condition. The random and heuristic baselines each played the layouts once.

| Condition | Hard validation completion | Held-out completions | Held-out mean progress |
| --- | ---: | ---: | ---: |
| Direct + sparse | 6.2% | 0/96 | 41.2% |
| Direct + shaped | 4.2% | 3/96 | 47.3% |
| Curriculum + sparse | 4.2% | 3/96 | 46.5% |
| Curriculum + shaped | 2.1% | 0/96 | 36.2% |
| Random baseline | — | 0/32 | 17.5% |
| Jump heuristic | — | 0/32 | 25.3% |

Every PPO condition averaged more progress than both baselines on the held-out levels. Completion was the primary metric, and the small number of finishes across three training seeds per condition leaves the effects of curriculum and reward shaping inconclusive. The two conditions that finished any levels each recorded three successful attempts. Those attempts may include the same layout cleared by different seeds.

The learning curves also show that progress could fall during training. Curriculum + shaped seed 46 reached 47.6% mean hard-validation progress at 307,200 steps and ended at 17.1%. On the held-out levels, it reached 16.9% mean progress, compared with 45.6% and 46.1% for seeds 44 and 45 in the same condition. Any follow-up on that regression should use validation data and keep this held-out comparison as the record of the planned study.

The repository includes the [experiment settings](results/final-study/experiment.json), [per-run test results](results/final-study/hard-test-per-run.csv), and [summary with variation across seeds](results/final-study/hard-test-summary.csv). The full logs, checkpoints, level export, and `hard-validation.png` are stored locally under `runs/final-study/`.

### Follow-up: retain the best validation checkpoint

The final curriculum + shaped policy for seed 46 hit the first spike on 13 of the 16 hard validation layouts. On those 13 layouts it either jumped at spawn and came down too early or jumped just before impact. The training curve shows that earlier policies handled these layouts better.

Use `--save-best` in generated-level training to save an additional `.best.zip` checkpoint. It ranks checkpoints by hard-validation completion rate first and mean progress second. Exact ties keep the earlier checkpoint. The usual output still stores the final trained policy.

```bash
python src/train_ppo.py --curriculum --reward-mode shaped --seed 46 --timesteps 512000 --save-best --output runs/checkpoint-followup/curriculum-shaped-46.zip
python src/evaluate_policy.py --mode ppo --difficulty hard --split validation --model runs/checkpoint-followup/curriculum-shaped-46.best.zip
```

The rerun selected the 245,760-step checkpoint. We compared it with the final 512,000-step checkpoint on the selection set and on 32 new hard layouts generated with seeds 4000–4031. We checked that the new layouts were distinct from one another and from all original study layouts.

| Checkpoint | Hard validation completions | Mean progress | New-layout completions | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Best validation checkpoint | 1/16 | 47.9% | 1/32 | 41.7% |
| Final checkpoint | 0/16 | 17.1% | 0/32 | 16.8% |

The extra check supports retaining earlier checkpoints for this run. Completion remained rare, and this comparison covers one training seed. The original test set was not used in the follow-up. Checkpoints, logs, and the comparison CSV are under `runs/checkpoint-followup/`.

### Follow-up: obstacle distance in steps

The default observation divides the signed distance to each of the next two obstacle fronts by 25 world units. With `--distance-mode steps`, it divides by the forward speed of 0.15 units per step to express how many simulation steps away the front is. Both modes encode the same distances and use seven input features. PPO checkpoints store the mode so the evaluator and viewer reconstruct the training observations. Older checkpoints default to normalized distances.

The pilot compares the two formats with shaped rewards and curriculum training, using the same seeds (44, 45, and 46), 307,200 steps per run, and the same hard-validation checkpoint selection rule.

```bash
for distance_mode in normalized steps; do
  for seed in 44 45 46; do
    python src/train_ppo.py --curriculum --reward-mode shaped --distance-mode "$distance_mode" \
      --seed "$seed" --timesteps 307200 --eval-every 10240 --save-best \
      --output "runs/distance-scaling-pilot/${distance_mode}-${seed}.zip"
  done
done
```

All three step-distance runs reached medium sooner (30,720–61,440 steps versus 81,920–112,640), then stayed there for the rest of the budget. All three normalized-distance runs reached hard. We evaluated each run's selected checkpoint on the selection set and on 32 new hard layouts from seeds 4100–4131. The new layouts were distinct from one another, the original study layouts, and the earlier follow-up layouts.

| Distance format | Hard validation completions | Mean progress | New-layout completions | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Normalized distance | 3/48 | 48.1% | 10/96 | 47.1% |
| Steps to obstacle front | 0/48 | 37.0% | 0/96 | 34.6% |

Normalized distance gave higher new-layout progress for each matched seed. We kept it as the default. The pilot measures the effect of input scaling on the whole curriculum pipeline, including when each run advanced. The original held-out test set was not evaluated. Logs, checkpoints, and per-seed results are under `runs/distance-scaling-pilot/`.

### Follow-up: fixed curriculum schedule

Pass `--curriculum-steps MEDIUM HARD` with `--curriculum` to schedule the two stage changes by training step. Both values must be increasing multiples of the 2,048-step rollout size, and the hard transition must come before the end of training. At a transition the new layout pool takes effect at the next episode reset. Validation continues on the regular schedule and selects the best checkpoint by hard completion, with progress as a tie-breaker.

This pilot schedules medium at 51,200 steps and hard at 153,600, about halfway through the 307,200-step budget. It reuses the three normalized-distance, validation-gated runs from the distance pilot as the comparison. Both use shaped rewards, seeds 44–46, and validation every 10,240 steps.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --curriculum --curriculum-steps 51200 153600 \
    --reward-mode shaped --seed "$seed" --timesteps 307200 --eval-every 10240 \
    --save-best --output "runs/fixed-curriculum-pilot/fixed-${seed}.zip"
done
```

The fixed schedule switched to hard at 153,600 steps for every seed. The validation-gated runs switched at 133,120, 235,520, and 235,520 steps for seeds 44, 45, and 46. The fixed schedule therefore started hard 81,920 steps earlier for two seeds and 20,480 steps later for the other.

We evaluated each run's selected checkpoint on the selection set and on 32 new hard layouts with seeds 4200–4231. Those layouts are distinct from the original study and earlier follow-up layouts.

| Schedule | Hard validation completions | Mean progress | New-layout completions | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Validation-gated | 3/48 | 48.1% | 3/96 | 45.9% |
| Fixed | 3/48 | 48.1% | 3/96 | 45.6% |

Both schedules cleared one new layout per seed. The fixed schedule had no consistent advantage in progress across seeds. At the final training step, hard validation completion was 3/48 for the gated schedule and 1/48 for the fixed schedule. These results support keeping validation-gated advancement as the default for this configuration. The original test split was not evaluated. Per-seed results, the diagnostic layouts, and the validation curves are under `runs/fixed-curriculum-pilot/`.

### Follow-up: visible screen geometry

Use `--observation-mode screen` to expose the player state, visible finish position, and the relative position, width, and height of every spike in the viewer's horizontal bounds. PPO receives a 52-feature vector with space for 16 spikes, enough for all generated layouts. Unused spike slots are padded with zero-width, zero-height entries. The headless environment uses the viewer's camera calculation. The viewport spans about 28.6 world units, so all spikes and the finish on a generated 25-unit course are visible at spawn. This mode reads game geometry directly, so training works without opening a game window.

The default `local` format still uses seven features, including distance and height for the next two spikes. The evaluator and viewer read the format from the saved checkpoint. Older checkpoints use the local format.

The pilot compares screen observations against the local, normalized-distance runs from the distance pilot. Both use shaped rewards, validation-gated advancement, seeds 44–46, a 307,200-step budget, and the same validation checkpoint selection rule. The screen input also includes spike widths and the finish position, so this compares two observation formats as a whole.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --curriculum --observation-mode screen --reward-mode shaped \
    --seed "$seed" --timesteps 307200 --eval-every 10240 --save-best \
    --output "runs/screen-observation-pilot/screen-${seed}.zip"
done
```

All three screen runs stayed on easy. Their best easy validation completion counts were 2/16, 0/16, and 0/16 for seeds 44, 45, and 46. The local runs all reached hard. We evaluated the selected checkpoints on validation and on 32 fresh hard layouts from seeds 4300–4331, verified distinct from all original study layouts and earlier follow-up layouts.

| Observation format | Hard validation completions | Mean progress | New-layout completions | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Local, next two spikes | 3/48 | 48.1% | 3/96 | 44.3% |
| Screen geometry | 0/48 | 26.6% | 0/96 | 25.7% |

The local format performed better under this budget and curriculum. The screen policies never trained on hard, so the pilot measures the effect of the observation format on the entire curriculum. The original test set was not evaluated. Checkpoints, logs, diagnostic layouts, and per-seed results are under `runs/screen-observation-pilot/`.

### Follow-up: four-spike lookahead

The `four-spikes` mode extends the existing two-spike observation to four distance and height pairs. It has 11 features, and the first seven match the local observation. This lets the agent see beyond a double-spike pair while keeping the same types of inputs and distance scaling. The evaluator and viewer read this mode from the PPO checkpoint.

The comparison uses the same seeds (44–46), normalized distances, shaped rewards, validation-gated curriculum, and 307,200-step budget as the screen pilot. It reuses the original two-spike checkpoints as controls and selects checkpoints by hard-validation completion with progress as the tie-breaker.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --curriculum --observation-mode four-spikes --reward-mode shaped \
    --seed "$seed" --timesteps 307200 --eval-every 10240 --save-best \
    --output "runs/four-spike-pilot/four-spikes-${seed}.zip"
done
```

All six runs reached hard. The four-spike runs reached it at 245,760, 163,840, and 215,040 steps for seeds 44, 45, and 46. We evaluated the selected checkpoints on validation and on 32 fresh hard layouts from seeds 4400–4431. The layouts were distinct from all study and earlier follow-up layouts.

| Lookahead | Hard validation completions | Mean progress | New-layout completions | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Two spikes | 3/48 | 48.1% | 3/96 | 44.4% |
| Four spikes | 4/48 | 48.7% | 3/96 | 44.5% |

On the fresh layouts, each checkpoint cleared one level. Four-spike progress changed by −3.8, −3.5, and +7.7 percentage points across seeds. The average was close to the two-spike baseline, and the effect varied by seed. Two-spike lookahead remains the default. The original test split was not evaluated. Checkpoints, logs, diagnostic layouts, and per-seed results are under `runs/four-spike-pilot/`.

### Follow-up: reward for clearing spikes

Forward-progress shaping pays a small bonus for each step survived. Clearance shaping pays a bonus once per spike when the player moves past its trailing edge without colliding. Each clearance pays the shaping coefficient divided by the number of spikes in the layout, so a full clear can earn the same total bonus on different layouts. Both modes retain the same terminal rewards.

The pilot gives both modes a shaping budget of 0.10 per level. It uses normalized two-spike observations, validation-gated curriculum, seeds 44–46, and 307,200 training steps. Checkpoint selection uses hard-validation completion first and mean progress second. The comparison also measures how many spikes each policy clears per attempt.

```bash
for reward_mode in shaped clearance; do
  for seed in 44 45 46; do
    python src/train_ppo.py --curriculum --reward-mode "$reward_mode" --shaping-coef 0.10 \
      --seed "$seed" --timesteps 307200 --eval-every 10240 --save-best \
      --output "runs/clearance-reward-pilot/${reward_mode}-${seed}.zip"
  done
done
```

We evaluated each selected checkpoint on hard validation and on 32 fresh hard layouts with seeds 4500–4531, verified distinct from the original study and all earlier follow-ups.

| Shaping signal | Hard validation completions | New-layout completions | New-layout mean progress | Mean spikes cleared |
| --- | ---: | ---: | ---: | ---: |
| Forward progress | 2/48 | 4/96 | 42.9% | 3.11 |
| Spike clearance | 2/48 | 7/96 | 44.7% | 3.31 |

Clearance tied or exceeded progress shaping on fresh-layout completions in all three seeds. Both conditions tied on hard-validation completion, and only one run in each condition reached hard during training. Those results make clearance a candidate for a follow-up comparison on new training seeds. The original test split was not evaluated. Checkpoints, curves, diagnostic layouts, and per-seed results are under `runs/clearance-reward-pilot/`.

### Follow-up: learn from solver demonstrations

Use `--imitation-epochs` to train the PPO action policy on successful solver trajectories before reinforcement learning. Demonstrations use only the starting difficulty's training layouts. For direct-hard training, the 32 layouts supplied 1,235 grounded decisions, including 149 jumps. The supervised loss gives jumps twice the weight of waits. The supervised optimizer is separate from PPO's optimizer, and the trainer saves an `.imitation.zip` checkpoint before the first PPO rollout.

This pilot compares plain direct-hard PPO with a solver warm start of 120 supervised epochs followed by direct-hard PPO. Both use two-spike normalized observations, a 0.10 clearance shaping budget, seeds 44–46, and 153,600 PPO steps. The warm start adds solver supervision beyond the matched PPO budget. Both PPO conditions select checkpoints by hard-validation completion, with mean progress breaking ties. The imitation-only checkpoints show what the supervised phase learned on its own.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/solver-imitation-pilot/plain-${seed}.zip"
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --imitation-epochs 120 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/solver-imitation-pilot/imitation-${seed}.zip"
done
```

The selected checkpoints played the hard validation set and 32 fresh hard layouts from seeds 4600–4631. The fresh layouts were verified distinct from the original study and earlier follow-ups.

| Method | Hard validation completions | New-layout completions | New-layout mean progress | Mean spikes cleared |
| --- | ---: | ---: | ---: | ---: |
| Plain PPO | 2/48 | 0/96 | 38.6% | 2.81 |
| Imitation only | 1/48 | 0/96 | 36.1% | 2.38 |
| Imitation followed by PPO | 3/48 | 0/96 | 43.2% | 3.08 |

The warm-started PPO checkpoints went farther on the fresh layouts for all three seeds. Their selected checkpoints occurred at 122,880, 122,880, and 51,200 PPO steps, compared with 153,600, 153,600, and 143,360 for plain PPO. Completion on the fresh layouts remained zero across methods. The original test split was not evaluated. Checkpoints, logs, the validation plot, and per-seed results are under `runs/solver-imitation-pilot/`.

### Follow-up: solver demonstrations from policy play

With `--recovery-rounds`, the current imitation policy plays each training layout, and the solver labels the grounded states that still have a path to the finish. The solver starts from the agent's current position and remaining step budget. The policy's own actions determine which states it visits. Each round adds the solver labels to the original demonstrations and trains for 20 supervised epochs, sampling the original number of examples per epoch from the combined data. Validation and diagnostic layouts are used only for evaluation.

The control trains for 160 supervised epochs on the original demonstrations. The recovery condition trains for 120 epochs on the same examples, then adds two 20-epoch recovery rounds. Both make the same number of supervised updates and train for 153,600 direct-hard PPO steps with seeds 44–46, normalized two-spike observations, and 0.10 clearance shaping. Recovery adds solver queries and policy play on training layouts.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --imitation-epochs 160 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/recovery-imitation-pilot/replay-${seed}.zip"
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --imitation-epochs 120 --recovery-rounds 2 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/recovery-imitation-pilot/recovery-${seed}.zip"
done
```

The two recovery rounds collected 1,201–1,253 additional labels per seed. We evaluated the imitation-only checkpoint and the best PPO checkpoint from each run on hard validation and on 32 fresh hard layouts from seeds 4700–4731. The fresh layouts were verified distinct from the original study and all earlier follow-ups.

| Demonstrations and training phase | Hard validation completions | New-layout completions | New-layout mean progress |
| --- | ---: | ---: | ---: |
| Original demonstrations, imitation only | 2/48 | 1/96 | 32.6% |
| Recovery demonstrations, imitation only | 2/48 | 2/96 | 34.4% |
| Original demonstrations, after PPO | 3/48 | 3/96 | 36.3% |
| Recovery demonstrations, after PPO | 3/48 | 3/96 | 36.8% |

Recovery gave a small gain before PPO. After fine-tuning, completion tied on validation and the fresh layouts, and mean fresh-layout progress differed by only 0.5 percentage points. The original test split was not evaluated. Checkpoints, logs, diagnostic layouts, validation curves, and per-seed results are under `runs/recovery-imitation-pilot/`.

### Follow-up: DQN versus plain PPO

The pilot compares DQN against the plain PPO runs from the solver-imitation pilot. Both train directly on the same hard layouts with normalized two-spike observations, a 0.10 clearance bonus budget, seeds 44–46, and 153,600 environment steps. Neither condition uses solver demonstrations. Both select a checkpoint every 10,240 steps by deterministic hard-validation completion, with mean progress as the tie-breaker.

DQN uses two 64-unit hidden layers, a 100,000-transition replay buffer, 4,096 warm-up steps, and one gradient update per four environment steps. Its exploration probability decays from 1.0 to 0.05 during the first half of training.

```bash
for seed in 44 45 46; do
  python src/train_dqn.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --seed "$seed" --timesteps 153600 --eval-every 10240 \
    --output "runs/dqn-pilot/dqn-${seed}.zip"
done
python src/evaluate_policy.py --mode dqn --difficulty hard --split validation \
  --model runs/dqn-pilot/dqn-44.best.zip
```

The selected checkpoints played hard validation and 32 fresh hard layouts from seeds 4800–4831. The fresh layouts were verified distinct from the original study and earlier follow-ups.

| Algorithm | Hard validation completions | New-layout completions | New-layout mean progress | Mean spikes cleared |
| --- | ---: | ---: | ---: | ---: |
| Plain PPO | 2/48 | 5/96 | 40.8% | 3.30 |
| DQN | 0/48 | 0/96 | 22.5% | 0.78 |

All five fresh-layout PPO completions came from seed 45. PPO reached farther than DQN for each matched seed. At the final training step, all three DQN runs averaged 17.1% progress and cleared zero spikes on hard validation. Their selected checkpoints came earlier, at 10,240, 40,960, and 10,240 steps for seeds 44–46. These results apply to the DQN settings above. The original test split was not evaluated. Checkpoints, validation curves, diagnostic layouts, and per-seed results are under `runs/dqn-pilot/`.

### Follow-up: train from mid-level checkpoints

Use `--checkpoint-start-prob` to mix normal starts with mid-level starts during PPO training. The solver supplies a successful trajectory for each training layout. A checkpoint is the grounded position nearest to 25%, 50%, or 75% of the course along that trajectory, with at least one spike ahead. On a checkpoint reset, the agent starts from rest and receives clearance bonuses only for spikes cleared after that reset. Validation and evaluation always start at spawn.

The pilot compares a 0.5 probability of a checkpoint start with the spawn-only PPO runs from the solver-imitation pilot. Both train directly on hard layouts with normalized two-spike observations, 0.10 clearance shaping, seeds 44–46, and 153,600 environment steps. Both choose their checkpoint by hard-validation completion, with progress as the tie-breaker.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --checkpoint-start-prob 0.5 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/checkpoint-starts-pilot/checkpoint-${seed}.zip"
done
```

Replaying the solver verified 288 finishable checkpoints across the 96 training layouts. The selected policies played hard validation and 32 fresh hard layouts from seeds 4900–4931. The fresh layouts were verified distinct from the original study and earlier follow-ups.

| Training starts | Hard validation completions | New-layout completions | New-layout mean progress | Mean spikes cleared |
| --- | ---: | ---: | ---: | ---: |
| Spawn only | 2/48 | 4/96 | 40.6% | 2.70 |
| 50% checkpoint starts | 0/48 | 0/96 | 16.8% | 0.00 |

All three mixed-start runs scored 17.1% on hard validation at each check, so the selector kept the first checkpoint in each run. Both the selected and final mixed-start checkpoints jumped immediately at spawn on every hard validation layout and cleared zero spikes. This fixed mixture underperformed spawn-only training on full attempts. The original test split was not evaluated. Checkpoints, logs, diagnostic layouts, evaluation results, and validation curves are under `runs/checkpoint-starts-pilot/`.

### Follow-up: penalize premature opening jumps

Use `--early-jump-penalty` to subtract a one-time reward on grounded jump commands before the first spike when the jump would descend too soon to clear its trailing edge. The calculation uses the discrete jump physics. The penalty applies during training only. Actions, observations, and terminal rewards stay the same.

We added a 0.05 early-jump penalty to both the spawn-only and 50% checkpoint-start settings. Each condition uses the same direct-hard training layouts, normalized two-spike observations, 0.10 clearance shaping, seeds 44–46, and 153,600-step budget as its earlier control. We select checkpoints by hard-validation completion and mean progress.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --early-jump-penalty 0.05 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/early-jump-pilot/spawn-${seed}.zip"
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --early-jump-penalty 0.05 --checkpoint-start-prob 0.5 --seed "$seed" \
    --timesteps 153600 --save-best --output "runs/early-jump-pilot/mixed-${seed}.zip"
done
```

Each selected checkpoint played hard validation and 32 fresh hard layouts with seeds 5000–5031, verified distinct from all study and earlier follow-up layouts. A jump at spawn is counted when the policy jumps on the first action.

| Training condition | Hard validation completions | Fresh-layout completions | Fresh-layout mean progress | Fresh-layout spawn jumps |
| --- | ---: | ---: | ---: | ---: |
| Spawn only | 2/48 | 2/96 | 41.1% | 0/96 |
| Spawn only + penalty | 2/48 | 2/96 | 42.0% | 0/96 |
| 50% checkpoint starts | 0/48 | 0/96 | 16.9% | 96/96 |
| 50% checkpoint starts + penalty | 0/48 | 0/96 | 16.9% | 96/96 |

The penalty left completion unchanged and did not correct the immediate jumps of the mixed-start policies. The analysis uses the rerun after correcting trailing-edge rounding in the premature-jump check. The original test split was not evaluated. Checkpoints, logs, diagnostic layouts, the validation plot, and per-seed results are under `runs/early-jump-pilot/`.

### Follow-up: physics-based timing controller

The timing controller reads the same normalized local observation as PPO. It reconstructs the next two spike fronts and heights using the known 0.7-unit spike width, then uses the simulator to check which actions can lead to clearing the visible spikes. While grounded, it waits if a solution remains after waiting one frame. Otherwise it jumps if a solution remains after jumping now. During a jump it waits for the player to land.

We tried wait checks of one to five frames on the 16 hard validation layouts. One frame gave the best completion and progress. We locked that setting before evaluating the controller, the original distance-threshold heuristic, and three previously trained plain PPO checkpoints on 32 fresh hard layouts with seeds 5100–5131.

| Agent | Hard validation completions | Fresh-layout completions | Fresh-layout mean progress | Mean spikes cleared |
| --- | ---: | ---: | ---: | ---: |
| Distance-threshold heuristic | 0/16 | 0/32 | 26.1% | 1.19 |
| Plain PPO, three seeds | 2/48 | 1/96 | 41.4% | 3.01 |
| Physics timing controller | 4/16 | 4/32 | 52.7% | 4.22 |

The timing controller performed better on these layouts using the two-spike view and known simulator dynamics. It only plans through the observed obstacles, so it can finish a planned jump too late to handle a spike that enters view during the jump. The original test split was not evaluated. Diagnostic layouts and results are under `runs/timing-controller-pilot/`.

```bash
python src/evaluate_policy.py --mode timing --difficulty hard --split validation
python src/view_game.py --mode timing --difficulty hard --level-seed 1000
```

### Follow-up: practice jump timing past the first spike

The viewer uses deterministic actions by default. With a generated layout, **R** repeats that layout and **N** loads the next seed. Add `--sample-actions` in PPO or DQN mode to use the learned agent's exploration policy during playback:

```bash
python src/view_game.py --mode ppo --difficulty hard --level-seed 1000 --sample-actions \
  --model runs/late-timing-pilot/late-44.best.zip
```

Use `--late-timing-demo` with `--imitation-epochs` to include supervision from decisions later in each training layout. The collector examines grounded states from a solver replay and a timing-controller attempt after the first spike. It keeps states where the full-layout solver can finish with exactly one of the two first actions. The labels tell the policy when it must wait or jump. The 32 hard training layouts supplied **258 additional decisions**, including **149 in the second half**.

The control is the original solver imitation pilot. Both warm starts use 120 supervised epochs with the same number of sampled decisions per epoch. Both then train directly on hard for 153,600 PPO steps with seeds 44–46, normalized two-spike observations, and 0.10 clearance shaping. Evaluation uses deterministic policies from spawn.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --imitation-epochs 120 --late-timing-demo --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/late-timing-pilot/late-${seed}.zip"
done
```

We evaluated the imitation-only and selected PPO checkpoints on hard validation and 32 fresh hard layouts from seeds 5200–5231. The fresh layouts were distinct from all study and earlier follow-up layouts.

| Training stage | Fresh-layout finishes | Reached halfway | Cleared at least three spikes | Mean progress |
| --- | ---: | ---: | ---: | ---: |
| Original imitation only | 0/96 | 18/96 | 22/96 | 35.0% |
| Late timing imitation only | 0/96 | 6/96 | 8/96 | 31.1% |
| Original imitation + PPO | 6/96 | 33/96 | 42/96 | 43.9% |
| Late timing imitation + PPO | 5/96 | 28/96 | 49/96 | 43.9% |

After PPO, late timing increased the number of attempts clearing at least three spikes, while fewer attempts reached halfway or finished. Both PPO conditions completed 3/48 hard validation attempts. The original test split was not evaluated. Models, logs, diagnostic layouts, per-seed results, and validation curves are under `runs/late-timing-pilot/`.

### Follow-up: curriculum by course length

Use `--length-curriculum-steps SEVEN FULL` with `--difficulty` to practice increasingly long sections of the same training layouts. The first phase ends just after the first four spikes. The second phase keeps up to seven spikes, with the same positions and widths as the full layout. The final phase restores the complete course. Changes apply at the next episode reset. The pilot always starts at spawn, and validation and evaluation use the original full courses throughout.

The pilot switched to seven spikes at 40,960 steps and full courses at 81,920. It reused the plain PPO controls from the solver-imitation pilot, with matched seeds 44–46, 153,600 total steps, normalized two-spike observations, and a 0.10 clearance shaping budget. During shortened training episodes, the clearance budget is spread over the spikes in that prefix.

```bash
for seed in 44 45 46; do
  python src/train_ppo.py --difficulty hard --reward-mode clearance --shaping-coef 0.10 \
    --length-curriculum-steps 40960 81920 --seed "$seed" --timesteps 153600 --save-best \
    --output "runs/course-length-pilot/length-${seed}.zip"
done
```

Solver replays verified all 64 training prefixes. All selected checkpoints were taken after the switch to full courses. They played the full hard validation layouts and 32 fresh hard layouts with seeds 5300–5331, verified distinct from the original study and earlier follow-ups.

| Training | Hard validation finishes | Fresh-layout finishes | Reached halfway | Cleared at least three spikes | Mean progress |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full courses throughout | 2/48 | 2/96 | 20/96 | 48/96 | 40.7% |
| Four spikes, seven spikes, then full courses | 3/48 | 5/96 | 33/96 | 42/96 | 42.8% |

The course-length curriculum reached halfway more often and finished three more fresh attempts. Completion improved for two seeds and tied for the third. Finishes were still rare. The original test split was not evaluated. Checkpoints, logs, diagnostic layouts, per-seed results, and validation curves are under `runs/course-length-pilot/`.

## Implementation notes and limitations

- The three-spike level and physics constants are provisional. The simulator is not intended as an exact reproduction of the original game.
- Collisions are checked using simplified obstacle geometry rather than pixel-perfect sprite hitboxes.
- Because forward speed is fixed, forward-progress shaping gives the same bonus on each nonterminal step and rewards surviving longer. The default reference distance is the level length.
- Difficulty profiles set spike patterns and spacing. The solver verifies that each layout can be completed. Agent performance will show how challenging each profile is in practice.
- The Pygame window is for inspection and demonstration. Headless Gymnasium stepping is used for training.

## Tools and attribution

- [Gymnasium](https://gymnasium.farama.org/) — environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [Pygame](https://www.pygame.org/) — game visualization and manual controls
- [Geometry Dash](https://www.robtopgames.com/) — gameplay inspiration

The [anaygoenka/GeometryDash](https://github.com/anaygoenka/GeometryDash) browser clone was discussed as a potential gameplay reference, but **no code from that repository was incorporated into this starter**. 
