# AGENTS.md — Predictive MinMax on Othello 6×6

## Project

Homework 1 for Artificial Intelligence 25/26. The project implements the
Predictive MinMax self-bootstrapping learner on a 6×6 Othello board and
experiments with strategies `[L(t), K(t)]` for the depth cut `L` and width cut
`K`.

Author details used in the report and notebook: **Abid Hossain, Matricola
301811, AICONDA**.

## Final submission files

- `experiment.ipynb` — main, fully executed experimentation notebook
  (engine checks, model and search demos, strategy definitions, the full
  experiment suite, plots, sample game).
- `othello.py` — 6×6 Othello engine.
- `model.py` — `OthelloMLP`, residual MLP evaluator `H_true` (37 inputs, 192
  hidden units, 2 residual blocks, 155,713 parameters, tanh output).
- `minmax.py` — Predictive MinMax with depth cut `L`, width cut `K`, and
  alpha-beta pruning. Values are always from Black's perspective (Black
  maximises, White minimises).
- `training.py` — self-play loop, replay buffer, training step, evaluation
  helpers, schedules (`constant_strategy`, `linear_strategy`, `step_strategy`,
  `log_strategy`).
- `experiments.py` — strategy definitions and parallel experiment runner used
  by the notebook (`python experiments.py` runs the same suite from the CLI).
- `report/REPORT.pdf` (and `REPORT.md`) — final PDF report.
- `AI_CHAT_LOG.md` — record of the AI assistant chat used for the homework.
- `figures/`, `results/` — outputs produced by the executed notebook (plots,
  per-strategy JSON metrics, saved model weights).

Legacy files (kept for reference, NOT part of the final method):

- `experiment_colab.ipynb` — earlier self-contained variant that trained
  against the positional heuristic with heuristic-blended leaves and TD
  targets. It is not the Homework 1 pure self-play pipeline.
- `checkpoints/` — old partial checkpoints (`pretrained.pt`,
  `ConstantL=3K=8.pkl`; the latter stopped at iteration 19/30 and was produced
  by the legacy heuristic-opponent variant).
- `run_selfplay.py` — short single-run example that still works with the
  fixed defaults.
- `../AI_project1 copy/` — older prototype with a small plain MLP and stored
  results vs a random player.

## Homework 1 loop (default configuration)

1. **Play**: 20 self-play games per iteration. Both sides use the same
   `H_true`; Black maximises, White minimises. `epsilon=0.1` random moves for
   exploration during self-play only.
2. **Observe**: at game end, label every visited state with the final outcome
   `z ∈ {-1, 0, +1}` (Black's perspective).
3. **Learn**: add `(state, z)` pairs to a replay buffer (max 10,000) and
   train `H_true` with MSE for 10 epochs (batch 64, Adam, lr 1e-3).

No pre-training, no heuristic opponent or heuristic blending in training, no
TD targets.

## Strategy suite (`experiments.py`)

40 iterations per strategy, seed 42 for all strategies.

| Strategy | Schedule |
|---|---|
| Step curriculum (proposed) | (1,3) → (2,4) → (3,6) → (4,8) at iterations 0, 10, 20, 30 |
| Constant low | (1,3) always |
| Constant medium | (3,6) always |
| Linear ramp | L 1→4, K 3→8 linearly over 40 iterations |
| Tuning: early step | transitions at 0, 8, 16, 26 |
| Tuning: late step | transitions at 0, 12, 24, 34 |

Evaluation is fixed for every strategy (independent of the training
schedule): every 5 iterations, 30 games vs a greedy positional heuristic and
30 games vs the frozen model from 10 iterations earlier, with search budget
`L=3, K=6`, alternating colours and 4 random opening plies. Score = wins +
0.5·draws. Final models also play 30 games vs random.

## Gotchas / fixed issues

- `run_experiment` now evaluates the trained `model` by default. Previously
  evaluation used the EMA copy (`tau=0.995`) initialised from the untrained
  network, so early evaluations mostly reflected random weights.
- `use_td` now defaults to `False` (final-outcome targets, as the Homework
  requires). TD targets remain available as an optional extension.
- `mc_dropout_samples` defaults to `0` (deterministic, fast evaluation).
- Checkpoint resume now saves/restores the LR scheduler state.
- `pretrain_from_heuristic_games` returns the cached checkpoint immediately if
  `checkpoints/pretrained.pt` exists (ignore-new-arguments behaviour).
- `AI_project1/experiment_colab.ipynb` inline code is an older copy and has
  diverged from the `.py` modules (cached buffer, width clamp, TD target
  model); do not mix it with the `.py` files.

## Commands

```bash
# from this folder, with a Python environment containing torch/numpy/matplotlib
python experiments.py --smoke        # quick 2-iteration parallel smoke test
python experiments.py                # full suite, parallel (about 15-25 min on 8 CPU cores)
python experiments.py --only "Step curriculum (proposed)"
# or open and run experiment.ipynb
```
