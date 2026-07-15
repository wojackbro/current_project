# AGENTS.md — Predictive MinMax Othello

## Project

Research project implementing self-bootstrapping Predictive MinMax on Othello 6×6.
An MLP evaluator (H_true) is trained via supervised regression on **self-play** games
(loss against itself), not against a fixed opponent. The model is first **pre-trained**
on heuristic-vs-heuristic games to give it a baseline before self-play begins.

## Architecture

- `experiment_colab.ipynb` — **monolithic notebook** containing all code inline (game engine,
  residual MLP evaluator, MinMax, training, experiments, plotting).
  No separate `.py` files are used.
  - `OthelloMLP`: residual network with `ResidualBlock(dim, dropout)` blocks stacked inside,
    configurable `hidden_size` (default 192) and `num_blocks` (default 2).
    Input is 37-dim (36 board cells + current_player). Tanh output [-1,+1].
- `model.py` (outdated — kept for reference) — previous simple MLP version

## Key Parameters

- **L** — depth limit (plies searched)
- **K** — width limit (children explored per node)
- **epsilon** — random move probability during training (default 0.1)
- **heuristic_epsilon_init / final / decay_iters** — curriculum for heuristic strength.
  Only relevant when `train_with_heuristic=True` (now secondary).
- **n_heuristic_buffer_games** — number of heuristic games to pre-fill the replay buffer
  for stability (default 2000).
- Evaluation always uses epsilon=0.0 (greedy search)

## Training Flow

1. **Pre-training**: `pretrain_from_heuristic_games(n_games=5000, epochs=30)` plays
   heuristic-vs-heuristic games, trains MLP via MSE regression. Produces a model at
   ~50% win rate vs the heuristic.
2. **Buffer pre-fill**: `run_experiment(n_heuristic_buffer_games=2000)` fills the replay
   buffer with heuristic-vs-heuristic games before self-play starts.
3. **Self-play loop** (60 iterations):
   - Play `games_per_iter` games (both sides use model via MinMax, L(t), K(t))
   - Store (state, outcome) pairs in replay buffer (max_size=10_000)
   - Train MLP via MSE regression on buffer (epochs=10, batch_size=64)
   - Evaluate vs heuristic + vs frozen checkpoint

## Evaluation Metrics

- **vs heuristic**: current model vs positional heuristic (greedy, same L/K as training eval)
- **vs t-10**: current model vs frozen checkpoint from 10 iterations ago — measures internal
  self-improvement even when vs-heuristic is noisy.

## Strategy Schedules

Schedules define L(t), K(t) over training iterations. Defined inline in the notebook:
- `constant_strategy(L0, K0)` — baseline
- `linear_strategy(L_min, L_max, K_min, K_max, T)` — ramp up over T iters
- `step_strategy([(threshold, L, K), ...])` — jump at thresholds
- `log_strategy(L_base, K_base, L_scale, K_scale, L_max, K_max)` — logarithmic growth

## Commands

```bash
# Activate venv first
source venv/bin/activate

# Run experiments (via Jupyter)
# Open experiment_colab.ipynb and execute cells, or:
jupyter nbconvert --to notebook --execute experiment_colab.ipynb
```

## Dependencies

`numpy`, `torch`, `matplotlib`, `tqdm`, `notebook` — in `requirements.txt`.

## Gotchas

- Self-play from pre-trained can cause "vs heuristic" metric to oscillate because
  the model learns to exploit its own weaknesses (not the heuristic's). The "vs t-10"
  metric is the more reliable indicator of genuine improvement.
- Training can be slow for L=4,K=8 (≥20 min for 60 iterations). The constant-high
  strategy is most expensive.
- MLP has ~200K params (residual network with hidden_size=192, num_blocks=2); CPU only.
- Evaluation alternates colors (color bias correction).
- L=2 K=4 is too shallow for self-play to bootstrap (2-ply adds negligible signal).
