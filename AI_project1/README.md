# Homework 1 — Predictive MinMax on Othello 6×6

**Abid Hossain · Matricola 301811 · AICONDA**
Artificial Intelligence 25/26 — Homework 1: Predictive MinMax

This folder contains the final submission for Homework 1. The method follows
`HW1_2025.pdf`: self-play Predictive MinMax with an MLP evaluator `H_true`, a
depth cut `L`, a width cut `K`, and an experimented strategy `[L(t), K(t)]`.

## Submission deliverables

| Item | File |
|---|---|
| Experimentation notebook (executed) | `experiment.ipynb` |
| Complete PDF report (19 pages) | `report/REPORT.pdf` (LaTeX source: `report/main.tex`, `report/sections/`, `report/refs.bib`) |
| AI-assistant chat record | `AI_CHAT_LOG.md`, `chat_transcript.txt` |
| Source code | `othello.py`, `model.py`, `minmax.py`, `training.py`, `experiments.py`, `run_selfplay.py` |
| Raw results (JSON) and model weights | `results/*.json`, `results/models/*.pt` |
| Figures used in the report | `figures/*.pdf` (vector, built by `report/make_figures.py`; PNG copies from the notebook are also in `figures/`) |

The full message-by-message chat is kept by the Freebuff desktop app; export
it from the chat panel and attach it with the two chat files above if the
course wants the literal transcript.

## What the notebook does

1. Checks the 6×6 Othello engine (opening moves, 200 random games, move generation).
2. Shows the `H_true` network (residual MLP: 37 inputs, 192 hidden units, 2 residual
   blocks, 155,713 parameters, tanh output from Black's perspective).
3. Demonstrates Predictive MinMax with depth cut `L`, width cut `K` (top-K by one-ply
   `H_true` ordering) and alpha-beta pruning.
4. Defines six `[L(t), K(t)]` strategies and runs them with the exact Homework loop:
   40 iterations × 20 pure self-play games per strategy, seed 42, Monte-Carlo targets
   `z ∈ {-1, 0, +1}`, MSE training, replay buffer 10,000, 10 epochs per iteration.
   No pre-training, no heuristic opponent/blend in training, no TD targets.
5. Evaluates every strategy with a fixed protocol (eval `L=3, K=6`): 30 games vs a greedy
   positional heuristic and 30 games vs the frozen checkpoint from 10 iterations earlier,
   both with alternating colours and 4 random opening plies; final model also vs random.
6. Plots learning curves, frozen-checkpoint curves and diagnostics, prints a summary
   table, and plays a sample self-play game with the trained model.

## Results at a glance

Score = wins + 0.5·draws over 30 games. MeanH = mean of the eight training evaluations;
Frozen = mean score against the model's own checkpoint from ten iterations earlier.

| Strategy | MeanH | FinalH (fresh) | Frozen | vs Random | Time |
|---|---|---|---|---|---|
| Step curriculum (proposed) | 54% | 48% | 58% | 83% | 15.4 min |
| Constant low (L=1,K=3) | 54% | 40% | 55% | 93% | 5.6 min |
| Constant medium (L=3,K=6) | 51% | 48% | 52% | 87% | 13.5 min |
| Linear ramp (L:1→4,K:3→8) | 57% | 62% | 59% | 100% | 13.8 min |
| Tuning: early step | 48% | 50% | 51% | 87% | 15.4 min |
| Tuning: late step | 49% | 72% | 62% | 93% | 8.3 min |
| Untrained network | – | 33% | – | 77% | – |

Main findings (see the report for the full discussion): self-play bootstrapping works —
all strategies beat the untrained network and their earlier checkpoints. The proposed
balanced step curriculum is competitive but not clearly best: the linear ramp has the
highest mean score, constant low matches the proposed mean at 2.7× lower compute, and the
late-step tuning (late deepening) gives the best end-of-training scores in the shortest
adaptive run. Early deep search does not pay off. With one seed and 30-game evaluations
(about 9 points of sampling noise) the differences between schedules are not decisive.

## How to run

```bash
# Python 3.11; install dependencies
pip install -r requirements.txt

# Option A: open and run experiment.ipynb top to bottom (about 22 min on 8 CPU cores)
# Option B: same six-strategy suite from the command line
python experiments.py --smoke        # quick parallel smoke test (~10 s)
python experiments.py                # full suite

# Regenerate the five vector figure PDFs from results/*.json
python report/make_figures.py

# Compile the PDF report from the LaTeX sources (Tectonic = XeTeX + BibTeX;
# the first run downloads packages)
cd report && tectonic main.tex && cp main.pdf REPORT.pdf
```

The outputs used in the report were produced on an Apple M2 Mac with 8 GB of
memory and 8 CPU cores (CPU-only PyTorch 2.16.0, Python 3.11.14, NumPy 2.4.6).

## What was fixed relative to the original repository

A full list is in `AGENTS.md` and Appendix B of `report/REPORT.pdf`. The most important
corrections:

- `run_experiment` evaluated the EMA copy of the network (tau=0.995) initialised from the
  untrained weights, so early evaluations mostly measured the initial random network. It
  now evaluates the trained model by default.
- `use_td=True` was the default and replaced the Homework's final-outcome targets `z` with
  the model's own predictions. Now `use_td=False` is the default; reported runs use `z`.
- `mc_dropout_samples=20` was the default evaluation mode (stochastic and 20× slower);
  now 0 by default.
- Checkpoint resume now saves/restores the LR scheduler state.
- The old `experiment.ipynb` was stale and broken on rerun (removed `hidden_sizes` argument,
  old network outputs, only one of four strategies finished, second interrupted). It was
  replaced by the executed notebook.
- `checkpoints/ConstantL=3K=8.pkl` stops at iteration 19/30 and comes from the legacy
  heuristic-opponent + TD variant; `pretrained.pt` comes from 5,000 heuristic games. Neither
  is a Homework 1 pure self-play result.

## Legacy files (not part of the final method)

- `experiment_colab.ipynb` — earlier self-contained variant that trained against the
  heuristic opponent with heuristic-blended leaves and TD targets; inline code diverges from
  the `.py` modules. Marked as legacy at the top.
- `checkpoints/` — old partial checkpoints described above.
- `../AI_project1 copy/` — older prototype with a small plain MLP and results vs random only.

## Where the project was found

The original local folder recorded in the shell history was
`/Users/abidhossain/AI_project1` (with a `venv`), but that folder no longer exists on this
machine (searched the home directory; not in the Trash). The working copy is the clone of
`https://github.com/wojackbro/current_project` (branch `main`), folder `AI_project1`.
