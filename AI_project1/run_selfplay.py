"""
Simplified self-play training — pure self-play, eval vs heuristic.
Run directly: python run_selfplay.py
"""
from training import run_experiment, step_strategy
from training import self_play_game, ReplayBuffer, train_on_buffer, play_against_heuristic
from model import OthelloMLP
import torch, time, numpy as np

strategy = step_strategy([
    (0,  1, 3),  # iters 0-4:  shallow & fast
    (5,  2, 4),  # iters 5-9:  moderate
    (10, 3, 6),  # iters 10+:  enough depth to learn
])

model, metrics = run_experiment(
    strategy,
    n_iterations=25,
    games_per_iter=20,
    eval_every=5,
    eval_games=50,
    eval_L=3, eval_K=6,
    train_epochs=5,
    buffer_size=5000,
    train_with_heuristic=False,
    eval_vs_heuristic=True,
)

print(f"\nFinal vs heuristic: {metrics['win_rates'][-1]:.0%}")
print(f"Best vs heuristic:  {max(metrics['win_rates']):.0%}")
print("Win rates:", [f"{w:.0%}" for w in metrics['win_rates']])
