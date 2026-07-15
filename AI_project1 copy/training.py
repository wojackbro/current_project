"""
Self-play training loop, replay buffer, and evaluation utilities
for Predictive MinMax on Othello 6×6.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from collections import deque
from typing import Callable, Tuple, List, Dict

from othello import OthelloGame
from model import OthelloMLP
from minmax import predictive_minmax


# ── replay buffer ───────────────────────────────────────────────────

class ReplayBuffer:

    def __init__(self, max_size: int = 50_000):
        self.states = deque(maxlen=max_size)
        self.targets = deque(maxlen=max_size)

    def add_game(self, states: list, outcome: float):
        for s in states:
            self.states.append(s)
            self.targets.append(outcome)

    def __len__(self):
        return len(self.states)

    def get_tensors(self):
        X = torch.FloatTensor(np.array(self.states))
        y = torch.FloatTensor(list(self.targets))
        return X, y


# ── self-play ───────────────────────────────────────────────────────

def self_play_game(model: OthelloMLP, L: int, K: int,
                   epsilon: float = 0.1, board_size: int = 6):
    """
    Play one complete game via Predictive MinMax self-play.
    Returns (visited_states, outcome_from_blacks_perspective).
    """
    game = OthelloGame(board_size)
    states: list = []

    while not game.game_over:
        states.append(game.board_to_features().copy())
        move, _ = predictive_minmax(game, model, L, K, epsilon=epsilon)
        if move is None:
            break
        game.make_move(move[0], move[1])

    outcome = game.get_outcome()
    return states, outcome if outcome is not None else 0


# ── training step ───────────────────────────────────────────────────

def train_on_buffer(model: OthelloMLP, optimizer: torch.optim.Optimizer,
                    buffer: ReplayBuffer,
                    epochs: int = 3, batch_size: int = 64) -> float:
    if len(buffer) < batch_size:
        return 0.0

    X, y = buffer.get_tensors()
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()

    model.train()
    total_loss, n = 0.0, 0
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
    model.eval()
    return total_loss / max(n, 1)


# ── evaluation vs random ───────────────────────────────────────────

def play_against_random(model: OthelloMLP, L: int, K: int,
                        n_games: int = 30, board_size: int = 6) -> dict:
    """
    Returns dict with 'win_rate', 'wins', 'draws', 'losses'.
    Model alternates playing Black / White.
    """
    wins, draws, losses = 0, 0, 0

    for i in range(n_games):
        game = OthelloGame(board_size)
        model_is_black = (i % 2 == 0)

        while not game.game_over:
            is_model_turn = (game.current_player == 1) == model_is_black
            if is_model_turn:
                move, _ = predictive_minmax(game, model, L, K, epsilon=0.0)
            else:
                moves = game.get_valid_moves()
                move = moves[np.random.randint(len(moves))]
            if move is None:
                break
            game.make_move(move[0], move[1])

        outcome = game.get_outcome() or 0
        model_outcome = outcome if model_is_black else -outcome

        if model_outcome == 1:
            wins += 1
        elif model_outcome == 0:
            draws += 1
        else:
            losses += 1

    return {
        "win_rate": (wins + 0.5 * draws) / n_games,
        "wins": wins, "draws": draws, "losses": losses,
    }


# ── strategy definitions ───────────────────────────────────────────

def constant_strategy(L0: int, K0: int):
    """Always return the same L, K."""
    def fn(t):
        return L0, K0
    fn.__name__ = f"Constant(L={L0},K={K0})"
    return fn


def linear_strategy(L_min: int, L_max: int, K_min: int, K_max: int, T: int):
    """Linearly ramp L and K from min to max over T iterations."""
    def fn(t):
        frac = min(t / max(T - 1, 1), 1.0)
        L = int(round(L_min + (L_max - L_min) * frac))
        K = int(round(K_min + (K_max - K_min) * frac))
        return L, K
    fn.__name__ = f"Linear(L:{L_min}→{L_max},K:{K_min}→{K_max})"
    return fn


def step_strategy(steps: List[Tuple[int, int, int]]):
    """
    Step schedule: list of (threshold_iter, L, K).
    Sorted ascending by threshold.
    """
    steps = sorted(steps, key=lambda x: x[0])
    def fn(t):
        for threshold, L, K in reversed(steps):
            if t >= threshold:
                return L, K
        return steps[0][1], steps[0][2]
    desc = " → ".join(f"@{th}:({L},{K})" for th, L, K in steps)
    fn.__name__ = f"Step({desc})"
    return fn


def log_strategy(L_base: float, K_base: float,
                 L_scale: float, K_scale: float,
                 L_max: int = 5, K_max: int = 10):
    """L and K grow logarithmically with iteration number."""
    def fn(t):
        L = min(L_max, int(L_base + L_scale * np.log1p(t)))
        K = min(K_max, int(K_base + K_scale * np.log1p(t)))
        return max(1, L), max(2, K)
    fn.__name__ = f"Log(L:{L_base}+{L_scale}·ln, K:{K_base}+{K_scale}·ln)"
    return fn


# ── main experiment runner ──────────────────────────────────────────

def run_experiment(strategy_fn: Callable,
                   n_iterations: int = 60,
                   games_per_iter: int = 10,
                   eval_every: int = 5,
                   eval_games: int = 30,
                   eval_L: int = 3,
                   eval_K: int = 6,
                   board_size: int = 6,
                   epsilon: float = 0.1,
                   lr: float = 1e-3,
                   buffer_size: int = 50_000,
                   train_epochs: int = 3,
                   batch_size: int = 64,
                   verbose: bool = True,
                   seed: int = 42) -> Tuple[OthelloMLP, Dict]:
    """
    Full training loop for one strategy.

    Returns (trained_model, metrics_dict).
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = OthelloMLP(board_size=board_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    buffer = ReplayBuffer(max_size=buffer_size)

    metrics: Dict[str, list] = {
        "win_rates": [], "eval_iters": [],
        "losses": [], "game_lengths": [],
        "L_values": [], "K_values": [],
        "outcome_counts": [],   # (wins, draws, losses) per iter
    }

    for t in range(n_iterations):
        L, K = strategy_fn(t)
        metrics["L_values"].append(L)
        metrics["K_values"].append(K)

        iter_lengths = []
        w, d, lo = 0, 0, 0
        for _ in range(games_per_iter):
            states, outcome = self_play_game(
                model, L, K, epsilon=epsilon, board_size=board_size
            )
            buffer.add_game(states, outcome)
            iter_lengths.append(len(states))
            if outcome == 1:
                w += 1
            elif outcome == 0:
                d += 1
            else:
                lo += 1

        loss = train_on_buffer(
            model, optimizer, buffer,
            epochs=train_epochs, batch_size=batch_size,
        )

        metrics["losses"].append(loss)
        metrics["game_lengths"].append(np.mean(iter_lengths))
        metrics["outcome_counts"].append((w, d, lo))

        if (t + 1) % eval_every == 0:
            result = play_against_random(
                model, eval_L, eval_K,
                n_games=eval_games, board_size=board_size,
            )
            metrics["win_rates"].append(result["win_rate"])
            metrics["eval_iters"].append(t + 1)
            if verbose:
                print(
                    f"  iter {t+1:3d} | L={L} K={K} | "
                    f"loss={loss:.4f} | vs random: {result['win_rate']:.0%} "
                    f"(W{result['wins']} D{result['draws']} L{result['losses']})"
                )
        elif verbose and (t + 1) % 10 == 0:
            print(f"  iter {t+1:3d} | L={L} K={K} | loss={loss:.4f}")

    return model, metrics
