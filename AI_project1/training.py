"""
Self-play training loop, replay buffer, and evaluation utilities
for Predictive MinMax on Othello 6×6.

Training is pure self-play: both players use MinMax(s, Htrue, L, K)
(Black maximises, White minimises). After each game every visited
state is labelled with the final outcome z (from Black's perspective)
and the MLP is trained by supervised regression on these targets.
"""

import os
import pickle
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from minmax import predictive_minmax
from model import OthelloMLP
from othello import OthelloGame

# ── replay buffer ───────────────────────────────────────────────────


class ReplayBuffer:
    def __init__(self, max_size: int = 50_000):
        self.states = deque(maxlen=max_size)
        self.targets = deque(maxlen=max_size)

    def add_game(self, states: list, outcome: float):
        """Label every state of one game with the same final outcome."""
        for s in states:
            self.states.append(s)
            self.targets.append(outcome)

    def __len__(self):
        return len(self.states)

    def get_tensors(self):
        X = torch.FloatTensor(np.array(self.states))
        y = torch.FloatTensor(list(self.targets))
        return X, y


# ── TD(0) targets & EMA ─────────────────────────────────────────────


def compute_td0_targets(states: list, model: OthelloMLP, outcome: float) -> list:
    """Replace Monte-Carlo outcome labels with TD(0) targets.
    Each non-terminal state is labelled with V(s') from the current model,
    reducing variance compared to labelling everything with ±1.
    """
    targets = []
    model.eval()
    with torch.no_grad():
        for i in range(len(states)):
            if i == len(states) - 1:
                targets.append(outcome)
            else:
                targets.append(model.evaluate(states[i + 1]))
    return targets


def update_ema(ema_model: OthelloMLP, model: OthelloMLP, tau: float = 0.995):
    """Exponential moving average weight update for the target network."""
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(tau).add_(p.data, alpha=1.0 - tau)


# ── self-play game ──────────────────────────────────────────────────


def self_play_game(
    model: OthelloMLP,
    L: int,
    K: int,
    epsilon: float = 0.1,
    board_size: int = 6,
    heuristic_weight: float = 0.0,
) -> Tuple[list, float]:
    """
    Play one complete self-play game: BOTH sides use Predictive MinMax
    with the same model (Black maximises, White minimises).

    Returns (visited_states, outcome) where `outcome` is from Black's
    perspective (+1 Black wins, -1 White wins, 0 draw). During training
    every visited state is labelled with this same outcome.
    """
    game = OthelloGame(board_size)
    states: list = []

    while not game.game_over:
        states.append(game.board_to_features().copy())
        move, _ = predictive_minmax(game, model, L, K, epsilon=epsilon,
                                    heuristic_weight=heuristic_weight)
        if move is None:
            break
        game.make_move(move[0], move[1])

    outcome = game.get_outcome() or 0
    return states, outcome


# ── heuristic evaluator ─────────────────────────────────────────────


# Position weight matrix for 6x6 Othello from Black's perspective.
# High positive values favour the owning player.
_POSITION_WEIGHTS = np.array([
    [100, -20,  10,  10, -20, 100],
    [-20, -50,  -2,  -2, -50, -20],
    [ 10,  -2,   1,   1,  -2,  10],
    [ 10,  -2,   1,   1,  -2,  10],
    [-20, -50,  -2,  -2, -50, -20],
    [100, -20,  10,  10, -20, 100],
], dtype=np.float32)


def _heuristic_evaluate(game: OthelloGame) -> float:
    """Weighted positional evaluation from Black's perspective."""
    return float(np.sum(game.board * _POSITION_WEIGHTS))


def _heuristic_best_move(
    game: OthelloGame,
    epsilon: float = 0.0,
) -> Optional[Tuple[int, int]]:
    """Move selection using positional heuristic.
    
    With probability `epsilon`, picks a random legal move instead of the best,
    making the heuristic weaker — useful as a curriculum for the model.
    """
    moves = game.get_valid_moves()
    if not moves:
        return None
    if epsilon > 0 and np.random.random() < epsilon:
        return moves[np.random.randint(len(moves))]
    best_move = None
    is_max = game.current_player == 1
    best_score = -np.inf if is_max else np.inf
    for m in moves:
        g = game.clone()
        g.make_move(m[0], m[1])
        score = _heuristic_evaluate(g)
        if (is_max and score > best_score) or (not is_max and score < best_score):
            best_score = score
            best_move = m
    return best_move


# ── training game: model vs heuristic ────────────────────────────────


def self_play_game_vs_heuristic(
    model: OthelloMLP,
    L: int,
    K: int,
    model_plays_black: bool,
    epsilon: float = 0.1,
    heuristic_epsilon: float = 0.0,
    board_size: int = 6,
    heuristic_weight: float = 0.0,
) -> Tuple[list, float]:
    """
    Play one game: model (via MinMax) vs heuristic opponent.
    When `model_plays_black=True`, model is Black (+1), heuristic is White (-1).
    `heuristic_epsilon` controls how often the heuristic picks a random move
    (higher = weaker opponent, useful for curriculum training).

    Returns (visited_states, outcome) where `outcome` is from Black's
    perspective (+1 Black wins, -1 White wins, 0 draw).
    """
    game = OthelloGame(board_size)
    states: list = []

    while not game.game_over:
        states.append(game.board_to_features().copy())
        is_model_turn = (game.current_player == 1) == model_plays_black

        if is_model_turn:
            move, _ = predictive_minmax(game, model, L, K, epsilon=epsilon,
                                        heuristic_weight=heuristic_weight)
        else:
            move = _heuristic_best_move(game, epsilon=heuristic_epsilon)

        if move is None:
            break
        game.make_move(move[0], move[1])

    outcome = game.get_outcome() or 0
    return states, outcome


# ── training step ───────────────────────────────────────────────────


def train_on_buffer(
    model: OthelloMLP,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    epochs: int = 3,
    batch_size: int = 64,
    clip_grad_norm: Optional[float] = None,
) -> float:
    """One or more supervised passes over the replay buffer."""
    if len(buffer) < batch_size:
        return 0.0

    X, y = buffer.get_tensors()
    X, y = X.to(model.device), y.to(model.device)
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
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
            total_loss += loss.item()
            n += 1
    model.eval()
    return total_loss / max(n, 1)


# ── evaluation helpers ──────────────────────────────────────────────


def _score_counts(wins: int, draws: int, losses: int, n_games: int) -> dict:
    return {
        "win_rate": (wins + 0.5 * draws) / n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
    }


def _random_move(game: OthelloGame) -> Optional[Tuple[int, int]]:
    moves = game.get_valid_moves()
    return moves[np.random.randint(len(moves))] if moves else None


def _play_evaluation_games(
    first_policy: Callable[[OthelloGame], Optional[Tuple[int, int]]],
    second_policy: Callable[[OthelloGame], Optional[Tuple[int, int]]],
    n_games: int,
    board_size: int,
    track_first: bool = True,
    opening_random_plies: int = 0,
) -> dict:
    """
    Play `n_games` between two policies with alternating colors.

    The first policy is the tracked one when `track_first=True`.
    `opening_random_plies` plays random moves for both sides at the
    start of each game to decorrelate openings.
    Returns the tracked policy's win stats.
    """
    wins, draws, losses = 0, 0, 0

    for i in range(n_games):
        game = OthelloGame(board_size)
        # Alternate who gets Black to avoid color bias.
        first_is_black = (i % 2 == 0)

        ply = 0
        while not game.game_over:
            if ply < opening_random_plies:
                move = _random_move(game)
            else:
                if game.current_player == 1:  # Black to move
                    policy = first_policy if first_is_black else second_policy
                else:                         # White to move
                    policy = second_policy if first_is_black else first_policy
                move = policy(game)

            if move is None:
                break
            game.make_move(move[0], move[1])
            ply += 1

        outcome = game.get_outcome() or 0  # Black's perspective

        # Translate to the tracked policy's perspective.
        tracked_is_black = first_is_black if track_first else not first_is_black
        tracked_outcome = outcome if tracked_is_black else -outcome

        if tracked_outcome == 1:
            wins += 1
        elif tracked_outcome == 0:
            draws += 1
        else:
            losses += 1

    return _score_counts(wins, draws, losses, n_games)


# ── evaluation API: model vs random ─────────────────────────────────


def play_against_random(
    model: OthelloMLP,
    L: int,
    K: int,
    n_games: int = 30,
    board_size: int = 6,
    opening_random_plies: int = 0,
    heuristic_weight: float = 0.0,
) -> dict:
    """
    Evaluate model against a random player with alternating colors.
    ALWAYS uses search (epsilon=0.0) for evaluation.
    Returns the model's win stats.
    """

    def model_policy(g: OthelloGame):
        move, _ = predictive_minmax(g, model, L, K, epsilon=0.0,
                                    heuristic_weight=heuristic_weight)
        return move

    return _play_evaluation_games(
        first_policy=model_policy,
        second_policy=_random_move,
        n_games=n_games,
        board_size=board_size,
        track_first=True,
        opening_random_plies=opening_random_plies,
    )


# ── evaluation API: model vs heuristic ────────────────────────────────


def play_against_heuristic(
    model: OthelloMLP,
    L: int,
    K: int,
    n_games: int = 30,
    board_size: int = 6,
    opening_random_plies: int = 0,
    heuristic_weight: float = 0.0,
) -> dict:
    """
    Evaluate model against the fixed positional heuristic with alternating
    colors.  ALWAYS uses greedy search (epsilon=0.0) for evaluation.
    Returns the model's win stats.
    """

    def model_policy(g: OthelloGame):
        move, _ = predictive_minmax(g, model, L, K, epsilon=0.0,
                                    heuristic_weight=heuristic_weight)
        return move

    return _play_evaluation_games(
        first_policy=model_policy,
        second_policy=_heuristic_best_move,
        n_games=n_games,
        board_size=board_size,
        track_first=True,
        opening_random_plies=opening_random_plies,
    )


# ── model-vs-model (bootstrapping check) ────────────────────────────


def _snapshot_state_dict(model: OthelloMLP) -> Dict[str, torch.Tensor]:
    """Create a detached CPU copy of model weights."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _model_from_snapshot(
    snapshot: Dict[str, torch.Tensor], board_size: int
) -> OthelloMLP:
    """Instantiate a model and load a previously saved snapshot."""
    m = OthelloMLP(board_size=board_size)
    m.load_state_dict(snapshot)
    m.eval()
    return m


def play_model_vs_model(
    model_a: OthelloMLP,
    model_b: OthelloMLP,
    L: int,
    K: int,
    n_games: int = 30,
    board_size: int = 6,
    opening_random_plies: int = 0,
    heuristic_weight: float = 0.0,
) -> dict:
    """
    Evaluate model_a against model_b with alternating colors.
    Returns model_a's win stats.
    """

    def a_policy(g: OthelloGame):
        move, _ = predictive_minmax(g, model_a, L, K, epsilon=0.0,
                                    heuristic_weight=heuristic_weight)
        return move

    def b_policy(g: OthelloGame):
        move, _ = predictive_minmax(g, model_b, L, K, epsilon=0.0,
                                    heuristic_weight=heuristic_weight)
        return move

    return _play_evaluation_games(
        first_policy=a_policy,
        second_policy=b_policy,
        n_games=n_games,
        board_size=board_size,
        track_first=True,
        opening_random_plies=opening_random_plies,
    )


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


def log_strategy(
    L_base: float,
    K_base: float,
    L_scale: float,
    K_scale: float,
    L_max: int = 5,
    K_max: int = 10,
):
    """L and K grow logarithmically with iteration number."""

    def fn(t):
        L = min(L_max, int(L_base + L_scale * np.log1p(t)))
        K = min(K_max, int(K_base + K_scale * np.log1p(t)))
        return max(1, L), max(2, K)

    fn.__name__ = f"Log(L:{L_base}+{L_scale}·ln, K:{K_base}+{K_scale}·ln)"
    return fn


# ── pre-training on heuristic games ─────────────────────────────────


def pretrain_from_heuristic_games(
    n_games: int = 5000,
    board_size: int = 6,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    heuristic_epsilon: float = 0.1,
    target_type: str = "outcome",
    verbose: bool = True,
    checkpoint_dir: Optional[str] = None,
) -> OthelloMLP:
    """Pre-train an MLP on heuristic-vs-heuristic games.

    Plays `n_games` where both sides use the positional heuristic
    (with `heuristic_epsilon` random-move probability for diversity),
    records all states, and trains the MLP via MSE regression.

    Parameters
    ----------
    target_type : "outcome" or "heuristic_value"
        - "outcome": label every state with the final game outcome (±1, 0).
        - "heuristic_value": label each state with `tanh(heuristic_eval / 200)`
          of the current position.  Teaches the model to directly approximate
          the heuristic's positional evaluation function.
    checkpoint_dir : optional str
        If provided, saves/loads the pretrained model to/from
        `checkpoint_dir/pretrained.pt` so that pretraining can be resumed
        without re-generating heuristic games.
    """
    model = OthelloMLP(board_size=board_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    buffer = ReplayBuffer(max_size=n_games * 40)

    # ── Checkpoint resume ──────────────────────────────────────────
    ckpt_path = None
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, "pretrained.pt")
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=model.device)
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            if verbose:
                print(f"  Loaded pretrained checkpoint (iters={state.get('n_games', '?')})")
            return model

    for i in range(n_games):
        game = OthelloGame(board_size)
        states: list = []
        targets: list = [] if target_type == "heuristic_value" else None
        while not game.game_over:
            if target_type == "heuristic_value":
                val = _heuristic_evaluate(game)
                targets.append(float(np.tanh(val / 200.0)))
            states.append(game.board_to_features().copy())
            move = _heuristic_best_move(game, epsilon=heuristic_epsilon)
            if move is None:
                break
            game.make_move(move[0], move[1])

        if target_type == "outcome":
            outcome = game.get_outcome() or 0
            buffer.add_game(states, outcome)
        else:
            for s, t in zip(states, targets):
                buffer.states.append(s)
                buffer.targets.append(t)

    loss = train_on_buffer(model, optimizer, buffer, epochs=epochs, batch_size=batch_size)
    if verbose:
        print(f"Pre-trained on {n_games} heuristic games (final loss={loss:.4f})")

    # ── Save checkpoint ────────────────────────────────────────────
    if ckpt_path is not None:
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "n_games": n_games,
            "loss": loss,
        }, ckpt_path)
        if verbose:
            print(f"  Saved pretrained checkpoint to {ckpt_path}")

    return model


# ── main experiment runner ──────────────────────────────────────────


def run_experiment(
    strategy_fn: Callable,
    n_iterations: int = 60,
    games_per_iter: int = 10,
    eval_every: int = 5,
    eval_games: int = 30,
    eval_L: int = 3,
    eval_K: int = 6,
    eval_use_ema: bool = False,
    eval_opening_random_plies: int = 0,
    board_size: int = 6,
    epsilon: float = 0.1,
    lr: float = 1e-3,
    lr_min: float = 1e-5,
    buffer_size: int = 20_000,
    train_epochs: int = 3,
    batch_size: int = 64,
    frozen_eval_lag: Optional[int] = 10,
    frozen_eval_games: Optional[int] = None,
    train_with_heuristic: bool = False,
    eval_vs_heuristic: Optional[bool] = None,
    heuristic_epsilon_init: float = 0.0,
    heuristic_epsilon_final: float = 0.0,
    heuristic_epsilon_decay_iters: int = 0,
    pretrained_model: Optional[OthelloMLP] = None,
    n_heuristic_buffer_games: int = 0,
    heuristic_epsilon: float = 0.15,
    heuristic_weight: float = 0.0,
    checkpoint_dir: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42,
    use_td: bool = False,
    ema_tau: float = 0.995,
    weight_decay: float = 1e-4,
    clip_grad_norm: Optional[float] = 1.0,
    mc_dropout_samples: int = 0,
) -> Tuple[OthelloMLP, Dict]:
    """
    Full training loop for one strategy.

    When `train_with_heuristic=False` (default):
      Self-play: both sides use the model via MinMax.
    When `train_with_heuristic=True`:
      The model plays against a positional heuristic (colors alternate).
      Use `heuristic_epsilon_init`, `heuristic_epsilon_final`, and
      `heuristic_epsilon_decay_iters` to create a curriculum: start with
      a weak heuristic (high random-move probability) and gradually
      strengthen it, so the model gets positive training signal early
      and must improve to keep winning.

    Pipeline per iteration:
      1. Play `games_per_iter` games (model vs opponent).
      2. Store (state, outcome) pairs in the replay buffer.
      3. Train the MLP by supervised regression on the buffer.
      4. After training, update EMA target network.
      5. Step the cosine-annealing LR scheduler.
      6. Every `eval_every` iterations: evaluate vs the opponent
         (random or heuristic, depending on mode) and (when available)
         vs a frozen checkpoint from `frozen_eval_lag` iters ago.

    The default configuration follows the Homework 1 recipe exactly:
    pure self-play and Monte-Carlo targets equal to the final game outcome z
    (use_td=False).  Target networks, TD targets, EMA weights and MC Dropout
    are optional extras and are disabled by default.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = pretrained_model if pretrained_model is not None else OthelloMLP(board_size=board_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_iterations, eta_min=lr_min,
    )
    buffer = ReplayBuffer(max_size=buffer_size)

    # ── EMA target network ─────────────────────────────────────────
    ema_model = OthelloMLP(board_size=board_size)
    ema_model.load_state_dict(model.state_dict())

    metrics: Dict[str, list] = {
        "win_rates": [],
        "eval_iters": [],
        "frozen_win_rates": [],
        "frozen_eval_iters": [],
        "losses": [],
        "game_lengths": [],
        "outcome_counts": [],  # (Black wins, draws, White wins) per iter
        "L_values": [],
        "K_values": [],
    }

    if frozen_eval_games is None:
        frozen_eval_games = eval_games
    if eval_vs_heuristic is None:
        eval_vs_heuristic = train_with_heuristic

    checkpoints: Dict[int, Dict[str, torch.Tensor]] = {0: _snapshot_state_dict(model)}

    # ── Checkpoint resume ──────────────────────────────────────────
    start_iter = 0
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        safe_name = strategy_fn.__name__.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        ckpt_path = os.path.join(checkpoint_dir, f"{safe_name}.pkl")
        if os.path.exists(ckpt_path):
            with open(ckpt_path, "rb") as f:
                ckpt = pickle.load(f)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scheduler_state" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            else:
                scheduler.last_epoch = ckpt["iteration"] + 1
            if "ema_state" in ckpt:
                ema_model.load_state_dict(ckpt["ema_state"])
            buffer = ckpt["buffer"]
            metrics = ckpt["metrics"]
            checkpoints = ckpt["checkpoints"]
            start_iter = ckpt["iteration"] + 1
            if verbose:
                print(f"  Resumed from iteration {start_iter}")

    # Pre-fill buffer with heuristic-vs-heuristic games for stability
    if start_iter == 0 and n_heuristic_buffer_games > 0:
        for i in range(n_heuristic_buffer_games):
            game = OthelloGame(board_size)
            states: list = []
            while not game.game_over:
                states.append(game.board_to_features().copy())
                move = _heuristic_best_move(game, epsilon=heuristic_epsilon)
                if move is None:
                    break
                game.make_move(move[0], move[1])
            outcome = game.get_outcome() or 0
            buffer.add_game(states, outcome)

    for t in range(start_iter, n_iterations):
        L, K = strategy_fn(t)
        metrics["L_values"].append(L)
        metrics["K_values"].append(K)

        # heuristic epsilon schedule: linear decay from init to final
        if heuristic_epsilon_decay_iters > 0 and t < heuristic_epsilon_decay_iters:
            frac = t / max(heuristic_epsilon_decay_iters - 1, 1)
            heuristic_eps = heuristic_epsilon_init + (heuristic_epsilon_final - heuristic_epsilon_init) * frac
        else:
            heuristic_eps = heuristic_epsilon_final

        iter_lengths = []
        w, d, lo = 0, 0, 0  # Black wins, draws, White wins (games)
        if train_with_heuristic:
            for i in range(games_per_iter):
                states, outcome = self_play_game_vs_heuristic(
                    model, L, K, model_plays_black=(i % 2 == 0),
                    epsilon=epsilon, heuristic_epsilon=heuristic_eps,
                    board_size=board_size,
                    heuristic_weight=heuristic_weight,
                )
                # ── TD(0) targets ───────────────────────────────────
                if use_td:
                    targets = compute_td0_targets(states, model, outcome)
                    for s, tgt in zip(states, targets):
                        buffer.states.append(s)
                        buffer.targets.append(tgt)
                else:
                    buffer.add_game(states, outcome)
                iter_lengths.append(len(states))
                if outcome == 1:
                    w += 1
                elif outcome == 0:
                    d += 1
                else:
                    lo += 1
        else:
            for _ in range(games_per_iter):
                states, outcome = self_play_game(
                    model, L, K, epsilon=epsilon, board_size=board_size,
                    heuristic_weight=heuristic_weight,
                )
                # ── TD(0) targets ───────────────────────────────────
                if use_td:
                    targets = compute_td0_targets(states, model, outcome)
                    for s, tgt in zip(states, targets):
                        buffer.states.append(s)
                        buffer.targets.append(tgt)
                else:
                    buffer.add_game(states, outcome)
                iter_lengths.append(len(states))
                if outcome == 1:
                    w += 1
                elif outcome == 0:
                    d += 1
                else:
                    lo += 1

        loss = train_on_buffer(
            model,
            optimizer,
            buffer,
            epochs=train_epochs,
            batch_size=batch_size,
            clip_grad_norm=clip_grad_norm,
        )

        # ── EMA update & LR step ────────────────────────────────────
        update_ema(ema_model, model, tau=ema_tau)
        scheduler.step()

        metrics["losses"].append(loss)
        metrics["game_lengths"].append(np.mean(iter_lengths))
        metrics["outcome_counts"].append((w, d, lo))

        checkpoints[t + 1] = _snapshot_state_dict(model)

        if (t + 1) % eval_every == 0:
            eval_msgs = []

            # Evaluate the model H_true that was actually trained.
            eval_model = ema_model if eval_use_ema else model
            old_mc = eval_model.mc_dropout_samples
            eval_model.mc_dropout_samples = mc_dropout_samples

            # Evaluation: model vs opponent
            if eval_vs_heuristic:
                eval_result = play_against_heuristic(
                    eval_model,
                    eval_L,
                    eval_K,
                    n_games=eval_games,
                    board_size=board_size,
                    opening_random_plies=eval_opening_random_plies,
                    heuristic_weight=heuristic_weight,
                )
                label = "vs heuristic"
            else:
                eval_result = play_against_random(
                    eval_model,
                    eval_L,
                    eval_K,
                    n_games=eval_games,
                    board_size=board_size,
                    opening_random_plies=eval_opening_random_plies,
                    heuristic_weight=heuristic_weight,
                )
                label = "vs random"
            eval_model.mc_dropout_samples = old_mc
            metrics["win_rates"].append(eval_result["win_rate"])
            metrics["eval_iters"].append(t + 1)
            eval_msgs.append(
                f"{label}: {eval_result['win_rate']:.0%} "
                f"(W{eval_result['wins']} D{eval_result['draws']} L{eval_result['losses']})"
            )

            # Bootstrapping check: current vs frozen snapshot
            if (
                frozen_eval_lag is not None
                and frozen_eval_lag > 0
                and (t + 1) >= frozen_eval_lag
            ):
                ref_iter = (t + 1) - frozen_eval_lag
                ref_snapshot = checkpoints.get(ref_iter)
                if ref_snapshot is not None:
                    frozen_model = _model_from_snapshot(
                        ref_snapshot, board_size=board_size
                    )
                    frozen_model.mc_dropout_samples = mc_dropout_samples
                    frozen_result = play_model_vs_model(
                        eval_model,
                        frozen_model,
                        eval_L,
                        eval_K,
                        n_games=frozen_eval_games,
                        board_size=board_size,
                        opening_random_plies=eval_opening_random_plies,
                        heuristic_weight=heuristic_weight,
                    )
                    frozen_model.mc_dropout_samples = 0
                    metrics["frozen_win_rates"].append(frozen_result["win_rate"])
                    metrics["frozen_eval_iters"].append(t + 1)
                    eval_msgs.append(
                        f"vs t-{frozen_eval_lag}: {frozen_result['win_rate']:.0%} "
                        f"(W{frozen_result['wins']} D{frozen_result['draws']} L{frozen_result['losses']})"
                    )

            if verbose:
                msg = f"  iter {t + 1:3d} | L={L} K={K} | loss={loss:.4f}"
                if eval_msgs:
                    msg += " | " + " | ".join(eval_msgs)
                print(msg)
        elif verbose and (t + 1) % 10 == 0:
            print(f"  iter {t + 1:3d} | L={L} K={K} | loss={loss:.4f}")

        # ── Save checkpoint after every iteration ───────────────────
        if checkpoint_dir is not None:
            ckpt = {
                "iteration": t,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "ema_state": ema_model.state_dict(),
                "buffer": buffer,
                "metrics": metrics,
                "checkpoints": checkpoints,
            }
            safe_name = strategy_fn.__name__.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
            ckpt_path = os.path.join(checkpoint_dir, f"{safe_name}.pkl")
            with open(ckpt_path, "wb") as f:
                pickle.dump(ckpt, f)

    return model, metrics