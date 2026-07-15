"""
Predictive MinMax with depth-cut L, width-cut K, and alpha-beta pruning.
The evaluator (Htrue) always scores from Black's (+1) perspective.

Supports blending the MLP evaluation with the heuristic positional score
at leaf nodes (`heuristic_weight`).  A weight of 0.0 = pure MLP,
1.0 = pure heuristic, 0.3 = 30 % heuristic + 70 % MLP.
"""

import numpy as np
from othello import OthelloGame
from model import OthelloMLP

# Position-weight matrix for 6×6 Othello (from Black's perspective)
_POSITION_WEIGHTS = np.array([
    [100, -20,  10,  10, -20, 100],
    [-20, -50,  -2,  -2, -50, -20],
    [ 10,  -2,   1,   1,  -2,  10],
    [ 10,  -2,   1,   1,  -2,  10],
    [-20, -50,  -2,  -2, -50, -20],
    [100, -20,  10,  10, -20, 100],
], dtype=np.float32)


def _heuristic_evaluate(game: OthelloGame) -> float:
    """Weighted positional heuristic, ≈ 1-ply evaluation."""
    return float(np.sum(game.board * _POSITION_WEIGHTS))


def _normalized_heuristic(game: OthelloGame) -> float:
    """Heuristic score squashed to [-1, +1] via tanh."""
    return float(np.tanh(_heuristic_evaluate(game) / 200.0))


def _blended_evaluate(game: OthelloGame, model: OthelloMLP,
                      heuristic_weight: float) -> float:
    """Blend MLP evaluation with positional heuristic (single state)."""
    val = model.evaluate(game.board_to_features())
    if heuristic_weight > 0:
        h_val = _normalized_heuristic(game)
        val = (1.0 - heuristic_weight) * val + heuristic_weight * h_val
    return val


def _blended_evaluate_batch(games: list, model: OthelloMLP,
                            heuristic_weight: float) -> np.ndarray:
    """Batched blend for width-cut move ordering."""
    feats = np.array([g.board_to_features() for g in games])
    vals = model.evaluate_batch(feats)
    if heuristic_weight > 0:
        h_vals = np.array([_normalized_heuristic(g) for g in games])
        vals = (1.0 - heuristic_weight) * vals + heuristic_weight * h_vals
    return vals


def predictive_minmax(game: OthelloGame, model: OthelloMLP,
                      L: int, K: int, epsilon: float = 0.0,
                      heuristic_weight: float = 0.0):
    """
    Return (best_move, best_value).

    Parameters
    ----------
    game             : current game state
    model            : MLP that maps board features → value in [-1, 1] for Black
    L                : depth limit (search at most L plies)
    K                : width limit (explore at most K children per node)
    epsilon          : probability of returning a uniformly random legal move
    heuristic_weight : blend factor at leaf nodes (0 = pure MLP, 1 = pure heuristic)
    """
    if epsilon > 0 and np.random.random() < epsilon:
        moves = game.get_valid_moves()
        if moves:
            return moves[np.random.randint(len(moves))], 0.0

    def _search(state: OthelloGame, depth: int, alpha: float, beta: float):
        if state.game_over:
            return None, float(state.get_outcome())
        if depth == 0:
            return None, _blended_evaluate(state, model, heuristic_weight)

        moves = state.get_valid_moves()
        is_max = state.current_player == 1

        # width cut: keep only the K most promising moves (batched eval)
        if len(moves) > K:
            child_states = []
            for m in moves:
                g = state.clone()
                g.make_move(m[0], m[1])
                child_states.append(g)
            child_vals = _blended_evaluate_batch(
                child_states, model, heuristic_weight)
            order = np.argsort(child_vals)
            if is_max:
                order = order[::-1]
            moves = [moves[i] for i in order[:K]]

        best_move = None

        if is_max:
            best_val = -np.inf
            for m in moves:
                g = state.clone()
                g.make_move(m[0], m[1])
                _, val = _search(g, depth - 1, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_move = m
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
        else:
            best_val = np.inf
            for m in moves:
                g = state.clone()
                g.make_move(m[0], m[1])
                _, val = _search(g, depth - 1, alpha, beta)
                if val < best_val:
                    best_val = val
                    best_move = m
                beta = min(beta, val)
                if beta <= alpha:
                    break

        return best_move, best_val

    return _search(game, L, -np.inf, np.inf)
