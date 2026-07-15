"""
Predictive MinMax with depth-cut L, width-cut K, and alpha-beta pruning.
The evaluator (Htrue) always scores from Black's (+1) perspective.
"""

import numpy as np
from othello import OthelloGame
from model import OthelloMLP


def predictive_minmax(game: OthelloGame, model: OthelloMLP,
                      L: int, K: int, epsilon: float = 0.0):
    """
    Return (best_move, best_value).

    Parameters
    ----------
    game   : current game state
    model  : MLP that maps board features → value in [-1, 1] for Black
    L      : depth limit (search at most L plies)
    K      : width limit (explore at most K children per node)
    epsilon: probability of returning a uniformly random legal move
    """
    if epsilon > 0 and np.random.random() < epsilon:
        moves = game.get_valid_moves()
        if moves:
            return moves[np.random.randint(len(moves))], 0.0

    def _search(state: OthelloGame, depth: int, alpha: float, beta: float):
        if state.game_over:
            return None, float(state.get_outcome())
        if depth == 0:
            return None, model.evaluate(state.board_to_features())

        moves = state.get_valid_moves()
        is_max = state.current_player == 1

        # width cut: keep only the K most promising moves
        if len(moves) > K:
            child_feats = []
            for m in moves:
                g = state.clone()
                g.make_move(m[0], m[1])
                child_feats.append(g.board_to_features())
            vals = model.evaluate_batch(child_feats)
            order = np.argsort(vals)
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
