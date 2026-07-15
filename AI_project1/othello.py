"""
Othello (Reversi) game engine for a 6x6 board.
Two players: Black (+1, moves first) and White (-1).
"""

import numpy as np
from typing import List, Tuple, Optional


class OthelloGame:

    DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]

    def __init__(self, size: int = 6):
        self.size = size
        self.reset()

    def reset(self) -> np.ndarray:
        self.board = np.zeros((self.size, self.size), dtype=np.float32)
        mid = self.size // 2
        self.board[mid - 1][mid - 1] = -1   # White
        self.board[mid - 1][mid]     =  1   # Black
        self.board[mid]    [mid - 1] =  1   # Black
        self.board[mid]    [mid]     = -1   # White
        self.current_player = 1  # Black moves first
        self.game_over = False
        self.winner = 0
        self.move_history: List[Tuple[int, int, int]] = []
        return self.board.copy()

    def clone(self) -> "OthelloGame":
        g = OthelloGame.__new__(OthelloGame)
        g.size = self.size
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.game_over = self.game_over
        g.winner = self.winner
        g.move_history = list(self.move_history)
        return g

    # ── move logic ──────────────────────────────────────────────────

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def _get_flips(self, r: int, c: int, player: int) -> List[Tuple[int, int]]:
        if self.board[r][c] != 0:
            return []
        flips: List[Tuple[int, int]] = []
        for dr, dc in self.DIRECTIONS:
            line: List[Tuple[int, int]] = []
            nr, nc = r + dr, c + dc
            while self._in_bounds(nr, nc) and self.board[nr][nc] == -player:
                line.append((nr, nc))
                nr += dr
                nc += dc
            if line and self._in_bounds(nr, nc) and self.board[nr][nc] == player:
                flips.extend(line)
        return flips

    def get_valid_moves(self, player: Optional[int] = None) -> List[Tuple[int, int]]:
        if player is None:
            player = self.current_player
        moves = []
        for r in range(self.size):
            for c in range(self.size):
                if self._get_flips(r, c, player):
                    moves.append((r, c))
        return moves

    def make_move(self, r: int, c: int) -> None:
        player = self.current_player
        flips = self._get_flips(r, c, player)
        if not flips:
            raise ValueError(f"Invalid move ({r},{c}) for player {player}")

        self.board[r][c] = player
        for fr, fc in flips:
            self.board[fr][fc] = player
        self.move_history.append((r, c, player))

        self.current_player = -player
        if not self.get_valid_moves():
            self.current_player = player
            if not self.get_valid_moves():
                self._finalize()

    def _finalize(self):
        self.game_over = True
        black = int(np.sum(self.board == 1))
        white = int(np.sum(self.board == -1))
        if black > white:
            self.winner = 1
        elif white > black:
            self.winner = -1
        else:
            self.winner = 0

    # ── queries ─────────────────────────────────────────────────────

    def get_outcome(self) -> Optional[int]:
        """Return +1 (Black wins), -1 (White wins), 0 (draw), or None."""
        return self.winner if self.game_over else None

    def piece_count(self) -> Tuple[int, int]:
        return int(np.sum(self.board == 1)), int(np.sum(self.board == -1))

    def board_to_features(self) -> np.ndarray:
        """Flat float32 vector of length size*size + 1 (current player)."""
        return np.append(self.board.flatten(), self.current_player)

    # ── display ─────────────────────────────────────────────────────

    def __repr__(self):
        sym = {0: "·", 1: "B", -1: "W"}
        header = "  " + " ".join(str(i) for i in range(self.size))
        rows = [
            f"{r} " + " ".join(sym[int(self.board[r][c])] for c in range(self.size))
            for r in range(self.size)
        ]
        player = "Black" if self.current_player == 1 else "White"
        b, w = self.piece_count()
        status = f"Game Over (B:{b} W:{w})" if self.game_over else f"{player} to move"
        return header + "\n" + "\n".join(rows) + f"\n{status}"
