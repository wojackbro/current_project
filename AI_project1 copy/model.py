"""
MLP evaluator (Htrue) for Othello board positions.
Outputs a scalar in [-1, +1] from Black's perspective.
"""

import numpy as np
import torch
import torch.nn as nn


class OthelloMLP(nn.Module):

    def __init__(self, board_size: int = 6,
                 hidden_sizes: tuple = (128, 64, 32),
                 dropout: float = 0.1):
        super().__init__()
        input_size = board_size * board_size
        layers: list = []
        prev = input_size
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def evaluate(self, features: np.ndarray) -> float:
        self.eval()
        x = torch.FloatTensor(features).unsqueeze(0)
        return self.forward(x).item()

    @torch.no_grad()
    def evaluate_batch(self, features_list) -> np.ndarray:
        self.eval()
        x = torch.FloatTensor(np.array(features_list))
        return self.forward(x).numpy()
