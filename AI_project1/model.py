"""
Residual MLP evaluator (Htrue) for Othello.
Outputs a scalar in [-1, +1] from Black's perspective.
Uses GPU if available.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return F.relu(x + self.net(x))


class OthelloMLP(nn.Module):

    def __init__(self, board_size: int = 6,
                 hidden_size: int = 192,
                 num_blocks: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        input_size = board_size * board_size + 1
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_size, dropout) for _ in range(num_blocks)
        ])
        self.output = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Tanh(),
        )
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.device.type == "cuda":
                torch.zeros(1).to(self.device)  # test CUDA actually works
        except:
            self.device = torch.device("cpu")
        self.to(self.device)
        self.mc_dropout_samples = 0  # MC Dropout samples; 0 = disabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.blocks(x)
        return self.output(x).squeeze(-1)

    @torch.no_grad()
    def evaluate(self, features: np.ndarray) -> float:
        if self.mc_dropout_samples > 0:
            return self.evaluate_mc(features, self.mc_dropout_samples)
        self.eval()
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        return self.forward(x).item()

    @torch.no_grad()
    def evaluate_batch(self, features_list) -> np.ndarray:
        if self.mc_dropout_samples > 0:
            return self.evaluate_batch_mc(features_list, self.mc_dropout_samples)
        self.eval()
        x = torch.FloatTensor(np.array(features_list)).to(self.device)
        return self.forward(x).cpu().numpy()

    @torch.no_grad()
    def evaluate_mc(self, features: np.ndarray, n_samples: int = 20) -> float:
        """Monte Carlo Dropout evaluation — averages n_samples forward passes
        with dropout enabled for uncertainty-aware predictions."""
        self.train()
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        preds = torch.cat([self.forward(x) for _ in range(n_samples)])
        self.eval()
        return preds.mean().item()

    @torch.no_grad()
    def evaluate_batch_mc(self, features_list, n_samples: int = 10) -> np.ndarray:
        """Batch MC Dropout evaluation."""
        self.train()
        x = torch.FloatTensor(np.array(features_list)).to(self.device)
        all_preds = []
        for _ in range(n_samples):
            all_preds.append(self.forward(x))
        self.eval()
        return torch.stack(all_preds).mean(dim=0).cpu().numpy()
