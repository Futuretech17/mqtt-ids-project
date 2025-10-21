"""
surrogate_arch.py
Defines the SurrogateMLP used as a differentiable substitute for the RF IDS model.

Architecture (matches saved checkpoint):
- Input layer: input_dim
- Hidden layer 1: 128 units
- Hidden layer 2: 64 units
- Output layer: 2 units (benign vs malicious)

Usage:
    from src.models.surrogate_arch import SurrogateMLP
    model = SurrogateMLP(input_dim=13)  # input_dim should match your feature vector length
"""

import torch
import torch.nn as nn

class SurrogateMLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 128, hidden2: int = 64, output_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),   # 👈 64 units to match checkpoint
            nn.ReLU(),
            nn.Linear(hidden2, output_dim)
        )

    def forward(self, x):
        return self.net(x)
