"""The Q-network: a stacked (4, 84, 84) frame -> one Q-value per action.

The Nature DQN conv stack (see papers/deep_q_network_mnih2015/tutorial.md).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Maps a stacked (4, 84, 84) frame to one Q-value per action."""

    def __init__(self, n_actions: int, in_channels: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),  # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),           # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),           # 9x9   -> 7x7
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions),   # one Q-value per action; no activation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Inputs are pixels in [0, 255] (uint8 cast to float upstream). Normalize
        # here so both rollout and replay paths share one scaling point.
        x = x / 255.0
        return self.head(self.conv(x))   # (batch, n_actions)
