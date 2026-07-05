"""The Intrinsic Curiosity Module network (Pathak et al. 2017, arXiv:1705.05363).

Three coupled pieces over a *learned* feature space φ (not raw pixels):

  - encoder **φ**: a stacked (4, 84, 84) state -> a `feature_dim` vector. The same Nature-DQN
    conv torso as `ActorCriticNet`/`QNetwork`, but its own weights — ICM learns φ separately.
  - **inverse model**: from φ(sₜ) and φ(sₜ₊₁), predict the action aₜ. Trained to *succeed*; its
    loss is what shapes φ to keep only what the agent controls (immunizing curiosity against the
    "noisy-TV" trap — background/noise the agent can't affect is dropped from φ).
  - **forward model**: from φ(sₜ) and aₜ, predict φ̂(sₜ₊₁). Its *failure* — the prediction error
    ‖φ̂(sₜ₊₁) − φ(sₜ₊₁)‖² — is the curiosity (intrinsic) reward.

This module only computes features and the two heads' outputs; the reward/loss bookkeeping and
the optimizer live in `CuriosityModule` (see `module.py`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ICMNet(nn.Module):
    """Encoder φ + inverse model + forward model (no optimizer, no env)."""

    def __init__(self, n_actions: int, in_channels: int = 4, feature_dim: int = 512) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.feature_dim = feature_dim
        # φ: the Nature-DQN conv torso -> a feature_dim vector. Own weights (not the policy's).
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),  # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),           # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),           # 9x9   -> 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim), nn.ReLU(),
        )
        # Inverse: [φ(s), φ(s')] -> action logits. Self-supervised; label = the action taken.
        self.inverse = nn.Sequential(
            nn.Linear(2 * feature_dim, 256), nn.ReLU(),
            nn.Linear(256, n_actions),
        )
        # Forward: [φ(s), a_onehot] -> φ̂(s').
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + n_actions, 256), nn.ReLU(),
            nn.Linear(256, feature_dim),
        )

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        """φ(s): encode a batch of raw [0, 255] states into (B, feature_dim) features."""
        return self.encoder(states / 255.0)

    def inverse_logits(self, phi_s: torch.Tensor, phi_next: torch.Tensor) -> torch.Tensor:
        """Predicted action logits (B, n_actions) from the current & next features."""
        return self.inverse(torch.cat([phi_s, phi_next], dim=1))

    def predict_next(self, phi_s: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Forward model's φ̂(s') (B, feature_dim) from features + the action taken."""
        a_onehot = F.one_hot(actions, num_classes=self.n_actions).float()
        return self.forward_model(torch.cat([phi_s, a_onehot], dim=1))
