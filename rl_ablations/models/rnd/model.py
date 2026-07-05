"""The RND networks: a frozen random **target** and a trained **predictor** (Burda et al. 2019).

Both map a (whitened) stacked-frame observation to a `feature_dim` embedding through the same
Nature-DQN conv torso. The **target** is randomly initialized and *frozen forever* — it's an
arbitrary fixed function of the state. The **predictor** is trained to reproduce the target's
output on the states the agent actually visits, so its leftover error `‖predictor − target‖²` is
large on novel states (never fit) and small on familiar ones (fit repeatedly) — a pure novelty
signal, with no next-state prediction to saturate or noisy-TV to get stuck on (unlike ICM).

The predictor is deliberately a bit deeper than the target (extra MLP head), as in the paper, so
it has the capacity to match the fixed target where it's been trained. Inputs are already
observation-normalized (see `models/normalization.RunningMeanStd`), so — unlike `ActorCriticNet`
— there is no `/255` here.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_torso(in_channels: int, feature_dim: int) -> nn.Sequential:
    """The Nature-DQN conv stack -> a feature_dim vector (no input scaling; obs are pre-whitened)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),  # 84x84 -> 20x20
        nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),           # 20x20 -> 9x9
        nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),           # 9x9   -> 7x7
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, feature_dim),
    )


class RNDNetworks(nn.Module):
    """A frozen random target + a trainable predictor over the same conv torso."""

    def __init__(self, in_channels: int = 4, feature_dim: int = 512) -> None:
        super().__init__()
        self.target = _conv_torso(in_channels, feature_dim)          # randomly initialized...
        self.predictor = nn.Sequential(                              # ...and chased by this:
            _conv_torso(in_channels, feature_dim), nn.ReLU(),
            nn.Linear(feature_dim, feature_dim), nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)                          # FROZEN — never trained

    def target_features(self, obs: torch.Tensor) -> torch.Tensor:
        """The fixed random embedding f(s) — always under no-grad in practice (the target is frozen)."""
        return self.target(obs)

    def predicted_features(self, obs: torch.Tensor) -> torch.Tensor:
        """The predictor's f̂(s), trained to match `target_features`."""
        return self.predictor(obs)
