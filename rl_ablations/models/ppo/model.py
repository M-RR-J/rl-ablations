"""The actor-critic network: a stacked (4, 84, 84) frame -> policy logits + state value.

The same Nature-DQN conv torso as `QNetwork` (see papers/deep_q_network_mnih2015), but with
a shared 512-unit body feeding **two heads**: a policy head (one logit per action, for the
categorical π) and a value head (a single V(s) baseline). PPO trains both from one rollout.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ActorCriticNet(nn.Module):
    """Shared conv torso -> (policy logits [n_actions], value [scalar])."""

    def __init__(self, n_actions: int, in_channels: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),  # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),           # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),           # 9x9   -> 7x7
            nn.Flatten(),
        )
        self.body = nn.Sequential(nn.Linear(64 * 7 * 7, 512), nn.ReLU())
        self.policy = nn.Linear(512, n_actions)   # one logit per action
        self.value = nn.Linear(512, 1)            # state-value baseline

    @property
    def n_actions(self) -> int:
        """The action-space size (the policy head's width) — lets collaborators (e.g. the ICM)
        size themselves from the shared net without re-plumbing the env."""
        return self.policy.out_features

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The shared 512-d body feature h(s) that both heads read — the policy's *learned*
        representation. Exposed so a curiosity module (RND-on-features) can measure novelty in this
        control-relevant space instead of on raw pixels. Same /255 scaling as `forward`, so callers
        pass raw observations; callers that must not train the encoder should `.detach()` the result."""
        return self.body(self.conv(x / 255.0))

    @property
    def feature_dim(self) -> int:
        """Width of the shared body feature `encode` returns (512) — lets a collaborator size its
        input without hard-coding the torso geometry."""
        return self.body[0].out_features

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Inputs are pixels in [0, 255] (uint8 cast to float upstream); normalize here so
        # rollout and update paths share one scaling point.
        h = self.encode(x)
        return self.policy(h), self.value(h).squeeze(dim=-1)   # logits (B, A), value (B,)
