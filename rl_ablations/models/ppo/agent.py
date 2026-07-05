"""The PPO policy agent — a stochastic actor over an `ActorCriticNet`.

`PolicyAgent` owns the net used both to **act** and (shared with `PPOLearner`) to **learn**.
As a stochastic policy it *samples* from the categorical π:

  - `act(states)` — sampled actions for all N envs plus their log-probs and value estimates
    (a `PPOActionBatch`); this is what `OnPolicyStrategy` calls each collection step, and what
    evaluation calls with a batch of one.
  - `bootstrap_values(states)` — V(s) for the states after the last rollout step (GAE bootstrap).

The net is shared with the learner (same object, same process), so the learner's updates are
exactly what the agent acts with next — no weight broadcast on-policy.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch.distributions import Categorical

from rl_factory.data_classes import Agent
from rl_factory.data_classes import AgentConfig
from rl_ablations.models.ppo.model import ActorCriticNet
from rl_factory.data_classes.weights import StateDict

if TYPE_CHECKING:  # only a type hint — avoids importing gym at runtime
    from gym.spaces import Discrete


class PPOActionBatch(NamedTuple):
    """PPO's per-batch policy output: the sampled actions plus the log-probs and value
    estimates (both from the policy *at collection time*), which the clipped-ratio update
    needs. Aligns with the `Prediction` protocol on the leading `actions` field."""

    actions: np.ndarray      # (N,) int64
    log_probs: np.ndarray    # (N,) float32 — log π(a|s) at collection
    values: np.ndarray       # (N,) float32 — V(s) estimate


class PolicyAgent(Agent[PPOActionBatch]):
    """Stochastic actor-critic policy: samples actions from the policy head."""

    def __init__(
        self,
        net: ActorCriticNet,
        action_space: Discrete,
        config: AgentConfig = AgentConfig(),
    ) -> None:
        super().__init__(action_space=action_space, config=config)
        self._device = config.device or torch.device("cpu")
        self._net = net.to(device=self._device)

    @property
    def net(self) -> ActorCriticNet:
        """The actor-critic net — shared with `PPOLearner` so its updates drive this policy."""
        return self._net

    @torch.no_grad()
    def act(self, states: np.ndarray, epsilons: np.ndarray | None = None) -> PPOActionBatch:
        """Sample an action per env from π, with its log-prob and the value estimate.

        `states` is (N, C, H, W) uint8 (act on a single state by passing a batch of one).
        `epsilons` is ignored — a stochastic policy explores by sampling from π, not ε-greedily.
        Returns actions (N,), log_probs (N,), values (N,)."""
        logits, values = self._net(self._to_tensor(states))
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        log_probs = distribution.log_prob(actions)
        return PPOActionBatch(
            actions=actions.cpu().numpy(),
            log_probs=log_probs.cpu().numpy(),
            values=values.cpu().numpy(),
        )

    @torch.no_grad()
    def bootstrap_values(self, states: np.ndarray) -> np.ndarray:
        """V(s) for the states after the last rollout step — the GAE bootstrap. Returns (N,)."""
        _, values = self._net(self._to_tensor(states))
        return values.cpu().numpy()

    def load_weights(self, weights: StateDict) -> None:
        self._net.load_state_dict(state_dict=weights)

    def weights(self) -> StateDict:
        return self._net.state_dict()

    def _to_tensor(self, states: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(states, dtype=torch.float32, device=self._device)
