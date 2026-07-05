"""The DQN agent — a *policy* over a Q-network.

`DQNAgent` is policy-only: it picks the greedy action (argmax Q) — with per-env ε-greedy
exploration at collection — and can load/return the network weights so an actor can sync
from a learner. The device comes from `AgentConfig`; exploration ε is passed per call by the
strategy (a per-env spectrum). All learning lives in `DQNLearner`.

Nothing here is DQN-specific (it's a greedy Q-network policy) — the name marks it as the
policy DQN uses; the algorithm proper (target net, TD update, replay) is in `DQNLearner`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from rl_factory.data_classes import Agent
from rl_factory.data_classes import AgentConfig
from rl_ablations.models.dqn.model import QNetwork
from rl_factory.data_classes.weights import StateDict

if TYPE_CHECKING:  # only a type hint — avoids importing gym at runtime
    from gym.spaces import Discrete


class DQNActionBatch(NamedTuple):
    """DQN's per-batch policy output: just the chosen actions (value-based, no per-step
    extras). Aligns with the `Prediction` protocol on the leading `actions` field."""

    actions: np.ndarray   # (N,) int64


class DQNAgent(Agent[DQNActionBatch]):
    """Greedy Q-network policy with batched ε-greedy exploration (per-env ε at collection)."""

    def __init__(
        self,
        q_network: QNetwork,
        action_space: Discrete,
        config: AgentConfig = AgentConfig(),
    ) -> None:
        super().__init__(action_space=action_space, config=config)
        self._device = config.device or torch.device("cpu")
        self._q = q_network.to(device=self._device)

    @property
    def net(self) -> QNetwork:
        """The Q-network — shared with `DQNLearner` so its TD updates drive this policy."""
        return self._q

    @torch.no_grad()
    def act(self, states: np.ndarray, epsilons: np.ndarray | None = None) -> DQNActionBatch:
        """Batched ε-greedy across N envs — one GPU forward serves all envs.

        `states` is (N, C, H, W) uint8; `epsilons` is an optional (N,) per-env exploration rate
        (`None` → greedy, e.g. at evaluation). Returns the greedy argmax action per env, with a
        uniformly random action wherever the per-env ε coin explores."""
        actions = self._greedy_actions(states)
        if epsilons is not None:
            actions = self._explore(actions=actions, epsilons=epsilons)
        return DQNActionBatch(actions=actions)

    def _greedy_actions(self, states: np.ndarray) -> np.ndarray:
        """The argmax-Q action per env — one batched forward over all N states. (N,) int64."""
        q_values = self._q(self._to_tensor(states))   # (N, n_actions)
        return q_values.argmax(dim=1).cpu().numpy().astype(np.int64)

    def _explore(self, actions: np.ndarray, epsilons: np.ndarray) -> np.ndarray:
        """Swap in a uniformly random action wherever the per-env ε coin comes up exploring."""
        exploring = np.random.random(size=len(actions)) < epsilons   # (N,) bool mask
        actions[exploring] = self._random_actions(count=int(exploring.sum()))
        return actions

    def _random_actions(self, count: int) -> np.ndarray:
        """`count` uniformly-drawn valid actions. (count,) int64."""
        return np.random.randint(low=0, high=self._action_space.n, size=count)

    def _to_tensor(self, states: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(states, dtype=torch.float32, device=self._device)

    def load_weights(self, weights: StateDict) -> None:
        self._q.load_state_dict(state_dict=weights)

    def weights(self) -> StateDict:
        return self._q.state_dict()
