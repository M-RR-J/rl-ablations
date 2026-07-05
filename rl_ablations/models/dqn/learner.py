"""DQNLearner — the DQN training engine (no env, no acting).

Owns the live Q-network, a frozen target network, an Adam optimizer, and the replay
buffer. `learn()` is called once per collected step; it self-gates on the DQN
schedule (warm-up, train-every, target-sync) and does one TD gradient step when due.
The same network instance can be shared with a `DQNAgent` (single process) or kept
separate and synced via `weights()` (distributed).
"""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from rl_factory.data_classes import Learner
from rl_ablations.models.dqn.config import DQNConfig
from rl_ablations.models.dqn.model import QNetwork
from rl_factory.data_classes.weights import StateDict

if TYPE_CHECKING:  # annotation-only — the buffer is injected, not constructed here
    from rl_factory.data_classes import ReplayBuffer


class DQNMetrics(NamedTuple):
    """DQN's per-update metrics: just the TD (Huber) loss (satisfies the `Metrics` protocol)."""

    loss: float

    def as_dict(self) -> dict[str, float]:
        return self._asdict()


class DQNLearner(Learner[DQNMetrics]):
    """Experience replay + target network + TD(0) update over a Q-network."""

    def __init__(
        self,
        q_network: QNetwork,
        device: torch.device,
        buffer: ReplayBuffer,
        config: DQNConfig = DQNConfig(),
    ) -> None:
        self._config = config
        self._device = device
        self._buffer = buffer

        self._q = q_network.to(device=device)
        self._target = copy.deepcopy(self._q).to(device=device)   # frozen goalpost
        self._target.eval()
        self._optimizer = torch.optim.Adam(params=self._q.parameters(), lr=config.lr)
        self._steps = 0   # collected steps seen (= learn() calls)

    def weights(self) -> StateDict:
        # Detached CPU copies: these cross the process boundary to the actors (which run
        # on CPU) and get written to disk, so they must not be tied to the learner's device.
        return {key: value.detach().cpu() for key, value in self._q.state_dict().items()}

    def learn(self) -> DQNMetrics | None:
        """One TD step when due (after warm-up, every train_every), plus target sync."""
        self._steps += 1
        metrics = self._gradient_step() if self._is_train_step() else None
        if self._is_sync_step():
            self._sync_target()
        return metrics

    def _is_train_step(self) -> bool:
        """True once the buffer has warmed up and we're on a train_every boundary."""
        config = self._config
        return len(self._buffer) >= config.learning_starts and self._steps % config.train_every == 0

    def _is_sync_step(self) -> bool:
        """True on a target_sync_every boundary — time to refresh the frozen goalpost."""
        return self._steps % self._config.target_sync_every == 0

    def _sync_target(self) -> None:
        """Copy the live Q-network into the frozen target network."""
        self._target.load_state_dict(state_dict=self._q.state_dict())

    def _gradient_step(self) -> DQNMetrics:
        """Regress Q(s, a) toward the frozen-target TD target on one replay minibatch."""
        batch = self._buffer.sample(batch_size=self._config.batch_size, device=self._device)
        q_pred = self._predicted_q(states=batch.states, actions=batch.actions)
        td_target = self._td_target(rewards=batch.rewards, next_states=batch.next_states, dones=batch.dones)

        loss = F.smooth_l1_loss(input=q_pred, target=td_target)   # Huber
        self._descend(loss)
        return DQNMetrics(loss=float(loss.item()))

    def _predicted_q(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Q(s, a) for the actions actually taken — gather along the action dim. (B,)"""
        return self._q(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)

    def _td_target(self, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """r + γ·maxₐ Q_target(s', a), bootstrap masked on done. Rewards clipped to [-1, 1]
        here (the buffer keeps true rewards) — equivalent to clipping before storing."""
        config = self._config
        rewards = rewards.clamp(min=-1.0, max=1.0) if config.clip_reward else rewards
        with torch.no_grad():
            q_next = self._target(next_states).max(dim=1).values
            return rewards + config.gamma * q_next * (1.0 - dones)

    def _descend(self, loss: torch.Tensor) -> None:
        """One Adam step on `loss`."""
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
