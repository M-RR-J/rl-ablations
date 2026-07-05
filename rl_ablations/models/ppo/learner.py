"""PPOLearner — the PPO training engine over an `ActorCriticNet` (no env, no acting).

Owns the actor-critic net (shared with the `PolicyAgent` that acts with it) + Adam.
`learn(rollout, last_values)` scales the reward, runs GAE, then PPO's clipped-surrogate objective
for `epochs` passes over shuffled minibatches (policy clip + value loss + entropy bonus, with
global grad-norm clipping); `update()` is that minibatch pass alone, reused by `ICMLearner`.
Acting/collection lives on the agent — see `models/ppo/agent.py`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, NamedTuple

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from rl_factory.data_classes import Learner
from rl_ablations.models.ppo.config import PPOConfig
from rl_ablations.models.ppo.model import ActorCriticNet
from rl_factory.data_classes.weights import StateDict

if TYPE_CHECKING:
    import numpy as np

    from rl_factory.training.rollout import RolloutBatch, RolloutBuffer


class PPOMetrics(NamedTuple):
    """PPO's per-update loss breakdown (satisfies the `Metrics` protocol)."""

    policy_loss: float   # clipped-surrogate policy loss
    value_loss: float    # value-head MSE against returns
    entropy: float       # policy entropy (higher = more exploration)
    approx_kl: float     # KL(old‖new) drift since collection

    def as_dict(self) -> dict[str, float]:
        return self._asdict()

    @classmethod
    def mean(cls, updates: list[PPOMetrics]) -> PPOMetrics:
        """Average each metric across all minibatch updates in one `learn` call."""
        n = len(updates)
        return cls(*(sum(field) / n for field in zip(*updates)))


class PPOLearner(Learner[PPOMetrics]):
    """Clipped-surrogate PPO over a shared actor-critic network."""

    def __init__(
        self,
        net: ActorCriticNet,
        device: torch.device,
        config: PPOConfig = PPOConfig(),
    ) -> None:
        self._config = config
        self._device = device
        self._net = net.to(device=device)
        self._optimizer = torch.optim.Adam(params=self._net.parameters(), lr=config.lr)

    @property
    def config(self) -> PPOConfig:
        """The PPO hyperparameters — the single source of truth, read by `OnPolicyStrategy`
        to drive its rollout (rollout_length / gamma / gae_lambda / reward_scale)."""
        return self._config

    def learn(self, rollout: RolloutBuffer, last_values: np.ndarray) -> PPOMetrics:
        """Turn a raw rollout into one PPO update: scale the reward, run GAE (bootstrapped from
        `last_values`), then the clipped-surrogate minibatch update. Metrics meaned over updates."""
        rollout.compute_advantages(
            last_values=last_values, gamma=self._config.gamma,
            gae_lambda=self._config.gae_lambda, reward_scale=self._config.reward_scale,
        )
        return self.update(rollout)

    def update(self, rollout: RolloutBuffer) -> PPOMetrics:
        """The clipped-surrogate minibatch update over an already-advantaged rollout. Split out
        from `learn` so `ICMLearner` can reuse it after injecting the curiosity bonus into GAE."""
        updates = [self._gradient_step(batch) for batch in self._minibatches(rollout)]
        return PPOMetrics.mean(updates)

    def weights(self) -> StateDict:
        # Detached CPU copies — checkpointed and loaded into a CPU eval agent.
        return {key: value.detach().cpu() for key, value in self._net.state_dict().items()}

    def _minibatches(self, rollout: RolloutBuffer) -> Iterator[RolloutBatch]:
        """The full pass schedule: `epochs` sweeps of freshly shuffled minibatches."""
        config = self._config
        for _ in range(config.epochs):
            yield from rollout.minibatches(num_minibatches=config.num_minibatches, device=self._device)

    def _gradient_step(self, batch: RolloutBatch) -> PPOMetrics:
        """One clipped-surrogate update on a single minibatch; returns its loss breakdown."""
        new_log_probs, values, entropy = self._evaluate(states=batch.states, actions=batch.actions)

        policy_loss = self._clipped_policy_loss(
            new_log_probs=new_log_probs, old_log_probs=batch.old_log_probs,
            advantages=self._normalize(batch.advantages),
        )
        value_loss = F.mse_loss(input=values, target=batch.returns)
        self._descend(self._total_loss(policy_loss=policy_loss, value_loss=value_loss, entropy=entropy))

        return PPOMetrics(
            policy_loss=policy_loss.item(),
            value_loss=value_loss.item(),
            entropy=entropy.item(),
            approx_kl=self._approx_kl(old_log_probs=batch.old_log_probs, new_log_probs=new_log_probs),
        )

    def _evaluate(
        self, states: torch.Tensor, actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score the current policy on a batch: (log π(a|s), V(s), mean entropy)."""
        logits, values = self._net(states)
        policy = Categorical(logits=logits)
        return policy.log_prob(actions), values, policy.entropy().mean()

    def _total_loss(
        self, policy_loss: torch.Tensor, value_loss: torch.Tensor, entropy: torch.Tensor,
    ) -> torch.Tensor:
        """PPO's combined objective: clipped policy loss + value regression − entropy bonus."""
        config = self._config
        return policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy

    def _normalize(self, advantages: torch.Tensor) -> torch.Tensor:
        """Whiten advantages per minibatch (mean 0, std 1) — off by default; set via config."""
        if not self._config.normalize_advantage:
            return advantages
        return (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    def _clipped_policy_loss(
        self, new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
    ) -> torch.Tensor:
        """PPO's clipped surrogate — cap the policy-ratio incentive so the update can't move π
        too far from the policy that collected the rollout."""
        ratio = torch.exp(new_log_probs - old_log_probs)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self._config.clip_eps, 1.0 + self._config.clip_eps) * advantages
        return -torch.min(unclipped, clipped).mean()

    def _descend(self, loss: torch.Tensor) -> None:
        """One Adam step with global grad-norm clipping."""
        self._optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters=self._net.parameters(), max_norm=self._config.max_grad_norm)
        self._optimizer.step()

    @staticmethod
    def _approx_kl(old_log_probs: torch.Tensor, new_log_probs: torch.Tensor) -> float:
        """Cheap KL(old‖new) estimate — the early-stop / drift signal PPO watches."""
        with torch.no_grad():
            return (old_log_probs - new_log_probs).mean().item()
