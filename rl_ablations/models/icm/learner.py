"""ICMLearner — curiosity-driven PPO: a `PPOLearner` plus a `CuriosityModule`.

Its `learn(rollout, last_values)` is exactly PPO's, with one insertion: before GAE it scores the
rollout's transitions with the ICM and folds that curiosity bonus into the reward, so the policy
is pulled toward states it can't yet predict. It reuses `PPOLearner.update` verbatim for the
clipped-surrogate step (no PPO logic is duplicated), then trains the ICM over the same
transitions. Only the RL policy's weights are checkpointed — the ICM is a training-only scaffold.

This is the `icm` model's learner; the acting policy is a plain PPO `PolicyAgent` (see
`models/factory.py`, which reuses PPO's `build_agent`). It satisfies the on-policy learner
contract `OnPolicyStrategy` drives (`config` / `learn` / `weights`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from rl_factory.data_classes import Learner
from rl_ablations.models.icm.module import CuriosityModule, ICMMetrics
from rl_ablations.models.ppo.learner import PPOLearner, PPOMetrics

if TYPE_CHECKING:
    import numpy as np

    from rl_ablations.models.ppo.config import PPOConfig
    from rl_factory.data_classes.weights import StateDict
    from rl_factory.training.rollout import RolloutBuffer


class ICMLearnerMetrics(NamedTuple):
    """Curiosity-driven PPO's per-update stats: the PPO breakdown, the ICM losses, and the mean
    intrinsic bonus handed to the policy this rollout. Satisfies the `Metrics` protocol."""

    ppo: PPOMetrics
    icm: ICMMetrics
    intrinsic_reward: float

    def as_dict(self) -> dict[str, float]:
        return self.ppo.as_dict() | self.icm.as_dict() | {"intrinsic_reward": self.intrinsic_reward}


class ICMLearner(Learner[ICMLearnerMetrics]):
    """PPO with an intrinsic curiosity bonus (Pathak et al. 2017), over a shared actor-critic."""

    def __init__(self, ppo: PPOLearner, curiosity: CuriosityModule) -> None:
        self._ppo = ppo
        self._curiosity = curiosity

    @property
    def config(self) -> PPOConfig:
        """The PPO hyperparameters — the strategy reads `rollout_length` off this; `learn` reads
        γ / λ / reward_scale to fold the curiosity bonus in at the same point PPO scales reward."""
        return self._ppo.config

    def learn(self, rollout: RolloutBuffer, last_values: np.ndarray) -> ICMLearnerMetrics:
        """One curiosity-driven PPO update: score curiosity, add it to the reward before GAE, run
        the PPO update, then train the ICM over the same transitions."""
        transitions = rollout.transitions()
        intrinsic = self._curiosity.intrinsic_reward(transitions)   # (T·N,), η-scaled, done-masked
        config = self._ppo.config
        rollout.compute_advantages(
            last_values=last_values, gamma=config.gamma, gae_lambda=config.gae_lambda,
            reward_scale=config.reward_scale, intrinsic=intrinsic,
        )
        ppo_metrics = self._ppo.update(rollout)
        icm_metrics = self._curiosity.learn(transitions)
        return ICMLearnerMetrics(
            ppo=ppo_metrics, icm=icm_metrics, intrinsic_reward=float(intrinsic.mean()),
        )

    def weights(self) -> StateDict:
        """The PPO policy's weights — the only thing evaluation needs (the ICM is training-only)."""
        return self._ppo.weights()
