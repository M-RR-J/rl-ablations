"""RNDLearner — curiosity-driven PPO using a Random Network Distillation bonus.

Same shape as `ICMLearner`: a `PPOLearner` plus an `RNDModule`. Its `learn(rollout, last_values)`
scores each arrived state's novelty with RND, folds that bonus into the reward before GAE, reuses
`PPOLearner.update` for the clipped-surrogate step (no PPO logic duplicated), then distills the
predictor. Only the RL policy's weights are checkpointed — the RND nets are a training-only scaffold.

First-cut simplification vs. the paper: RND uses PPO's single (episodic) value head with the
intrinsic bonus folded into the one reward stream. The paper's refinement — a *second*,
non-episodic value head for the intrinsic return (novelty carries across deaths) — is deferred; it
would need a two-headed actor-critic and a second GAE stream, whereas this keeps the clean
learner-wrapping-PPO pattern. The non-saturating novelty signal (the reason we switched from ICM)
is already delivered by the module.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from rl_factory.data_classes import Learner
from rl_ablations.models.ppo.learner import PPOLearner, PPOMetrics
from rl_ablations.models.rnd.module import RNDModule

if TYPE_CHECKING:
    import numpy as np

    from rl_ablations.models.ppo.config import PPOConfig
    from rl_factory.data_classes.weights import StateDict
    from rl_factory.training.rollout import RolloutBuffer


class RNDLearnerMetrics(NamedTuple):
    """RND-driven PPO's per-update stats: PPO's breakdown, the predictor's distillation loss, and
    the mean intrinsic (novelty) bonus handed to the policy this rollout. Satisfies `Metrics`."""

    ppo: PPOMetrics
    distill_loss: float
    intrinsic_reward: float

    def as_dict(self) -> dict[str, float]:
        return self.ppo.as_dict() | {"distill_loss": self.distill_loss, "intrinsic_reward": self.intrinsic_reward}


class RNDLearner(Learner[RNDLearnerMetrics]):
    """PPO with a Random Network Distillation novelty bonus (Burda et al. 2019)."""

    def __init__(self, ppo: PPOLearner, rnd: RNDModule) -> None:
        self._ppo = ppo
        self._rnd = rnd

    @property
    def config(self) -> PPOConfig:
        """The wrapped PPO's config — how the strategy reads `rollout_length` and how `learn`
        reads γ / λ / reward_scale to fold the novelty bonus in at PPO's reward-scaling point."""
        return self._ppo.config

    def learn(self, rollout: RolloutBuffer, last_values: np.ndarray) -> RNDLearnerMetrics:
        """One RND-driven PPO update: score novelty, add it to the reward before GAE, run the PPO
        update, then distill the predictor over the same observations."""
        transitions = rollout.transitions()
        intrinsic = self._rnd.intrinsic_reward(transitions)   # (T·N,), η-scaled, done-masked
        config = self._ppo.config
        rollout.compute_advantages(
            last_values=last_values, gamma=config.gamma, gae_lambda=config.gae_lambda,
            reward_scale=config.reward_scale, intrinsic=intrinsic,
        )
        ppo_metrics = self._ppo.update(rollout)
        distill_loss = self._rnd.learn(transitions)
        return RNDLearnerMetrics(
            ppo=ppo_metrics, distill_loss=distill_loss, intrinsic_reward=float(intrinsic.mean()),
        )

    def weights(self) -> StateDict:
        """The PPO policy's weights — the only thing evaluation needs (the RND nets are training-only)."""
        return self._ppo.weights()
