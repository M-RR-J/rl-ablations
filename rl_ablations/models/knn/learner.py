"""EpisodicKNNLearner — PPO with a kNN episodic-novelty (NGU-style) bonus.

Same shape as `RNDLearner`/`FeatureRNDLearner`: a `PPOLearner` plus an `EpisodicKNNModule`. The only
difference is the module has no parameters to train, so `learn` scores novelty (updating episodic
memory), folds it into the reward before GAE, runs the PPO update, and reads back the memory occupancy
as a diagnostic — no curiosity gradient step. Only the PPO policy's weights are checkpointed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from rl_factory.data_classes import Learner
from rl_ablations.models.knn.module import EpisodicKNNModule
from rl_ablations.models.ppo.learner import PPOLearner, PPOMetrics

if TYPE_CHECKING:
    import numpy as np

    from rl_ablations.models.ppo.config import PPOConfig
    from rl_factory.data_classes.weights import StateDict
    from rl_factory.training.rollout import RolloutBuffer


class EpisodicKNNLearnerMetrics(NamedTuple):
    """kNN-episodic PPO's per-update stats: PPO's breakdown, the mean intrinsic (novelty) bonus, and
    the mean episodic-memory occupancy (a health signal). Satisfies `Metrics`."""

    ppo: PPOMetrics
    intrinsic_reward: float
    mem_size: float

    def as_dict(self) -> dict[str, float]:
        return self.ppo.as_dict() | {"intrinsic_reward": self.intrinsic_reward, "mem_size": self.mem_size}


class EpisodicKNNLearner(Learner[EpisodicKNNLearnerMetrics]):
    """PPO with a kNN episodic-novelty bonus computed in the policy's learned feature space."""

    def __init__(self, ppo: PPOLearner, knn: EpisodicKNNModule) -> None:
        self._ppo = ppo
        self._knn = knn

    @property
    def config(self) -> PPOConfig:
        """The wrapped PPO's config — how the strategy reads `rollout_length` and how `learn` reads
        γ / λ / reward_scale to fold the novelty bonus in at PPO's reward-scaling point."""
        return self._ppo.config

    def learn(self, rollout: RolloutBuffer, last_values: np.ndarray) -> EpisodicKNNLearnerMetrics:
        """One update: score episodic novelty (updates memory), add it to the reward before GAE, run
        the PPO update. The kNN module has no parameters, so there's no curiosity training step."""
        transitions = rollout.transitions()
        intrinsic = self._knn.intrinsic_reward(transitions)   # (T·N,), η-scaled, done-masked
        config = self._ppo.config
        rollout.compute_advantages(
            last_values=last_values, gamma=config.gamma, gae_lambda=config.gae_lambda,
            reward_scale=config.reward_scale, intrinsic=intrinsic,
        )
        ppo_metrics = self._ppo.update(rollout)
        mem_size = self._knn.learn(transitions)
        return EpisodicKNNLearnerMetrics(
            ppo=ppo_metrics, intrinsic_reward=float(intrinsic.mean()), mem_size=mem_size,
        )

    def weights(self) -> StateDict:
        """The PPO policy's weights — the only thing evaluation needs (the kNN memory is training-only)."""
        return self._ppo.weights()
