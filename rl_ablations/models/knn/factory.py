"""Factory for the kNN episodic-novelty (curiosity-driven PPO) learner.

Like RND/rndf, this has no agent of its own — the policy is a plain PPO `PolicyAgent`. Its learner is
`EpisodicKNNLearner`: a `PPOLearner` over the agent's shared net plus an `EpisodicKNNModule` that reads
that net's `encode` output. There is no curiosity network to size — novelty is a distance query over a
per-env memory of φ. The PPO half uses `reward_scale = EpisodicKNNConfig.extrinsic_reward_scale` (0.0
-> pure curiosity) and the config's `entropy_coef`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rl_ablations.models.knn.config import EpisodicKNNConfig
from rl_ablations.models.knn.learner import EpisodicKNNLearner
from rl_ablations.models.knn.module import EpisodicKNNModule
from rl_ablations.models.ppo.config import PPOConfig
from rl_ablations.models.ppo.learner import PPOLearner

if TYPE_CHECKING:
    import torch

    from rl_ablations.models.ppo.agent import PolicyAgent


def build_learner(agent: PolicyAgent, device: torch.device) -> EpisodicKNNLearner:
    """kNN episodic-novelty learner over the agent's net. Novelty is measured on `agent.net.encode`
    (detached, per-episode kNN); the memory needs the feature width and the rollout length to reshape
    the flattened transitions back to (T, N) for temporal, per-env memory updates."""
    config = EpisodicKNNConfig()
    ppo = PPOLearner(
        net=agent.net, device=device,
        config=PPOConfig(reward_scale=config.extrinsic_reward_scale, entropy_coef=config.entropy_coef),
    )
    knn = EpisodicKNNModule(
        encoder=agent.net, device=device, feature_dim=agent.net.feature_dim,
        rollout_length=ppo.config.rollout_length, config=config,
    )
    return EpisodicKNNLearner(ppo=ppo, knn=knn)
