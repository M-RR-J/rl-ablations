"""Factory for the RND (curiosity-driven PPO) learner.

Like ICM, RND has no agent of its own — the policy is a plain PPO `PolicyAgent` (the `rnd` model
reuses PPO's `build_agent` in `models/factory.py`). Its learner is `RNDLearner`: a `PPOLearner`
over the agent's shared net plus an `RNDModule` (fresh target/predictor nets sized to the obs
shape). The PPO half is built with `reward_scale = RNDConfig.extrinsic_reward_scale` (0.0 -> pure
curiosity) and the larger `entropy_coef`. Same `build_learner(agent, device)` shape as PPO.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rl_ablations.models.ppo.config import PPOConfig
from rl_ablations.models.ppo.learner import PPOLearner
from rl_ablations.models.rnd.config import RNDConfig
from rl_ablations.models.rnd.learner import RNDLearner
from rl_ablations.models.rnd.model import RNDNetworks
from rl_ablations.models.rnd.module import RNDModule

if TYPE_CHECKING:
    import torch

    from rl_ablations.models.ppo.agent import PolicyAgent

_FRAME_HW = (84, 84)   # fixed by the observation preprocessing pipeline -> obs are (C, 84, 84)


def build_learner(agent: PolicyAgent, device: torch.device) -> RNDLearner:
    """RND learner with the canonical *curiosity-as-bonus* recipe (extrinsic 0.1, entropy 0.01)."""
    return _build_learner(agent=agent, device=device, config=RNDConfig())


def build_learner_pure_curiosity(agent: PolicyAgent, device: torch.device) -> RNDLearner:
    """RND learner in PURE-CURIOSITY mode (extrinsic 0.0, entropy 0.02) — the matched baseline for the
    rnd-vs-rndf A/B (see `configs/rnd_pilot.yaml`). It just constructs a different `RNDConfig`, so the
    canonical defaults in `models/rnd/config.py` are left untouched — no mutate-and-revert. The 0.02
    entropy matches `FeatureRNDConfig` (collapse insurance) so novelty measured on pixels (here) and
    on learned features (rndf) is the only difference between the two runs."""
    return _build_learner(
        agent=agent, device=device,
        config=RNDConfig(extrinsic_reward_scale=0.0, entropy_coef=0.02),
    )


def _build_learner(agent: PolicyAgent, device: torch.device, config: RNDConfig) -> RNDLearner:
    """RND learner over the agent's net + fresh target/predictor nets sized to the obs shape. The
    wrapped PPO uses `extrinsic_reward_scale` as its `reward_scale` and the RND `entropy_coef`."""
    in_channels = agent.net.conv[0].in_channels   # obs channels (stacked frames)
    ppo = PPOLearner(
        net=agent.net, device=device,
        config=PPOConfig(reward_scale=config.extrinsic_reward_scale, entropy_coef=config.entropy_coef),
    )
    net = RNDNetworks(in_channels=in_channels, feature_dim=config.feature_dim)
    rnd = RNDModule(net=net, device=device, obs_shape=(in_channels, *_FRAME_HW), config=config)
    return RNDLearner(ppo=ppo, rnd=rnd)
