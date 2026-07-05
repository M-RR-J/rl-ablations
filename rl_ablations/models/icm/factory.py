"""Factory for the ICM (curiosity-driven PPO) learner.

ICM has no agent of its own — the policy is a plain PPO `PolicyAgent` (the `icm` model reuses
PPO's `build_agent` in `models/factory.py`). Its learner is `ICMLearner`: a `PPOLearner` over the
agent's shared net plus a `CuriosityModule` (a fresh `ICMNet` sized from that net's action space).
The PPO half is built with `reward_scale = ICMConfig.extrinsic_reward_scale`, so by default
(0.0) the policy learns from curiosity *alone* — the game reward is off. Same
`build_learner(agent, device)` shape as PPO, so `OnPolicyStrategy` wires it identically.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rl_ablations.models.icm.config import ICMConfig
from rl_ablations.models.icm.learner import ICMLearner
from rl_ablations.models.icm.model import ICMNet
from rl_ablations.models.icm.module import CuriosityModule
from rl_ablations.models.ppo.config import PPOConfig
from rl_ablations.models.ppo.learner import PPOLearner

if TYPE_CHECKING:
    import torch

    from rl_ablations.models.ppo.agent import PolicyAgent


def build_learner(agent: PolicyAgent, device: torch.device) -> ICMLearner:
    """Curiosity-driven PPO learner over the agent's net + a fresh ICM sized to its action space.

    The wrapped PPO uses `extrinsic_reward_scale` as its `reward_scale` (0.0 -> pure curiosity) and
    the ICM's larger `entropy_coef` to keep the policy exploring under the noisy curiosity reward."""
    config = ICMConfig()
    ppo = PPOLearner(
        net=agent.net, device=device,
        config=PPOConfig(reward_scale=config.extrinsic_reward_scale, entropy_coef=config.entropy_coef),
    )
    net = ICMNet(n_actions=agent.net.n_actions, feature_dim=config.feature_dim)
    curiosity = CuriosityModule(net=net, device=device, config=config)
    return ICMLearner(ppo=ppo, curiosity=curiosity)
