"""Factories for the PPO pieces.

`build_agent(env, epsilon, device)` is the stochastic actor-critic policy — it owns the net
and does the acting (evaluation *and* on-policy collection). `build_learner(agent, device)`
builds the learner over that **same** net, so its clipped-surrogate updates are exactly what
the agent acts with next. `OnPolicyStrategy` builds the two together and shares the net.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rl_factory.data_classes import AgentConfig
from rl_ablations.models.ppo.agent import PolicyAgent
from rl_ablations.models.ppo.learner import PPOLearner
from rl_ablations.models.ppo.model import ActorCriticNet

if TYPE_CHECKING:
    import torch

    from rl_factory.data_classes import Environment


def build_agent(env: Environment, epsilon: float = 0.0, device: torch.device | None = None) -> PolicyAgent:
    """A stochastic actor-critic policy (samples from π); ε is accepted for builder uniformity."""
    net = ActorCriticNet(n_actions=env.action_space.n)
    return PolicyAgent(net=net, action_space=env.action_space, config=AgentConfig(epsilon=epsilon, device=device))


def build_learner(agent: PolicyAgent, device: torch.device) -> PPOLearner:
    """The PPO learner over the agent's net (shared) — training on `device`."""
    return PPOLearner(net=agent.net, device=device)
