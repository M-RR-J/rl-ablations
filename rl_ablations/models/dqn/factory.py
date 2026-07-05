"""Factories for the DQN pieces.

`build_agent(env, epsilon, device)` is the acting policy (evaluation calls it with ε=0; the
off-policy strategy builds one and drives all N envs with a batched ε-greedy forward).
`build_learner(agent, buffer, device)` builds the learner over that **same** Q-network
(shared, like PPO) so its TD updates are exactly what the agent acts with next — no broadcast.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rl_factory.data_classes import AgentConfig
from rl_ablations.models.dqn.agent import DQNAgent
from rl_ablations.models.dqn.learner import DQNLearner
from rl_ablations.models.dqn.model import QNetwork

if TYPE_CHECKING:
    import torch

    from rl_factory.data_classes import Environment, ReplayBuffer


def build_agent(env: Environment, epsilon: float = 0.0, device: torch.device | None = None) -> DQNAgent:
    """A DQN policy on `device` with a fixed exploration ε (ε=0 → greedy, for evaluation)."""
    model = QNetwork(n_actions=env.action_space.n)
    return DQNAgent(q_network=model, action_space=env.action_space, config=AgentConfig(epsilon=epsilon, device=device))


def build_learner(agent: DQNAgent, buffer: ReplayBuffer, device: torch.device) -> DQNLearner:
    """The DQN learner over the agent's Q-network (shared) — training from `buffer` on `device`."""
    return DQNLearner(q_network=agent.net, device=device, buffer=buffer)
