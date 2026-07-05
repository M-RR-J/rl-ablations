"""Tests for the Agent interface and the RandomAgent baseline."""
import numpy as np
import pytest
from gym.spaces import Discrete

from rl_factory.data_classes import Agent
from rl_ablations.models.random.agent import RandomAgent


def test_agent_cannot_be_instantiated():
    """Agent is abstract — act()/weights() are mandatory, so it must refuse instantiation."""
    with pytest.raises(TypeError):
        Agent()


def test_random_agent_is_an_agent():
    agent = RandomAgent(action_space=Discrete(7))
    assert isinstance(agent, Agent)


def test_random_agent_returns_valid_actions():
    """act() must return a batch of int actions in [0, n) — and ignore the state entirely."""
    n = 7
    agent = RandomAgent(action_space=Discrete(n))
    states = np.zeros((100, 4, 84, 84), dtype=np.uint8)   # content is ignored
    actions = agent.act(states).actions
    assert actions.shape == (100,) and actions.dtype == np.int64
    assert np.all((0 <= actions) & (actions < n))
