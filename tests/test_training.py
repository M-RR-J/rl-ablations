"""Tests for the training pieces: Progress, the ε spectrum, and the model factory.

A FakeEnv stands in for the real env (no ROM, no GPU), so these stay fast and
deterministic. (The full Trainer is integration — smoke-tested separately.)
"""
import numpy as np
import pytest
from gym.spaces import Discrete

import torch

from rl_factory.data_classes import StepResult
from rl_factory.data_classes import ReplayBuffer
from rl_ablations.models.dqn import DQNAgent, DQNLearner
from rl_factory import agent_builder, algorithm, learner_builder
from rl_ablations.models.random.agent import RandomAgent
from rl_factory.data_classes import Progress, TrainerConfig
from rl_factory.training.off_policy import OffPolicyStrategy
from rl_factory.training.on_policy import OnPolicyStrategy


def fake_state() -> np.ndarray:
    return np.zeros((4, 84, 84), dtype=np.uint8)


def make_result(reward: float, done: bool) -> StepResult:
    return StepResult(state=fake_state(), reward=reward, done=done, info={})


class FakeEnv:
    """Minimal env: a fixed episode length, counting steps and resets."""

    def __init__(self, episode_length: int) -> None:
        self._episode_length = episode_length
        self.action_space = Discrete(7)
        self.steps = 0
        self.resets = 0

    def reset(self) -> np.ndarray:
        self.resets += 1
        return fake_state()

    def seed(self, seed: int) -> None:
        pass

    def step(self, action: int) -> StepResult:
        self.steps += 1
        done = self.steps % self._episode_length == 0
        return make_result(reward=1.0, done=done)

    def close(self) -> None:
        pass


def test_progress_accumulates_episode_and_records_on_done():
    progress = Progress.create(window=10)
    progress.record(result=make_result(reward=1.0, done=False), metrics={"loss": 0.5})
    progress.record(result=make_result(reward=2.0, done=True), metrics={"loss": 1.5})

    assert list(progress.recent_rewards) == [3.0]   # 1.0 + 2.0
    assert list(progress.recent_lengths) == [2]
    assert progress.episode == [0.0, 0.0]           # reset after the episode ended
    assert progress.metric_sums["loss"] == 2.0
    assert progress.metric_counts["loss"] == 2


def test_progress_log_resets_the_metric_window():
    progress = Progress.create()
    progress.record(result=make_result(reward=1.0, done=False), metrics={"loss": 0.5})
    progress.log(step=1, total_steps=10)
    assert progress.metric_sums == {}
    assert progress.metric_counts == {}


def test_epsilon_spectrum_decreases_from_base():
    eps = OffPolicyStrategy._epsilon_spectrum(n_envs=4, eps_base=0.4)
    assert eps[0] == pytest.approx(0.4)                    # env 0 is the most exploratory
    assert list(eps) == sorted(eps, reverse=True)          # ... down to near-greedy
    assert all(0.0 < e <= 0.4 for e in eps)


def test_epsilon_spectrum_single_env():
    eps = OffPolicyStrategy._epsilon_spectrum(n_envs=1, eps_base=0.4)
    assert list(eps) == pytest.approx([0.4])


def test_agent_builder_dqn_builds_a_dqn_agent():
    agent = agent_builder("dqn")(FakeEnv(episode_length=3), 0.1)
    assert isinstance(agent, DQNAgent)
    assert agent.epsilon == 0.1


def test_agent_builder_random_builds_a_random_agent():
    agent = agent_builder("random")(FakeEnv(episode_length=3), 0.0)
    assert isinstance(agent, RandomAgent)


def test_agent_builder_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        agent_builder("nope")


def test_learner_builder_dqn_builds_a_dqn_learner():
    cpu = torch.device("cpu")
    agent = agent_builder("dqn")(FakeEnv(episode_length=3), 0.0, cpu)   # learner shares the agent's net
    learner = learner_builder("dqn")(agent, ReplayBuffer(capacity=10), cpu)
    assert isinstance(learner, DQNLearner)


def test_learner_builder_random_has_no_learner():
    assert learner_builder("random") is None


def test_learner_builder_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        learner_builder("nope")


def _build_env() -> FakeEnv:
    return FakeEnv(episode_length=3)


def test_algorithm_ppo_makes_an_on_policy_strategy():
    strategy = algorithm("ppo").make_strategy(_build_env, TrainerConfig(device=torch.device("cpu")))
    assert isinstance(strategy, OnPolicyStrategy)


def test_algorithm_dqn_makes_an_off_policy_strategy():
    strategy = algorithm("dqn").make_strategy(_build_env, TrainerConfig(device=torch.device("cpu")))
    assert isinstance(strategy, OffPolicyStrategy)


def test_algorithm_random_makes_an_off_policy_strategy_without_a_learner():
    strategy = algorithm("random").make_strategy(_build_env, TrainerConfig(device=torch.device("cpu")))
    assert isinstance(strategy, OffPolicyStrategy)
    assert strategy._build_learner is None


def test_algorithm_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        algorithm("nope")
