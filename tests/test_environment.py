"""Tests for the MarioEnvironment contract.

These are the fast contract tests: construction, spaces, reset, and step.
They pin down exactly what the rest of the project (agents, future network)
is allowed to assume. Construction loads the NES ROM, so the env is built
once per module via a fixture.

Not covered here (on purpose): evaluate_episode() and run(). Those play a
full episode, which on the raw env is ~16k+ steps and far too slow for a
unit test. They are integration-level — better tested once we add frame-skip
(shorter episodes) or factor the run loop out of the env.
"""
import numpy as np
import pytest
from gym.spaces import Discrete
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from rl_ablations.environments.mario import MarioEnvironment
from rl_factory.data_classes import PreprocessConfig, StepResult, Wrapper

# The env preprocesses raw (240,256,3) RGB frames into the DQN/Atari format the
# CNN encoder consumes: a stack of 4 grayscale 84x84 frames.
OBS_SHAPE = (4, 84, 84)
RAW_FRAME_SHAPE = (240, 256, 3)


@pytest.fixture(scope="module")
def env():
    environment = MarioEnvironment()
    yield environment
    environment.close()


def test_action_space_is_discrete_seven(env):
    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == len(SIMPLE_MOVEMENT) == 7


def test_reset_returns_a_preprocessed_observation(env):
    state = env.reset()
    assert state.shape == OBS_SHAPE
    assert state.dtype == np.uint8


def test_step_returns_a_named_step_result(env):
    env.reset()
    result = env.step(action=0)
    assert isinstance(result, StepResult)
    assert result._fields == ("state", "reward", "done", "info")


def test_step_field_types(env):
    env.reset()
    result = env.step(action=0)
    assert result.state.shape == OBS_SHAPE
    assert isinstance(result.reward, float)
    assert isinstance(result.done, bool)
    assert isinstance(result.info, dict)


def test_info_exposes_keys_for_reward_shaping(env):
    """Reward shaping later will lean on these — pin them now."""
    env.reset()
    result = env.step(action=0)
    for key in ("x_pos", "score", "flag_get", "life", "time"):
        assert key in result.info


def test_every_action_is_steppable(env):
    env.reset()
    for action in range(env.action_space.n):
        result = env.step(action=action)
        assert isinstance(result, StepResult)


def test_revoking_all_preprocessing_yields_the_raw_frame():
    """What human play uses: no wrappers -> the raw (240, 256, 3) RGB frame."""
    raw_env = MarioEnvironment(PreprocessConfig(revoke=tuple(Wrapper)))
    try:
        assert raw_env.reset().shape == RAW_FRAME_SHAPE
    finally:
        raw_env.close()


def test_unknown_revoke_name_is_rejected():
    with pytest.raises(ValueError, match="unknown wrapper"):
        MarioEnvironment(PreprocessConfig(revoke=["not_a_wrapper"]))
