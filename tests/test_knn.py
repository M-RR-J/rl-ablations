"""Tests for kNN episodic novelty (NGU-style): the ring buffer, the module's scoring + memory
statefulness (the property that distillation lacked), and wiring. CPU + synthetic data throughout.
"""
import numpy as np
import torch
from gym.spaces import Discrete

from rl_factory.data_classes import AgentConfig
from rl_factory import learner_builder
from rl_ablations.models.knn import (
    EpisodicKNNConfig,
    EpisodicKNNLearner,
    EpisodicKNNLearnerMetrics,
    EpisodicKNNModule,
    EpisodicMemory,
)
from rl_ablations.models.ppo import ActorCriticNet, PolicyAgent
from rl_factory.training.rollout import RolloutBuffer, Transitions

N_ACTIONS = 7
FEATURE_DIM = 512
OBS_SHAPE = (4, 84, 84)
ROLLOUT = 8
CPU = torch.device("cpu")


def fake_obs(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(low=0, high=256, size=(n, *OBS_SHAPE), dtype=np.uint8)


def build_module(config: EpisodicKNNConfig = EpisodicKNNConfig()) -> EpisodicKNNModule:
    return EpisodicKNNModule(
        encoder=ActorCriticNet(n_actions=N_ACTIONS), device=CPU, feature_dim=FEATURE_DIM,
        rollout_length=ROLLOUT, config=config,
    )


def transitions_one_env(next_states: np.ndarray, dones: np.ndarray) -> Transitions:
    n = len(next_states)
    return Transitions(
        states=next_states, actions=np.zeros(n, dtype=np.int64),
        next_states=next_states, dones=dones.astype(np.float32),
    )


def test_ring_buffer_add_reset_and_capacity():
    mem = EpisodicMemory(capacity=3, dim=2)
    assert mem.count == 0
    for v in [[0, 0], [1, 1], [2, 2], [3, 3]]:      # 4 adds into capacity-3 -> oldest dropped
        mem.add(np.array(v, dtype=np.float32))
    assert mem.count == 3
    d = mem.squared_distances(np.array([3, 3], dtype=np.float32))
    assert d.min() == 0.0                            # [3,3] is present; [0,0] was evicted
    mem.reset()
    assert mem.count == 0


def test_intrinsic_reward_shape_nonneg_and_done_masked():
    module = build_module()
    dones = np.zeros(ROLLOUT, dtype=np.float32)
    dones[3] = 1.0
    reward = module.intrinsic_reward(transitions_one_env(fake_obs(ROLLOUT), dones))
    assert reward.shape == (ROLLOUT,) and reward.dtype == np.float32
    assert np.all(reward >= 0.0)
    assert reward[3] == 0.0                          # done-step masked


def test_novelty_does_not_saturate_across_episodes():
    """The whole point vs rndf: after a done, memory resets, so the *same* states are novel again —
    a memory signal can't decay to zero the way the distillation predictor did."""
    module = build_module()
    states = fake_obs(ROLLOUT)
    no_done = np.zeros(ROLLOUT, dtype=np.float32)
    first = module.intrinsic_reward(transitions_one_env(states, no_done)).mean()
    # a rollout that ends every episode immediately -> memory keeps resetting
    all_done = np.ones(ROLLOUT, dtype=np.float32)
    module.intrinsic_reward(transitions_one_env(states, all_done))
    # feed the SAME states again with no dones: memory was cleared, so novelty is back
    revisited = module.intrinsic_reward(transitions_one_env(states, no_done)).mean()
    assert revisited > 0.0
    assert revisited > 0.5 * first                   # not collapsed — comparable novelty returns


def test_memory_persists_across_calls_until_done():
    module = build_module()
    no_done = np.zeros(ROLLOUT, dtype=np.float32)
    module.intrinsic_reward(transitions_one_env(fake_obs(ROLLOUT), no_done))
    assert module.learn(transitions_one_env(fake_obs(ROLLOUT), no_done)) == ROLLOUT  # 8 stored, no reset
    module.intrinsic_reward(transitions_one_env(fake_obs(ROLLOUT), np.ones(ROLLOUT, dtype=np.float32)))
    assert module.learn(transitions_one_env(fake_obs(ROLLOUT), no_done)) == 0.0      # all reset


def test_learner_runs_and_merges_ppo_and_knn_metrics():
    net = ActorCriticNet(n_actions=N_ACTIONS)
    agent = PolicyAgent(net=net, action_space=Discrete(N_ACTIONS), config=AgentConfig(device=CPU))
    learner = learner_builder("knn")(agent, CPU)
    assert isinstance(learner, EpisodicKNNLearner)
    assert learner.config.reward_scale == 0.0        # pure curiosity by default (matched pilots)

    n_envs, states = 2, fake_obs(2)
    buffer = RolloutBuffer()
    for _ in range(learner.config.rollout_length):
        actions, log_probs, values = agent.act(states)
        buffer.add(
            states=states, actions=actions, log_probs=log_probs, values=values,
            rewards=np.ones(n_envs, dtype=np.float32), dones=np.zeros(n_envs, dtype=np.float32),
            next_states=states,
        )
    metrics = learner.learn(rollout=buffer, last_values=agent.bootstrap_values(states))
    assert isinstance(metrics, EpisodicKNNLearnerMetrics)
    keys = metrics.as_dict().keys()
    assert {"policy_loss", "value_loss", "entropy", "approx_kl"} <= keys   # PPO's breakdown
    assert {"intrinsic_reward", "mem_size"} <= keys                        # kNN's stats
    assert all(np.isfinite(v) for v in metrics.as_dict().values())
