"""Tests for RND (curiosity via random network distillation): nets, module, learner, wiring.

All CPU + synthetic data (no ROM, no MPS) so they stay fast and deterministic.
"""
import numpy as np
import torch
from gym.spaces import Discrete

from rl_factory.data_classes import AgentConfig
from rl_factory import learner_builder
from rl_ablations.models.normalization import RunningMeanStd
from rl_ablations.models.ppo import ActorCriticNet, PolicyAgent
from rl_ablations.models.rnd import RNDConfig, RNDLearner, RNDLearnerMetrics, RNDModule, RNDNetworks
from rl_factory.training.rollout import RolloutBuffer, Transitions

N_ACTIONS = 7
FEATURE_DIM = 512
OBS_SHAPE = (4, 84, 84)
CPU = torch.device("cpu")


def fake_obs(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(low=0, high=256, size=(n, *OBS_SHAPE), dtype=np.uint8)


def fake_transitions(n: int, dones: np.ndarray | None = None) -> Transitions:
    return Transitions(
        states=fake_obs(n),
        actions=np.zeros(n, dtype=np.int64),
        next_states=fake_obs(n),
        dones=np.zeros(n, dtype=np.float32) if dones is None else dones.astype(np.float32),
    )


def build_module(config: RNDConfig = RNDConfig()) -> RNDModule:
    net = RNDNetworks(in_channels=OBS_SHAPE[0], feature_dim=config.feature_dim)
    return RNDModule(net=net, device=CPU, obs_shape=OBS_SHAPE, config=config)


def test_target_is_frozen_predictor_is_trainable():
    net = RNDNetworks(in_channels=4, feature_dim=FEATURE_DIM)
    assert all(not p.requires_grad for p in net.target.parameters())      # target never trains
    assert any(p.requires_grad for p in net.predictor.parameters())       # predictor does
    obs = torch.zeros(3, *OBS_SHAPE)
    assert net.target_features(obs).shape == (3, FEATURE_DIM)
    assert net.predicted_features(obs).shape == (3, FEATURE_DIM)


def test_running_mean_std_whitens_to_zero_mean_unit_var():
    rng = np.random.default_rng(1)
    data = rng.normal(loc=7.0, scale=3.0, size=(500, 4)).astype(np.float32)
    rms = RunningMeanStd(shape=(4,), clip=10.0)
    rms.update(data)
    whitened = rms.normalize(data)
    assert abs(whitened.mean()) < 0.05
    assert abs(whitened.std() - 1.0) < 0.05


def test_intrinsic_reward_nonnegative_and_done_masked():
    module = build_module()
    dones = np.array([True, False, True])
    reward = module.intrinsic_reward(fake_transitions(3, dones=dones))
    assert reward.shape == (3,) and reward.dtype == np.float32
    assert np.all(reward >= 0.0)               # squared predictor-vs-target error, scaled
    assert reward[0] == 0.0 and reward[2] == 0.0   # done-steps masked


def test_distillation_reduces_prediction_error_on_repeated_states():
    """Training the predictor on a fixed batch should shrink its error toward the frozen target —
    that's what makes visited states 'familiar' (low novelty) next time."""
    module = build_module(RNDConfig(epochs=8, num_minibatches=1))
    transitions = fake_transitions(32)
    before = module.intrinsic_reward(transitions).mean()
    for _ in range(5):
        module.learn(transitions)                  # distill on the same states repeatedly
    after = module.intrinsic_reward(transitions).mean()
    assert after < before                          # predictor caught up -> less novelty


def test_rnd_learner_runs_and_merges_ppo_and_rnd_metrics():
    net = ActorCriticNet(n_actions=N_ACTIONS)
    agent = PolicyAgent(net=net, action_space=Discrete(N_ACTIONS), config=AgentConfig(device=CPU))
    learner = learner_builder("rnd")(agent, CPU)
    assert isinstance(learner, RNDLearner)
    assert learner.config.reward_scale == 0.1      # curiosity-as-bonus by default (game reward on)

    n_envs, states = 2, fake_obs(2)
    buffer = RolloutBuffer()
    for _ in range(4):
        actions, log_probs, values = agent.act(states)
        buffer.add(
            states=states, actions=actions, log_probs=log_probs, values=values,
            rewards=np.ones(n_envs, dtype=np.float32), dones=np.zeros(n_envs, dtype=np.float32),
            next_states=states,
        )
    metrics = learner.learn(rollout=buffer, last_values=agent.bootstrap_values(states))
    assert isinstance(metrics, RNDLearnerMetrics)
    keys = metrics.as_dict().keys()
    assert {"policy_loss", "value_loss", "entropy", "approx_kl"} <= keys   # PPO's breakdown
    assert {"distill_loss", "intrinsic_reward"} <= keys                    # RND's stats
    assert all(np.isfinite(v) for v in metrics.as_dict().values())
    assert isinstance(learner.weights(), dict)     # only the PPO policy is checkpointed
