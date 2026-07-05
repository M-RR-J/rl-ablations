"""Tests for ICM (curiosity-driven PPO): the ICMNet heads, the CuriosityModule, ICMLearner, wiring.

All CPU + synthetic data (no ROM, no MPS) so they stay fast and deterministic.
"""
import numpy as np
import torch
from gym.spaces import Discrete

from rl_factory.data_classes import AgentConfig
from rl_ablations.models.icm import CuriosityModule, ICMConfig, ICMLearner, ICMLearnerMetrics, ICMMetrics, ICMNet
from rl_ablations.models.icm.module import RewardNormalizer
from rl_factory import learner_builder
from rl_ablations.models.ppo import ActorCriticNet, PolicyAgent
from rl_factory.training.rollout import RolloutBuffer, Transitions

N_ACTIONS = 7
FEATURE_DIM = 512
CPU = torch.device("cpu")


def fake_states(n: int) -> np.ndarray:
    # Random pixels so φ(s) ≠ φ(s') and the forward model has a non-trivial target.
    rng = np.random.default_rng(0)
    return rng.integers(low=0, high=256, size=(n, 4, 84, 84), dtype=np.uint8)


def fake_transitions(n: int, dones: np.ndarray | None = None) -> Transitions:
    return Transitions(
        states=fake_states(n),
        actions=np.zeros(n, dtype=np.int64),
        next_states=fake_states(n),
        dones=np.zeros(n, dtype=np.float32) if dones is None else dones.astype(np.float32),
    )


def build_module(config: ICMConfig = ICMConfig()) -> CuriosityModule:
    net = ICMNet(n_actions=N_ACTIONS, feature_dim=config.feature_dim)
    return CuriosityModule(net=net, device=CPU, config=config)


def test_icm_net_heads_have_expected_shapes():
    net = ICMNet(n_actions=N_ACTIONS, feature_dim=FEATURE_DIM)
    states = torch.zeros(3, 4, 84, 84)
    phi_s, phi_next = net.encode(states), net.encode(states)
    assert phi_s.shape == (3, FEATURE_DIM)
    assert net.inverse_logits(phi_s=phi_s, phi_next=phi_next).shape == (3, N_ACTIONS)
    actions = torch.zeros(3, dtype=torch.int64)
    assert net.predict_next(phi_s=phi_s, actions=actions).shape == (3, FEATURE_DIM)


def test_reward_normalizer_tracks_recent_magnitude():
    """The EMA scale tracks the RMS of recent values and *adapts* — a big early batch must not
    permanently inflate it (the failure mode of a cumulative std)."""
    norm = RewardNormalizer(decay=0.9)
    assert norm.scale == 1.0                              # unit scale before any data

    norm.update(np.full(100, 10.0))                       # a big early batch
    assert abs(norm.scale - 10.0) < 1e-6                  # first update sets the scale outright

    for _ in range(200):                                  # then a long run of small values
        norm.update(np.full(100, 0.1))
    assert norm.scale < 0.2                               # forgets the early spike, tracks the recent RMS


def test_intrinsic_reward_is_normalized_not_vanishing():
    """After the running std warms up, the bonus stays O(η)-scale — it must not collapse to ~0
    the way the un-normalized raw error did."""
    module = build_module(ICMConfig(intrinsic_scale=0.1))
    rng = np.random.default_rng(2)

    def batch() -> Transitions:
        return Transitions(
            states=rng.integers(0, 256, (64, 4, 84, 84), np.uint8),
            actions=rng.integers(0, N_ACTIONS, 64).astype(np.int64),
            next_states=rng.integers(0, 256, (64, 4, 84, 84), np.uint8),
            dones=np.zeros(64, np.float32),
        )

    module.intrinsic_reward(batch())          # warm up the running std
    reward = module.intrinsic_reward(batch())
    assert reward.mean() > 1e-3               # alive, not the ~1e-5 of the un-normalized version
    assert np.isfinite(reward).all()


def test_intrinsic_reward_is_nonnegative_per_transition():
    reward = build_module().intrinsic_reward(fake_transitions(4))
    assert reward.shape == (4,) and reward.dtype == np.float32
    assert np.all(reward >= 0.0)   # bonus is η · squared feature error


def test_intrinsic_reward_masks_done_transitions():
    """A done-transition crossed an auto-reset boundary, so its curiosity bonus must be zero."""
    dones = np.array([True, False, True])
    reward = build_module().intrinsic_reward(fake_transitions(3, dones=dones))
    assert reward[0] == 0.0 and reward[2] == 0.0
    assert reward[1] >= 0.0


def test_curiosity_module_learn_returns_finite_metrics():
    metrics = build_module(ICMConfig(epochs=2, num_minibatches=2)).learn(fake_transitions(8))
    assert isinstance(metrics, ICMMetrics)
    assert {"inverse_loss", "forward_loss"} == metrics.as_dict().keys()
    assert all(np.isfinite(v) for v in metrics.as_dict().values())


def _collect_rollout(agent: PolicyAgent, n_envs: int, steps: int) -> tuple[RolloutBuffer, np.ndarray]:
    states = fake_states(n_envs)
    buffer = RolloutBuffer()
    for _ in range(steps):
        actions, log_probs, values = agent.act(states)
        buffer.add(
            states=states, actions=actions, log_probs=log_probs, values=values,
            rewards=np.ones(n_envs, dtype=np.float32), dones=np.zeros(n_envs, dtype=np.float32),
            next_states=states,
        )
    return buffer, agent.bootstrap_values(states)


def test_icm_learner_learn_runs_and_merges_ppo_and_icm_metrics():
    net = ActorCriticNet(n_actions=N_ACTIONS)   # shared: agent acts, PPOLearner updates
    agent = PolicyAgent(net=net, action_space=Discrete(N_ACTIONS), config=AgentConfig(device=CPU))
    learner = learner_builder("icm")(agent, CPU)
    assert isinstance(learner, ICMLearner)

    buffer, last_values = _collect_rollout(agent, n_envs=2, steps=4)
    metrics = learner.learn(rollout=buffer, last_values=last_values)
    assert isinstance(metrics, ICMLearnerMetrics)
    keys = metrics.as_dict().keys()
    assert {"policy_loss", "value_loss", "entropy", "approx_kl"} <= keys   # PPO's breakdown
    assert {"inverse_loss", "forward_loss", "intrinsic_reward"} <= keys    # ICM's stats
    assert all(np.isfinite(v) for v in metrics.as_dict().values())
    assert isinstance(learner.weights(), dict)   # only the PPO policy is checkpointed


def test_only_icm_gets_the_icm_learner():
    from rl_ablations.models.ppo import PPOLearner

    net = ActorCriticNet(n_actions=N_ACTIONS)
    agent = PolicyAgent(net=net, action_space=Discrete(N_ACTIONS), config=AgentConfig(device=CPU))
    assert isinstance(learner_builder("icm")(agent, CPU), ICMLearner)
    assert isinstance(learner_builder("ppo")(agent, CPU), PPOLearner)   # PPO stays PPO
