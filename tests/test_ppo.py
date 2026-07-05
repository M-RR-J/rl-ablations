"""Tests for the PPO core: actor-critic net, policy agent, GAE, rollout buffer, learner.

All CPU + synthetic data (no ROM, no MPS) so they stay fast and deterministic.
"""
import numpy as np
import torch
from gym.spaces import Discrete

from rl_factory.data_classes import AgentConfig
from rl_ablations.models.ppo import ActorCriticNet, PPOConfig, PPOLearner, PPOMetrics, PolicyAgent
from rl_factory.training.rollout import RolloutBuffer, compute_gae

N_ACTIONS = 7
CPU = torch.device("cpu")


def fake_states(n: int) -> np.ndarray:
    return np.zeros((n, 4, 84, 84), dtype=np.uint8)


def test_actor_critic_outputs_logits_and_value():
    net = ActorCriticNet(n_actions=N_ACTIONS)
    logits, value = net(torch.zeros(3, 4, 84, 84))
    assert logits.shape == (3, N_ACTIONS)
    assert value.shape == (3,)            # value head squeezed to per-sample scalar


def test_policy_agent_acts_within_action_space():
    agent = PolicyAgent(net=ActorCriticNet(n_actions=N_ACTIONS), action_space=Discrete(N_ACTIONS))
    action = int(agent.act(np.zeros((1, 4, 84, 84), dtype=np.uint8)).actions[0])
    assert 0 <= action < N_ACTIONS


def test_gae_discounted_sum_when_gamma_lambda_one():
    """With γ=λ=1 and zero values, returns are the plain reward-to-go."""
    rewards = np.array([[1.0], [1.0]], dtype=np.float32)   # (T=2, N=1)
    values = np.zeros((2, 1), dtype=np.float32)
    dones = np.zeros((2, 1), dtype=np.float32)
    advantages, returns = compute_gae(
        rewards=rewards, values=values, dones=dones,
        last_values=np.zeros(1, dtype=np.float32), gamma=1.0, gae_lambda=1.0,
    )
    assert returns[0, 0] == 2.0 and returns[1, 0] == 1.0   # reward-to-go: r0+r1, then r1
    assert advantages[0, 0] == 2.0 and advantages[1, 0] == 1.0


def test_gae_done_cuts_the_bootstrap():
    """A done at t=0 stops reward from t=1 leaking back into t=0's advantage."""
    rewards = np.array([[1.0], [1.0]], dtype=np.float32)
    values = np.zeros((2, 1), dtype=np.float32)
    dones = np.array([[1.0], [0.0]], dtype=np.float32)     # episode ends at t=0
    advantages, returns = compute_gae(
        rewards=rewards, values=values, dones=dones,
        last_values=np.zeros(1, dtype=np.float32), gamma=1.0, gae_lambda=1.0,
    )
    assert returns[0, 0] == 1.0    # only r0, no future


def test_rollout_buffer_flattens_and_minibatches_cover_all_samples():
    horizon, n_envs = 3, 2
    buffer = RolloutBuffer()
    for _ in range(horizon):
        buffer.add(
            states=fake_states(n_envs),
            actions=np.zeros(n_envs, dtype=np.int64),
            log_probs=np.zeros(n_envs, dtype=np.float32),
            values=np.zeros(n_envs, dtype=np.float32),
            rewards=np.ones(n_envs, dtype=np.float32),
            dones=np.zeros(n_envs, dtype=np.float32),
            next_states=fake_states(n_envs),
        )
    buffer.compute_advantages(last_values=np.zeros(n_envs, dtype=np.float32), gamma=0.99, gae_lambda=0.95)

    seen = 0
    for batch in buffer.minibatches(num_minibatches=2, device=CPU):
        assert batch.states.shape[1:] == (4, 84, 84)
        seen += batch.states.shape[0]
    assert seen == horizon * n_envs    # every (T·N) sample appears once


def test_ppo_learner_learn_runs_and_returns_metrics():
    config = PPOConfig(epochs=2, num_minibatches=2)
    net = ActorCriticNet(n_actions=N_ACTIONS)   # agent acts, learner updates — one shared net
    agent = PolicyAgent(net=net, action_space=Discrete(N_ACTIONS), config=AgentConfig(device=CPU))
    learner = PPOLearner(net=net, device=CPU, config=config)

    n_envs = 2
    states = fake_states(n_envs)
    buffer = RolloutBuffer()
    for _ in range(4):   # collect a tiny rollout using the agent's policy
        actions, log_probs, values = agent.act(states)
        assert actions.shape == (n_envs,) and log_probs.shape == (n_envs,) and values.shape == (n_envs,)
        buffer.add(
            states=states, actions=actions, log_probs=log_probs, values=values,
            rewards=np.ones(n_envs, dtype=np.float32), dones=np.zeros(n_envs, dtype=np.float32),
            next_states=states,
        )

    # learn() scales reward, runs GAE (bootstrapped from last_values), and does the PPO update.
    metrics = learner.learn(rollout=buffer, last_values=agent.bootstrap_values(states))
    assert isinstance(metrics, PPOMetrics)
    assert {"policy_loss", "value_loss", "entropy", "approx_kl"} == metrics.as_dict().keys()
    assert all(np.isfinite(v) for v in metrics.as_dict().values())
    assert isinstance(learner.weights(), dict)
