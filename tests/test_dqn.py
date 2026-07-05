"""Tests for the DQN core: network, replay buffer, agent, learner.

All CPU + synthetic data — no ROM, no MPS — so these stay fast and deterministic.
"""
import numpy as np
import torch
from gym.spaces import Discrete

from rl_factory.data_classes import AgentConfig
from rl_factory.data_classes import Transition
from rl_ablations.models.dqn import DQNAgent, DQNConfig, DQNLearner, QNetwork
from rl_factory.data_classes import ReplayBuffer

N_ACTIONS = 7
CPU = torch.device("cpu")
CPU_CONFIG = AgentConfig(device=CPU)


def fake_state() -> np.ndarray:
    """A synthetic (4, 84, 84) uint8 observation like the env produces."""
    return np.zeros((4, 84, 84), dtype=np.uint8)


def make_agent(config: AgentConfig = CPU_CONFIG) -> DQNAgent:
    return DQNAgent(q_network=QNetwork(n_actions=N_ACTIONS), action_space=Discrete(N_ACTIONS), config=config)


def test_qnetwork_outputs_one_value_per_action():
    net = QNetwork(n_actions=N_ACTIONS)
    out = net(torch.zeros(2, 4, 84, 84))   # batch of 2
    assert out.shape == (2, N_ACTIONS)


def test_dqn_agent_acts_greedily_when_evaluating():
    agent = make_agent()
    action = int(agent.act(fake_state()[None]).actions[0])   # epsilons=None -> greedy
    assert 0 <= action < N_ACTIONS


def test_dqn_agent_act_shapes_and_range():
    agent = make_agent()
    states = np.zeros((5, 4, 84, 84), dtype=np.uint8)
    actions = agent.act(states=states, epsilons=np.zeros(5, dtype=np.float32)).actions
    assert actions.shape == (5,) and actions.dtype == np.int64
    assert np.all((0 <= actions) & (actions < N_ACTIONS))


def test_dqn_agent_greedy_matches_direct_argmax():
    """With no ε the batched actions must equal the raw argmax over the Q-network output."""
    agent = make_agent()
    states = np.random.randint(0, 256, size=(3, 4, 84, 84), dtype=np.uint8)
    greedy = agent.act(states=states).actions   # epsilons=None -> pure greedy
    q_values = agent.net(torch.as_tensor(states, dtype=torch.float32, device=CPU))
    assert np.array_equal(greedy, q_values.argmax(dim=1).cpu().numpy())


def test_dqn_agent_weights_roundtrip():
    """load_weights(weights()) makes two agents agree — the checkpoint / eval load path."""
    source, target = make_agent(), make_agent()
    target.load_weights(weights=source.weights())
    states = fake_state()[None]
    assert np.array_equal(source.act(states).actions, target.act(states).actions)


def test_replay_buffer_respects_capacity():
    buffer = ReplayBuffer(capacity=3)
    for i in range(5):
        transition = Transition(
            state=fake_state(),
            action=i,
            reward=1.0,
            next_state=fake_state(),
            done=False,
        )
        buffer.push(transition=transition)
    assert len(buffer) == 3   # oldest two evicted by the circular buffer


def test_replay_buffer_sample_shapes_and_dtypes():
    buffer = ReplayBuffer(capacity=100)
    for _ in range(50):
        transition = Transition(
            state=fake_state(),
            action=1,
            reward=0.5,
            next_state=fake_state(),
            done=False,
        )
        buffer.push(transition=transition)

    batch = buffer.sample(batch_size=8, device=CPU)
    assert batch.states.shape == (8, 4, 84, 84)
    assert batch.next_states.shape == (8, 4, 84, 84)
    assert batch.states.dtype == torch.float32
    assert batch.actions.shape == (8,) and batch.actions.dtype == torch.int64
    assert batch.rewards.shape == (8,) and batch.dones.shape == (8,)


def test_dqn_agent_fixed_epsilon_from_config():
    assert make_agent(AgentConfig(device=CPU, epsilon=0.25)).epsilon == 0.25
    assert make_agent().epsilon == 0.0   # default: greedy


def test_dqn_learner_trains_a_step():
    """DQNLearner gates on warm-up, then does a real TD update once the buffer fills."""
    config = DQNConfig(learning_starts=4, batch_size=2, train_every=1, target_sync_every=2)
    buffer = ReplayBuffer(capacity=100)
    learner = DQNLearner(q_network=QNetwork(n_actions=N_ACTIONS), device=CPU, buffer=buffer, config=config)

    assert learner.learn() is None   # buffer empty -> no learning yet

    for _ in range(config.learning_starts):
        transition = Transition(
            state=fake_state(),
            action=1,
            reward=1.0,
            next_state=fake_state(),
            done=False,
        )
        buffer.push(transition=transition)

    metrics = learner.learn()
    assert metrics is not None and np.isfinite(metrics.loss)   # buffer full enough -> gradient step
    assert isinstance(learner.weights(), dict)
