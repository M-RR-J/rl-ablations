"""DQN: the Nature value-based method — policy, learner, buffer, and a factory.

`DQNAgent` is the **policy** (greedy `act` + ε schedule); `DQNLearner` is the trainer
(target net + TD update over a replay buffer); `factory.build` builds them over one
shared Q-network. Import from the package (`from rl_ablations.models.dqn import DQNAgent,
DQNLearner`); search for a piece by its file (`agent.py`, `learner.py`, `model.py`,
`config.py`, `factory.py`). The generic `ReplayBuffer` lives in `training/`.
"""
from rl_ablations.models.dqn.agent import DQNActionBatch, DQNAgent
from rl_ablations.models.dqn.config import DQNConfig
from rl_ablations.models.dqn.learner import DQNLearner, DQNMetrics
from rl_ablations.models.dqn.model import QNetwork

__all__ = ["DQNActionBatch", "DQNAgent", "DQNConfig", "DQNLearner", "DQNMetrics", "QNetwork"]
