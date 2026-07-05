"""The `DQNConfig` type — DQN algorithm hyperparameters."""
from __future__ import annotations

from typing import NamedTuple


class DQNConfig(NamedTuple):
    """DQN learning hyperparameters, used by `DQNLearner`. (Exploration ε + device live
    in AgentConfig; the replay buffer size lives in the run Config.)

    Defaults are tuned for a real parallel training run on a GPU (large batch to keep the
    GPU busy, a long warm-up to fill the buffer first). Tests and quick smokes pass their
    own small explicit configs."""
    batch_size: int = 256           # large batch -> meaningful GPU work per gradient step
    gamma: float = 0.99             # discount on future reward
    lr: float = 1e-4                # Adam learning rate
    learning_starts: int = 20_000   # fill the buffer this much before training begins
    train_every: int = 8            # gradient step every N collected transitions
    target_sync_every: int = 2_500  # copy live weights into the target net every N steps
    clip_reward: bool = True        # clip per-step reward to [-1, 1] (one loss scale)
