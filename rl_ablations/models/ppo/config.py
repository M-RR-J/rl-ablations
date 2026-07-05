"""The `PPOConfig` type — PPO algorithm hyperparameters."""
from __future__ import annotations

from typing import NamedTuple


class PPOConfig(NamedTuple):
    """PPO learning hyperparameters, used by `PPOLearner`. (The number of parallel envs is a
    parallelization knob and lives in `TrainerConfig.n_actors`; the learner device in
    `AgentConfig`.) Defaults follow the common Atari/Mario PPO recipe."""
    rollout_length: int = 128       # steps collected per env per iteration (T)
    gamma: float = 0.99             # discount on future reward
    gae_lambda: float = 0.95        # GAE bias/variance trade-off (λ)
    clip_eps: float = 0.1           # PPO probability-ratio clip (1±ε)
    epochs: int = 4                 # passes over each rollout
    num_minibatches: int = 4        # minibatches the flattened rollout is split into
    value_coef: float = 0.5         # weight of the value loss
    entropy_coef: float = 0.01      # entropy bonus (keeps the policy exploring)
    lr: float = 2.5e-4              # Adam learning rate
    max_grad_norm: float = 0.5      # global gradient-norm clip
    normalize_advantage: bool = True  # standardize advantages per minibatch
    reward_scale: float = 0.1       # scale rewards for learning (Mario's raw rewards reach
                                    # ~thousands -> keeps the value target / loss in range)
