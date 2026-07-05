"""The `ICMConfig` type — Intrinsic Curiosity Module hyperparameters."""
from __future__ import annotations

from typing import NamedTuple


class ICMConfig(NamedTuple):
    """ICM hyperparameters, used by `CuriosityModule`. The base RL algorithm's knobs (rollout
    length, γ, GAE, PPO clip) stay in `PPOConfig`; these govern only the curiosity module and
    how much its bonus counts. Defaults follow the paper's Mario recipe."""
    feature_dim: int = 512        # width of the learned feature space φ
    beta: float = 0.2             # inverse/forward loss mix: (1-β)·inverse + β·forward
    intrinsic_scale: float = 0.5  # η — weight of the (EMA-normalized, ~unit-scale) curiosity reward
    extrinsic_reward_scale: float = 0.0  # scale on the game reward the policy learns from. 0.0 =
                                  # *pure curiosity* (the paper's headline: no game reward at all);
                                  # >0 layers curiosity on top of PPO's usual reward (e.g. 0.1).
    entropy_coef: float = 0.025   # entropy bonus for the wrapped PPO — above PPO's 0.01 to keep the
                                  # policy exploring under the noisy curiosity reward, but not so
                                  # high it drifts to uniform-random once curiosity saturates.
                                  # (Bracketed empirically: 0.01 collapses to determinism, 0.05 → random.)
    normalizer_decay: float = 0.99  # EMA decay for the reward-normalizer's magnitude estimate
    lr: float = 1e-3              # Adam learning rate for the ICM
    epochs: int = 4               # passes over each rollout's transitions
    num_minibatches: int = 4      # minibatches the flattened transitions are split into
