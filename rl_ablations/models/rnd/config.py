"""The `RNDConfig` type — Random Network Distillation hyperparameters."""
from __future__ import annotations

from typing import NamedTuple


class RNDConfig(NamedTuple):
    """RND hyperparameters, used by `RNDModule`/`RNDLearner`. Like ICM, the base RL knobs (γ, GAE,
    clip) stay in `PPOConfig`; these govern the curiosity module and how it's weighed. Defaults
    follow the paper's recipe, adapted to our single-value-head first cut."""
    feature_dim: int = 512        # width of the target/predictor output embedding
    intrinsic_scale: float = 0.5  # η — weight of the (EMA-normalized, ~unit-scale) novelty bonus
    extrinsic_reward_scale: float = 0.1  # scale on the game reward the policy learns from.
                                  # 0.1 = *curiosity-as-bonus* (game reward drives rightward
                                  # progress, RND novelty helps escape local traps — aimed at
                                  # actually finishing 1-1). Set 0.0 for pure curiosity.
    entropy_coef: float = 0.01    # PPO's default — with the extrinsic reward providing a stable
                                  # directional signal, no elevated entropy is needed (that was
                                  # only to stop the *pure*-curiosity policy from collapsing).
    normalizer_decay: float = 0.99  # EMA decay for the reward-normalizer's magnitude estimate
    obs_clip: float = 5.0         # clip whitened observations to ±this before the RND networks
    lr: float = 1e-4              # Adam learning rate for the predictor
    epochs: int = 4               # passes over each rollout's observations
    num_minibatches: int = 4      # minibatches the flattened observations are split into
