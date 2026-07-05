"""The `EpisodicKNNConfig` type — kNN episodic-novelty (NGU-style) hyperparameters.

Novelty is computed from the policy's learned feature φ(s) and a per-episode memory of past φ — no
trainable curiosity network. The pure-curiosity knobs (extrinsic 0.0, entropy 0.02, η 0.5) match the
rndf/rnd_pc pilots so this is a drop-in third arm of the same A/B. Kernel constants follow Never Give
Up (Badia et al. 2020); the base RL knobs (γ, GAE, clip) stay in `PPOConfig`.
"""
from __future__ import annotations

from typing import NamedTuple


class EpisodicKNNConfig(NamedTuple):
    """kNN episodic-novelty hyperparameters, used by `EpisodicKNNModule`/`EpisodicKNNLearner`."""
    intrinsic_scale: float = 0.5   # η — weight of the (EMA-normalized, ~unit-scale) novelty bonus
    extrinsic_reward_scale: float = 0.0  # PURE CURIOSITY (matched to the rndf/rnd_pc pilots)
    entropy_coef: float = 0.02     # collapse insurance for pure curiosity (matched to the pilots)

    k: int = 10                    # number of nearest neighbours summed into the novelty kernel
    memory_capacity: int = 2000    # per-env episodic ring-buffer size (caps kNN cost; drops oldest)
    kernel_eps: float = 1e-3       # ε in the NGU kernel K = ε / (d²/d̄² + ε)
    pseudo_count: float = 1e-3     # c in reward = 1 / (√Σ K + c) — bounds the reward when memory is sparse
    reward_max: float = 5.0        # hard cap on raw novelty (NGU's L) so a near-empty memory can't spike
    d2_mean_decay: float = 0.99    # EMA decay for d̄², the running mean of the kNN squared distances
    normalizer_decay: float = 0.99  # EMA decay for the reward-normalizer's magnitude estimate
