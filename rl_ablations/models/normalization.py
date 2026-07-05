"""Running-statistics normalizers shared by the curiosity models (ICM, RND).

Two flavours, both about keeping an intrinsic-reward pipeline numerically sane:

  - `RewardNormalizer` — an EMA of a scalar's root-mean-square, for rescaling a curiosity reward
    to ~unit scale. An EMA (not a cumulative std) so it *forgets* the large errors of the untrained
    early phase and tracks the recent magnitude — otherwise late rewards get crushed toward zero.
  - `RunningMeanStd` — a cumulative per-element mean/variance over a stream of arrays, for
    whitening observations before they hit a fixed random network (RND). The random target's output
    scale depends entirely on its input scale, so un-normalized pixels make it unlearnable.
"""
from __future__ import annotations

import math

import numpy as np


class RewardNormalizer:
    """Adaptive scale for a scalar reward — an EMA of its root-mean-square.

    Divide a reward by `scale` to keep it ~unit-magnitude even as its raw values drift. The EMA
    tracks the *recent* magnitude (a cumulative std would stay inflated by early outliers and then
    suppress every later reward). Uses the mean-square (RMS), not the variance, so it reflects
    magnitude and can't blow up when a batch's values happen to have little spread."""

    def __init__(self, decay: float = 0.99) -> None:
        self._decay = decay
        self._mean_sq: float | None = None   # EMA of E[value²]; None until the first update

    def update(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        batch_mean_sq = float(np.square(values).mean())
        self._mean_sq = (
            batch_mean_sq if self._mean_sq is None
            else self._decay * self._mean_sq + (1.0 - self._decay) * batch_mean_sq
        )

    @property
    def scale(self) -> float:
        """The current RMS magnitude estimate (1.0 before the first update)."""
        return math.sqrt(self._mean_sq) if self._mean_sq else 1.0


class RunningMeanStd:
    """Cumulative per-element mean/variance over a stream of same-shaped arrays (Chan's update).

    `normalize(x)` returns the whitened, clipped array `(x − mean) / std`, clamped to ±`clip`.
    Whitening is *not* cosmetic for RND: the frozen random target maps inputs to outputs whose scale
    follows the input scale, so raw [0, 255] pixels give wild targets the predictor can't fit."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4, clip: float = 5.0) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self._count = epsilon    # pseudo-count so the first normalize is well-defined
        self._clip = clip

    def update(self, batch: np.ndarray) -> None:
        """Fold in a batch (B, *shape) of samples."""
        if batch.shape[0] == 0:
            return
        batch = batch.astype(np.float64)
        batch_mean, batch_var, batch_count = batch.mean(axis=0), batch.var(axis=0), batch.shape[0]
        delta = batch_mean - self.mean
        total = self._count + batch_count
        self.mean += delta * batch_count / total
        m_a, m_b = self.var * self._count, batch_var * batch_count
        self.var = (m_a + m_b + np.square(delta) * self._count * batch_count / total) / total
        self._count = total

    def normalize(self, batch: np.ndarray) -> np.ndarray:
        """Whiten and clip a batch to ±clip, as float32."""
        whitened = (batch.astype(np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(whitened, -self._clip, self._clip).astype(np.float32)
