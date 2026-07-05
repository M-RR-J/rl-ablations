"""EpisodicMemory — a fixed-capacity ring buffer of feature vectors for one env's current episode.

The store behind kNN episodic novelty (`EpisodicKNNModule`). One per parallel env; it accumulates the
φ embeddings visited *this episode* and is `reset()` at each episode boundary (that's what makes the
novelty *episodic* — "have I been near here THIS episode", not ever). A ring buffer (drop-oldest at
capacity) bounds both memory and the per-query kNN cost for long episodes.

Deliberately tiny and numpy-only: novelty is a distance computation over stored vectors, no training.
"""
from __future__ import annotations

import numpy as np


class EpisodicMemory:
    """A capacity-bounded ring buffer of `dim`-vectors; supports add / reset / squared-distance query."""

    def __init__(self, capacity: int, dim: int) -> None:
        self._data = np.zeros((capacity, dim), dtype=np.float32)
        self._capacity = capacity
        self._count = 0     # number of valid rows (< capacity until the ring fills)
        self._ptr = 0       # next write index (wraps)

    @property
    def count(self) -> int:
        """How many embeddings are currently stored (0 right after `reset`)."""
        return self._count

    def add(self, embedding: np.ndarray) -> None:
        """Store one embedding, overwriting the oldest once full."""
        self._data[self._ptr] = embedding
        self._ptr = (self._ptr + 1) % self._capacity
        self._count = min(self._count + 1, self._capacity)

    def reset(self) -> None:
        """Forget the episode — called at a done boundary so novelty restarts from empty."""
        self._count = 0
        self._ptr = 0

    def squared_distances(self, embedding: np.ndarray) -> np.ndarray:
        """Squared Euclidean distances from `embedding` to every stored vector, (count,)."""
        return np.square(self._data[: self._count] - embedding).sum(axis=1)
