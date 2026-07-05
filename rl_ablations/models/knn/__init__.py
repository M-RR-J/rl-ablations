"""kNN episodic novelty: NGU-style count-based curiosity (Badia et al. 2020) over the policy's learned
feature φ(s), layered on PPO.

The `knn` model *is* PPO — the same `PolicyAgent` acts — with an `EpisodicKNNLearner` that wraps a
`PPOLearner` and an `EpisodicKNNModule`. Novelty of an arrived state = how sparse its neighbourhood is
in a per-episode memory of past φ (1/√Σ kernel over the k nearest neighbours), with the memory reset
each episode. Unlike distillation ([[rndf]], which saturated), a memory signal can't die: a fresh
episode is empty, so novelty is always available. There is no trainable curiosity network.

Motivation and the saturation it fixes: `docs/tutorials/knn_episodic_novelty.md` (builds on
`rnd_on_features_and_byol.md`). This is the follow-up experiment to the rndf collapse.

Import from the package (`from rl_ablations.models.knn import EpisodicKNNLearner, EpisodicKNNModule`); search a
piece by its file (`memory.py`, `module.py`, `learner.py`, `config.py`, `factory.py`).
"""
from rl_ablations.models.knn.config import EpisodicKNNConfig
from rl_ablations.models.knn.learner import EpisodicKNNLearner, EpisodicKNNLearnerMetrics
from rl_ablations.models.knn.memory import EpisodicMemory
from rl_ablations.models.knn.module import EpisodicKNNModule

__all__ = [
    "EpisodicKNNConfig",
    "EpisodicKNNLearner",
    "EpisodicKNNLearnerMetrics",
    "EpisodicKNNModule",
    "EpisodicMemory",
]
