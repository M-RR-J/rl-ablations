"""EpisodicKNNModule — kNN episodic-novelty reward (NGU-style) over the policy's learned feature φ.

The count-based cousin of `RNDModule`/`FeatureRNDModule`, built to dodge the failure that killed
rndf: a distillation predictor fits a compact feature manifold almost instantly, so novelty saturates
to ~0. A *memory* signal can't saturate that way — each episode starts with an empty memory, so novel
states are always novel again, no matter how long training has run.

Same `intrinsic_reward` / `learn` contract as the other curiosity modules, but two things differ:

  - There is **no trainable network** — novelty is computed from φ(s') (the policy's shared feature,
    detached) and a per-env `EpisodicMemory`. `learn()` therefore does no gradient step; it just
    reports the mean memory occupancy.
  - `intrinsic_reward` is **stateful and order-dependent**: it must be called exactly once per rollout,
    in temporal order, because it accumulates each visited φ into its env's memory and `reset()`s that
    memory at every done boundary. Per-env memories persist *across* rollouts (an episode spans many).

Novelty for a state = 1 / (√Σ K(φ, neighbour) + c) over its k nearest neighbours in memory, with the
NGU kernel K = ε / (d²/d̄² + ε) and d̄² a running mean of the kNN distances. Few/far neighbours (novel)
→ small Σ K → large reward; a crowded neighbourhood (familiar) → large Σ K → small reward. The raw
reward is capped (`reward_max`), η-scaled, and EMA-normalized to ~unit scale like the other modules.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from rl_ablations.models.knn.config import EpisodicKNNConfig
from rl_ablations.models.knn.memory import EpisodicMemory
from rl_ablations.models.normalization import RewardNormalizer

if TYPE_CHECKING:
    from rl_factory.training.rollout import Transitions


class FeatureEncoder(Protocol):
    """Anything that maps raw [0,255] observations to features φ — the space novelty is measured in.
    Satisfied by `ActorCriticNet` (the critic's feature, used by `knn`) and `ICMNet` (an inverse-
    dynamics feature, used by `knn_idf`), so the same episodic-kNN scoring works over either."""

    def encode(self, x: torch.Tensor) -> torch.Tensor: ...


class EpisodicKNNModule:
    """Per-env episodic memories of φ + the NGU novelty kernel; scores curiosity, trains nothing."""

    def __init__(
        self,
        encoder: FeatureEncoder,
        device: torch.device,
        feature_dim: int,
        rollout_length: int,
        config: EpisodicKNNConfig = EpisodicKNNConfig(),
    ) -> None:
        self._config = config
        self._device = device
        self._encoder = encoder   # the feature space novelty lives in; only read here (φ is detached)
        self._feature_dim = feature_dim
        self._rollout_length = rollout_length
        self._reward_norm = RewardNormalizer(decay=config.normalizer_decay)
        self._memories: list[EpisodicMemory] | None = None   # one per env; sized on the first call
        self._d2_mean: float | None = None   # running mean of kNN squared distances (kernel normalizer)

    @property
    def config(self) -> EpisodicKNNConfig:
        return self._config

    @torch.no_grad()
    def intrinsic_reward(self, transitions: Transitions) -> np.ndarray:
        """Episodic novelty per transition, (T·N,) float32, zeroed on done-steps (which also reset the
        env's memory). STATEFUL: call once per rollout, in order — it accumulates φ into each env's
        memory and resets at episode boundaries. Novel neighbourhoods score high, crowded ones low."""
        features = self._features(transitions.next_states)          # (T·N, D)
        horizon, n_envs = self._rollout_length, len(transitions) // self._rollout_length
        features = features.reshape(horizon, n_envs, self._feature_dim)
        dones = transitions.dones.reshape(horizon, n_envs)
        if self._memories is None:
            self._memories = [EpisodicMemory(self._config.memory_capacity, self._feature_dim)
                              for _ in range(n_envs)]

        reward = np.zeros((horizon, n_envs), dtype=np.float32)
        for env in range(n_envs):
            memory = self._memories[env]
            for step in range(horizon):
                if dones[step, env] > 0:            # episode boundary: mask reward, forget the episode
                    memory.reset()
                    continue
                embedding = features[step, env]
                reward[step, env] = self._novelty(embedding=embedding, memory=memory)
                memory.add(embedding)

        flat = reward.reshape(-1)
        valid = 1.0 - transitions.dones
        self._reward_norm.update(flat[valid > 0])
        return (self._config.intrinsic_scale * flat / (self._reward_norm.scale + 1e-8)).astype(np.float32)

    def learn(self, transitions: Transitions) -> float:
        """No gradient step — the module has no parameters. Returns mean episodic-memory occupancy (a
        useful health signal: it should grow within episodes and drop to ~0 at resets)."""
        if not self._memories:
            return 0.0
        return float(np.mean([memory.count for memory in self._memories]))

    def _novelty(self, embedding: np.ndarray, memory: EpisodicMemory) -> float:
        """The NGU episodic novelty of `embedding` against `memory`: 1/(√Σ K + c), capped. An empty
        memory (fresh episode) is maximally novel."""
        if memory.count == 0:
            return self._config.reward_max
        squared = memory.squared_distances(embedding)
        k = min(self._config.k, memory.count)
        nearest = np.partition(squared, k - 1)[:k]   # the k smallest squared distances
        self._update_d2_mean(float(nearest.mean()))
        eps = self._config.kernel_eps
        kernel = eps / (nearest / (self._d2_mean + 1e-8) + eps)   # NGU kernel, per neighbour
        similarity = math.sqrt(float(kernel.sum()))
        reward = 1.0 / (similarity + self._config.pseudo_count)
        return min(reward, self._config.reward_max)

    def _update_d2_mean(self, batch_mean: float) -> None:
        """EMA of the kNN squared-distance scale — normalizes the kernel so it's scale-free."""
        self._d2_mean = (
            batch_mean if self._d2_mean is None
            else self._config.d2_mean_decay * self._d2_mean + (1.0 - self._config.d2_mean_decay) * batch_mean
        )

    @torch.no_grad()
    def _features(self, obs: np.ndarray) -> np.ndarray:
        """The encoder's feature φ(obs), detached to numpy. `no_grad` — novelty only *reads* φ; the
        encoder is trained elsewhere (by PPO for `knn`, by the inverse-dynamics loss for `knn_idf`)."""
        x = torch.as_tensor(obs, dtype=torch.float32, device=self._device)
        return self._encoder.encode(x).cpu().numpy()
