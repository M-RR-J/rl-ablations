"""RNDModule — the Random Network Distillation reward + predictor training over a rollout.

Owns the frozen-target/trainable-predictor `RNDNetworks`, its optimizer, and two normalizers, and
turns a rollout's `Transitions` into the two things an RND learner needs:

  - `intrinsic_reward(transitions)` — the novelty bonus for each arrived state: the predictor's
    error against the frozen random target on the (whitened) next observation, EMA-normalized and
    scaled by η, (T·N,). Big for states the predictor has never been trained near (novel), ~0 for
    states it's seen a lot (familiar). No next-state prediction, so it doesn't saturate on Mario's
    redundant frames the way ICM's forward model did.
  - `learn(transitions)` — trains the predictor to match the target on those observations
    (distillation), which is what makes visited states cheap to predict next time. Returns the mean
    distillation loss.

Two normalizers, both essential (per the paper): the observations are whitened before the networks
(the fixed random target is unlearnable on raw pixels), and the reward is divided by its running
magnitude so the bonus stays ~unit-scale as the predictor improves.

The RND nets have no bearing on acting/evaluation (the policy is a plain PPO `PolicyAgent`), so they
are training-only and not checkpointed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch

from rl_ablations.models.normalization import RewardNormalizer, RunningMeanStd
from rl_ablations.models.rnd.config import RNDConfig
from rl_ablations.models.rnd.model import RNDNetworks

if TYPE_CHECKING:
    from rl_factory.training.rollout import Transitions


class RNDModule:
    """`RNDNetworks` + Adam + obs/reward normalizers; scores novelty and distills the predictor."""

    def __init__(
        self,
        net: RNDNetworks,
        device: torch.device,
        obs_shape: tuple[int, ...],
        config: RNDConfig = RNDConfig(),
    ) -> None:
        self._config = config
        self._device = device
        self._net = net.to(device=device)
        self._optimizer = torch.optim.Adam(params=self._net.predictor.parameters(), lr=config.lr)
        self._obs_norm = RunningMeanStd(shape=obs_shape, clip=config.obs_clip)
        self._reward_norm = RewardNormalizer(decay=config.normalizer_decay)

    @property
    def config(self) -> RNDConfig:
        return self._config

    @torch.no_grad()
    def intrinsic_reward(self, transitions: Transitions) -> np.ndarray:
        """Novelty bonus per transition, (T·N,) float32, zeroed on done-steps (whose `next_states`
        are the auto-reset boundary — a familiar start frame anyway).

        Observations are whitened with running stats (updated here, on the real visited states);
        the raw error is then divided by its EMA magnitude and scaled by η."""
        valid = 1.0 - transitions.dones
        self._obs_norm.update(transitions.next_states[valid > 0])
        normed = self._obs_norm.normalize(transitions.next_states)
        error = self._prediction_error(normed).cpu().numpy()
        self._reward_norm.update(error[valid > 0])
        reward = self._config.intrinsic_scale * error / (self._reward_norm.scale + 1e-8)
        return (reward * valid).astype(np.float32)

    def learn(self, transitions: Transitions) -> float:
        """Distill: train the predictor toward the frozen target on the rollout's observations.
        Returns the mean distillation loss. Uses the obs-norm stats fixed by `intrinsic_reward`."""
        normed = self._obs_norm.normalize(transitions.next_states)   # whiten with current stats
        valid = (1.0 - transitions.dones).astype(np.float32)
        losses = []
        for _ in range(self._config.epochs):
            for idx in self._minibatches(len(normed)):
                losses.append(self._distill_step(normed[idx], valid[idx]))
        return float(np.mean(losses))

    def _prediction_error(self, normed: np.ndarray) -> torch.Tensor:
        """Per-sample ‖predictor(o) − target(o)‖² over the embedding, (B,). No grad (scoring only)."""
        obs = self._to_float(normed)
        return (self._net.predicted_features(obs) - self._net.target_features(obs)).pow(2).sum(dim=1)

    def _distill_step(self, normed: np.ndarray, valid: np.ndarray) -> float:
        """One SGD step training the predictor toward the (detached, frozen) target; masked to the
        non-done observations. Returns the minibatch's distillation loss."""
        obs = self._to_float(normed)
        target = self._net.target_features(obs).detach()   # frozen target — never trained
        per_sample = (self._net.predicted_features(obs) - target).pow(2).sum(dim=1)
        loss = _masked_mean(per_sample, mask=self._to_float(valid))
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        return loss.item()

    def _minibatches(self, n: int) -> Iterator[np.ndarray]:
        """One epoch's worth of shuffled index chunks (called once per epoch)."""
        yield from np.array_split(np.random.permutation(n), self._config.num_minibatches)

    def _to_float(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self._device)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of `values` over the entries where `mask` is 1, guarding an all-masked minibatch."""
    return (values * mask).sum() / mask.sum().clamp(min=1.0)
