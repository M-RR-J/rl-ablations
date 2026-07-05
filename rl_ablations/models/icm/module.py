"""CuriosityModule — the ICM's reward + self-supervised training over a rollout's transitions.

Owns an `ICMNet` and its optimizer, and turns a rollout's raw (s, a, s', done) `Transitions`
into the two things a curiosity learner needs:

  - `intrinsic_reward(transitions)` — the per-transition curiosity bonus: the forward-model error
    ‖φ̂(s') − φ(s')‖², normalized by its running std and scaled by η, (T·N,). Computed with the
    *current* ICM (constant across a rollout — it's trained only after collection — so a single
    batched pass here equals per-step scoring at collection time).
  - `learn(transitions)` — trains φ + both heads over the transitions ((1-β)·inverse + β·forward)
    and returns `ICMMetrics`.

Done-steps are masked in both: `VectorEnv` auto-resets, so the "next state" across an episode
boundary is the *new* episode's first frame — a spurious transition for the reward and losses.

The module holds no experience of its own — the `RolloutBuffer` is the store; the module just
reads its `transitions()`. The ICM has no bearing on acting or evaluation (the policy is a plain
PPO `PolicyAgent`), so these weights are training-only and are not checkpointed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from rl_ablations.models.icm.config import ICMConfig
from rl_ablations.models.icm.model import ICMNet
from rl_ablations.models.normalization import RewardNormalizer   # re-exported here for existing importers

if TYPE_CHECKING:
    from rl_factory.training.rollout import Transitions


class ICMMetrics(NamedTuple):
    """The ICM's per-rollout training stats (satisfies the `Metrics` protocol)."""

    inverse_loss: float   # cross-entropy of the action prediction (φ-shaping objective)
    forward_loss: float   # feature-space next-state prediction MSE

    def as_dict(self) -> dict[str, float]:
        return self._asdict()


class _ICMBatch(NamedTuple):
    """One ICM minibatch (tensors on the module's device)."""
    states: torch.Tensor       # (B, C, H, W) float32
    next_states: torch.Tensor  # (B, C, H, W) float32
    actions: torch.Tensor      # (B,) int64
    valid: torch.Tensor        # (B,) float32 — 0 on done-steps (auto-reset boundary), else 1


class CuriosityModule:
    """An `ICMNet` + Adam; scores curiosity and trains the ICM over a rollout's transitions."""

    def __init__(self, net: ICMNet, device: torch.device, config: ICMConfig = ICMConfig()) -> None:
        self._config = config
        self._device = device
        self._net = net.to(device=device)
        self._optimizer = torch.optim.Adam(params=self._net.parameters(), lr=config.lr)
        self._normalizer = RewardNormalizer(decay=config.normalizer_decay)   # adaptive reward scale

    @property
    def config(self) -> ICMConfig:
        return self._config

    @torch.no_grad()
    def intrinsic_reward(self, transitions: Transitions) -> np.ndarray:
        """The curiosity bonus per transition, (T·N,) float32, zeroed on done-steps (their
        `next_states` crossed an auto-reset boundary).

        The raw forward error is normalized by its adaptive (EMA) magnitude and then scaled by η —
        so the bonus stays ~unit-scale even as the absolute error decays, which is what lets
        *relative* novelty drive exploration (Burda et al. 2018)."""
        phi_s = self._net.encode(self._to_float(transitions.states))
        phi_next = self._net.encode(self._to_float(transitions.next_states))
        error = self._forward_error(
            phi_s=phi_s, actions=self._to_long(transitions.actions), phi_next=phi_next,
        ).cpu().numpy()
        valid = 1.0 - transitions.dones
        self._normalizer.update(error[valid > 0])   # update scale on real (non-boundary) errors only
        reward = self._config.intrinsic_scale * error / (self._normalizer.scale + 1e-8)
        return (reward * valid).astype(np.float32)

    def learn(self, transitions: Transitions) -> ICMMetrics:
        """Train the ICM over the rollout's transitions; return the loss breakdown."""
        inverse_losses, forward_losses = [], []
        for _ in range(self._config.epochs):
            for batch in self._minibatches(transitions):
                inverse_loss, forward_loss = self._gradient_step(batch)
                inverse_losses.append(inverse_loss)
                forward_losses.append(forward_loss)
        return ICMMetrics(
            inverse_loss=float(np.mean(inverse_losses)),
            forward_loss=float(np.mean(forward_losses)),
        )

    def _gradient_step(self, batch: _ICMBatch) -> tuple[float, float]:
        """One SGD step on a minibatch; returns (inverse_loss, forward_loss) as floats.

        Both losses are masked to the non-done transitions — an auto-reset boundary gives a bogus
        (s, a, s') pair that neither head should be trained on."""
        phi_s = self._net.encode(batch.states)
        phi_next = self._net.encode(batch.next_states)

        logits = self._net.inverse_logits(phi_s=phi_s, phi_next=phi_next)
        inverse_per = F.cross_entropy(input=logits, target=batch.actions, reduction="none")
        inverse_loss = _masked_mean(inverse_per, mask=batch.valid)

        forward_per = self._forward_error(phi_s=phi_s, actions=batch.actions, phi_next=phi_next)
        forward_loss = _masked_mean(forward_per, mask=batch.valid)

        config = self._config
        loss = (1.0 - config.beta) * inverse_loss + config.beta * forward_loss
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        return inverse_loss.item(), forward_loss.item()

    def _forward_error(self, phi_s: torch.Tensor, actions: torch.Tensor, phi_next: torch.Tensor) -> torch.Tensor:
        """Per-sample forward error ½‖φ̂(s') − φ(s')‖² (sum over features), (B,) — the paper's form
        (a sum, not a mean, so the raw signal isn't divided down by the 512-d feature width).

        Both features are detached, so the forward path trains *only* the forward model — never the
        encoder. φ is shaped by the inverse loss alone (its stated job). Without this, the forward
        loss shrinks φ's scale to make prediction trivial: the features collapse and the curiosity
        signal decays to ~0 (exactly what we observed in the first run)."""
        pred_phi_next = self._net.predict_next(phi_s=phi_s.detach(), actions=actions)
        return 0.5 * (pred_phi_next - phi_next.detach()).pow(2).sum(dim=1)

    def _minibatches(self, transitions: Transitions) -> Iterator[_ICMBatch]:
        indices = np.random.permutation(len(transitions))
        for chunk in np.array_split(indices, self._config.num_minibatches):
            yield _ICMBatch(
                states=self._to_float(transitions.states[chunk]),
                next_states=self._to_float(transitions.next_states[chunk]),
                actions=self._to_long(transitions.actions[chunk]),
                valid=self._to_float(1.0 - transitions.dones[chunk]),
            )

    def _to_float(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self._device)

    def _to_long(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.int64, device=self._device)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of `values` over the entries where `mask` is 1, guarding an all-masked minibatch."""
    return (values * mask).sum() / mask.sum().clamp(min=1.0)
