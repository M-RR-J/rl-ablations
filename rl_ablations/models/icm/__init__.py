"""ICM: curiosity-driven exploration (Pathak et al. 2017) layered on PPO.

The `icm` model *is* PPO — the same `PolicyAgent` acts (reused from `models/ppo`) — with a
different learner: `ICMLearner` wraps a `PPOLearner` and a `CuriosityModule`, folding an
intrinsic bonus (η·forward-model error in a learned feature space φ) into the reward before GAE
and training the ICM alongside each PPO update. The generic `OnPolicyStrategy` drives it exactly
like PPO — only the learner differs, so nothing curiosity-specific leaks into the training loop.

Import from the package (`from rl_ablations.models.icm import ICMLearner, CuriosityModule`); search a piece by
its file (`model.py`, `module.py`, `learner.py`, `config.py`, `factory.py`).
"""
from rl_ablations.models.icm.config import ICMConfig
from rl_ablations.models.icm.learner import ICMLearner, ICMLearnerMetrics
from rl_ablations.models.icm.model import ICMNet
from rl_ablations.models.icm.module import CuriosityModule, ICMMetrics

__all__ = [
    "CuriosityModule", "ICMConfig", "ICMLearner", "ICMLearnerMetrics", "ICMMetrics", "ICMNet",
]
