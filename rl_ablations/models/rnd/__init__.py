"""RND: Random Network Distillation exploration (Burda et al. 2019) layered on PPO.

The `rnd` model *is* PPO — the same `PolicyAgent` acts (reused from `models/ppo`) — with a
different learner: `RNDLearner` wraps a `PPOLearner` and an `RNDModule`, folding a **novelty**
bonus into the reward before GAE and distilling a predictor toward a frozen random target. Unlike
[[ICM]], the bonus is the predictor-vs-target error on the *observation itself* — a visitation
signal that doesn't saturate on redundant frames and doesn't get stuck on the noisy-TV. The generic
`OnPolicyStrategy` drives it exactly like PPO/ICM — only the learner differs.

Import from the package (`from rl_ablations.models.rnd import RNDLearner, RNDModule`); search a piece by its file
(`model.py`, `module.py`, `learner.py`, `config.py`, `factory.py`).
"""
from rl_ablations.models.rnd.config import RNDConfig
from rl_ablations.models.rnd.learner import RNDLearner, RNDLearnerMetrics
from rl_ablations.models.rnd.model import RNDNetworks
from rl_ablations.models.rnd.module import RNDModule

__all__ = ["RNDConfig", "RNDLearner", "RNDLearnerMetrics", "RNDModule", "RNDNetworks"]
