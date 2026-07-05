"""PPO: the clipped-surrogate on-policy actor-critic method.

`PolicyAgent` is the **policy** (samples from π; acts for both eval and collection and owns
the net); `PPOLearner` is the trainer (clipped-surrogate update over that same
`ActorCriticNet`). Collection runs through the synchronous vectorized `OnPolicyStrategy`
(in `training/`), which builds the agent + learner and shares the net. Import from the
package (`from rl_ablations.models.ppo import PolicyAgent, PPOLearner`); search a piece by its file
(`agent.py`, `learner.py`, `model.py`, `config.py`, `factory.py`). On-policy rollout storage
+ GAE is shared infrastructure in `training/rollout.py`, not part of this package.
"""
from rl_ablations.models.ppo.agent import PolicyAgent, PPOActionBatch
from rl_ablations.models.ppo.config import PPOConfig
from rl_ablations.models.ppo.learner import PPOLearner, PPOMetrics
from rl_ablations.models.ppo.model import ActorCriticNet

__all__ = ["ActorCriticNet", "PPOActionBatch", "PPOConfig", "PPOLearner", "PPOMetrics", "PolicyAgent"]
