"""Register rl-ablations' models into the rl-factory registry.

Importing `rl_ablations` runs this module, so `rl_factory.algorithm("dqn")` (and the others)
resolve. Each registration is the whole thesis of rl-factory in one line: a model is an acting
policy + a learner + a strategy family — nothing more.

Note the shared `build_agent` across ICM / RND / kNN: they all **act with the PPO policy** and
differ only in their learner (a curiosity/novelty term folded into PPO's update). Same policy,
same on-policy loop; a different learner.
"""
from rl_factory import StrategyFamily, register_model

from rl_ablations.models.dqn import factory as dqn
from rl_ablations.models.icm import factory as icm
from rl_ablations.models.knn import factory as knn
from rl_ablations.models.ppo import factory as ppo
from rl_ablations.models.random.agent import RandomAgent
from rl_ablations.models.rnd import factory as rnd

OFF = StrategyFamily.OFF_POLICY
ON = StrategyFamily.ON_POLICY


def _build_random_agent(env, epsilon=0.0, device=None):
    """The performance floor: uniform-random actions, no parameters to learn."""
    return RandomAgent(action_space=env.action_space)


# The random baseline (off-policy family, no learner) and DQN (value learning + replay).
register_model("random", build_agent=_build_random_agent, build_learner=None, family=OFF)
register_model("dqn", build_agent=dqn.build_agent, build_learner=dqn.build_learner, family=OFF)

# PPO and the three curiosity-driven PPO variants — all on-policy, all acting with the PPO policy.
register_model("ppo", build_agent=ppo.build_agent, build_learner=ppo.build_learner, family=ON)
register_model("icm", build_agent=ppo.build_agent, build_learner=icm.build_learner, family=ON)
register_model("rnd", build_agent=ppo.build_agent, build_learner=rnd.build_learner, family=ON)
register_model("knn", build_agent=ppo.build_agent, build_learner=knn.build_learner, family=ON)
