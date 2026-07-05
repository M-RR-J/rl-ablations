"""rl-ablations — reproductions of DQN, PPO, ICM, RND, and kNN episodic novelty on Super Mario
Bros, all built on the rl-factory engine.

Importing this package registers every model with rl-factory, so `rl_factory.algorithm(name)`
resolves for any of them.
"""
from rl_ablations import register  # noqa: F401  (import for side effect: registers the models)
