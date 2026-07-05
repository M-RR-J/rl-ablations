"""Random baseline agent: the performance floor.

Ignores the state entirely and samples a uniformly random action. Whatever a
trained agent learns, it must beat this. As a policy it has no weights and its
"greedy" choice is itself random, so it never explores differently — ε is moot.

Run:  PYTHONPATH=src python -m models.random.agent
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from rl_factory.data_classes import Agent


class RandomActionBatch(NamedTuple):
    """The baseline's per-batch output: just the chosen actions (satisfies `Prediction`)."""

    actions: np.ndarray   # (N,) int64


class RandomAgent(Agent[RandomActionBatch]):
    """Picks a uniformly random action per env, ignoring the state."""

    def act(self, states: np.ndarray, epsilons: np.ndarray | None = None) -> RandomActionBatch:
        """A uniformly random action per env (state and ε ignored — the floor never learns)."""
        actions = np.random.randint(low=0, high=self._action_space.n, size=len(states)).astype(np.int64)
        return RandomActionBatch(actions=actions)

    def load_weights(self, weights: Any) -> None:
        pass   # no parameters to sync

    def weights(self) -> dict:
        return {}


if __name__ == "__main__":
    import logging

    from rl_ablations.environments.mario import MarioEnvironment

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    env = MarioEnvironment()
    agent = RandomAgent(action_space=env.action_space)
    env.run(agent=agent, n_episodes=10)
    env.close()
