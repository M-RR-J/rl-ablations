"""The `SkipFrame` wrapper — action repeat (frames per decision)."""
from __future__ import annotations

import contextlib
import io
from typing import Any

import numpy as np

# gym prints a one-time "use Gymnasium" banner to stderr on first import — swallow
# it. MarioEnvironment's module guards the same way; the banner is one-time, so
# whichever imports gym first wins and the other is a cached no-op.
with contextlib.redirect_stderr(io.StringIO()):
    import gym

from rl_factory.data_classes import Action


class SkipFrame(gym.Wrapper):
    """Action repeat: hold one action for `skip` frames, summing their rewards.

    Standard Atari/Mario DQN trick. The agent decides only every `skip`-th frame,
    so an episode costs ~`skip`x fewer decisions (and network passes) — DQN is barely
    tractable without it. Returns the element-wise max of the last two raw frames to
    blunt sprite flicker, exactly as the Nature DQN preprocessing does.
    """

    def __init__(self, env: gym.Env, skip: int = 4) -> None:
        super().__init__(env)
        self._skip = skip

    def step(self, action: Action) -> tuple[Any, float, bool, dict[str, Any]]:
        total_reward = 0.0
        done = False
        info: dict[str, Any] = {}
        frames: list[Any] = []
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            frames.append(obs)
            total_reward += reward
            if done:
                break
        # Max over the last two frames cancels single-frame flicker; if we stopped
        # early (done) with only one frame, just use it.
        obs = np.maximum(frames[-1], frames[-2]) if len(frames) >= 2 else frames[-1]
        return obs, total_reward, done, info
