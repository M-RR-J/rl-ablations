"""The Mario environment — wraps gym-super-mario-bros behind a small, typed API.

Responsibilities:
  - step()             advance one frame, return a named StepResult
  - _evaluate_episode() play one full episode with an agent
  - run()              play N episodes with an agent, return a score
"""
import contextlib
import io
import logging
import time
from typing import Any

import numpy as np

# This is the one file that imports gym at runtime, so it owns silencing gym's
# console noise. gym prints a one-time "use Gymnasium" banner to stderr on first
# import — swallow it — then mute its logger-level deprecation warnings. Must run
# before gym is imported (directly or via gym_super_mario_bros) below.
with contextlib.redirect_stderr(io.StringIO()):
    import gym
gym.logger.set_level(gym.logger.ERROR)

import gym_super_mario_bros
from gym.spaces import Discrete
from gym.wrappers import FrameStack, GrayScaleObservation, ResizeObservation
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from rl_factory.data_classes import Action, Agent, State
from rl_ablations.environments.skip_frame import SkipFrame
from rl_factory.data_classes import EpisodeResult, PreprocessConfig, RunSummary, StepResult, Wrapper

logger = logging.getLogger(__name__)


class MarioEnvironment:
    """Super Mario Bros with the SIMPLE_MOVEMENT (7-action) controller.

    By default, observations are preprocessed into the standard DQN/Atari format the
    CNN encoder expects: the raw (240, 256, 3) RGB frame becomes a stack of the last
    `num_stack` grayscale `frame_size`x`frame_size` frames -> (num_stack, 84, 84), and
    each action is repeated for `skip` frames.

    `config.revoke` skips individual wrappers (a `Wrapper` each). Revoking all of them
    yields the raw RGB frame at full frame rate — what human play wants.
    """

    def __init__(
        self, config: PreprocessConfig = PreprocessConfig(), env_id: str = "SuperMarioBros-v0",
    ) -> None:
        revoke = set(config.revoke)
        unknown = revoke - set(Wrapper)
        if unknown:
            raise ValueError(f"unknown wrapper(s) in revoke: {sorted(unknown)}; valid: {[w.value for w in Wrapper]}")

        # `env_id` selects the level: "SuperMarioBros-v0" (starts at 1-1) or a specific stage like
        # "SuperMarioBros-2-1-v0" — used to eval generalization to an unseen level. Same 7-action
        # SIMPLE_MOVEMENT controller and (4,84,84) preprocessing regardless, so a policy trained on
        # one stage can be evaluated on another without any net changes.
        env = gym_super_mario_bros.make(id=env_id, disable_env_checker=True)
        env = JoypadSpace(env=env, actions=SIMPLE_MOVEMENT)
        # Preprocessing pipeline — each wrapper transforms the stream unless revoked.
        # Order matters: skip first (act on raw frames), then shape the observation.
        if Wrapper.SKIP not in revoke:
            env = SkipFrame(env, skip=config.skip)               # repeat action `skip` frames
        if Wrapper.GRAY not in revoke:
            env = GrayScaleObservation(env)                      # (240,256,3) -> (240,256): drop color
        if Wrapper.RESIZE not in revoke:
            env = ResizeObservation(env, shape=config.frame_size)  # -> (84,84,1): downscale (re-adds a channel)
        if Wrapper.FRAMESTACK not in revoke:
            env = FrameStack(env, num_stack=config.num_stack)    # -> (4,84,84,1): stack for motion
        self._env = env
        # Game frames advanced per agent decision — for pacing rendered playback to real time.
        self._frames_per_step = config.skip if Wrapper.SKIP not in revoke else 1

    @staticmethod
    def _to_state(obs: Any) -> State:
        """Materialize the (possibly lazy) observation into a clean uint8 array.

        FrameStack yields a lazy frame view, and ResizeObservation leaves a trailing
        singleton channel dim. Drop that singleton — but only when present, since with
        wrappers revoked the trailing dim may be a real channel axis (e.g. RGB's 3).
        """
        array = np.asarray(obs, dtype=np.uint8)
        if array.shape[-1] == 1:
            array = array.squeeze(axis=-1)
        return array

    @property
    def action_space(self) -> Discrete:
        return self._env.action_space

    def reset(self) -> State:
        return self._to_state(self._env.reset())

    def seed(self, seed: int) -> None:
        """Seed the action space so RandomAgent's choices are reproducible.

        The NES game itself is deterministic given the actions, so seeding the
        action space is enough to make a random run repeatable.
        """
        self.action_space.seed(seed)

    def step(self, action: Action) -> StepResult:
        state, reward, done, info = self._env.step(action)
        return StepResult(state=self._to_state(state), reward=reward, done=done, info=info)

    def close(self) -> None:
        self._env.close()

    def play(self) -> None:
        """Launch interactive keyboard play: WASD move, O jump, P run/fireball, Esc quit.

        Imported lazily so the pyglet GUI dependency is only loaded when you
        actually play, not on every normal (headless) use of the env.
        """
        from nes_py.app.play_human import play_human
        play_human(env=self._env)

    def _evaluate_episode(self, agent: Agent, render: bool = False) -> EpisodeResult:
        """Run one episode to completion, tracking what matters for Mario.

        With `render=True`, open a window showing the live game and pace it to roughly real
        time (the agent only decides every `skip` frames, so each decision is shown once).
        """
        state = self.reset()
        if render:
            self._env.render()
        total_reward = 0.0
        max_x = 0
        length = 0
        done = False
        info: dict[str, Any] = {}
        interval = self._frames_per_step / 60.0   # NES runs ~60 fps; one decision = `skip` frames
        while not done:
            frame_start = time.perf_counter()
            action = int(agent.act(state[None]).actions[0])
            state, reward, done, info = self.step(action)
            total_reward += reward
            max_x = max(max_x, info["x_pos"])
            length += 1
            if render:
                self._env.render()
                spare = interval - (time.perf_counter() - frame_start)
                if spare > 0:
                    time.sleep(spare)
        return EpisodeResult(
            reward=total_reward,
            max_x=int(max_x),                # cast away numpy types so the
            length=length,                   # declared int/bool are honest
            flag=bool(info["flag_get"]),     # (and JSON-serializable later)
        )

    def run(self, agent: Agent, n_episodes: int, render: bool = False) -> RunSummary:
        """Play `n_episodes`, log per-episode + summary, return the aggregate results.

        With `render=True`, each episode is shown live in a window (see `_evaluate_episode`).
        """
        results: list[EpisodeResult] = []
        for ep in range(n_episodes):
            result = self._evaluate_episode(agent, render=render)
            results.append(result)
            logger.info(
                "episode %2d  reward=%7.1f  max_x=%4d  length=%4d  flag=%s",
                ep, result.reward, result.max_x, result.length, result.flag,
            )

        score = float(sum(r.max_x for r in results) / n_episodes)
        mean_reward = float(sum(r.reward for r in results) / n_episodes)
        completion_rate = sum(r.flag for r in results) / n_episodes
        logger.info(
            "summary over %d episodes  score(mean_max_x)=%.1f  mean_reward=%.1f  completion=%.0f%%",
            n_episodes, score, mean_reward, 100 * completion_rate,
        )
        return RunSummary(
            episodes=results,
            score=score,
            mean_reward=mean_reward,
            completion_rate=completion_rate,
        )


if __name__ == "__main__":
    from rl_ablations.models.random.agent import RandomAgent

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    env = MarioEnvironment()
    agent = RandomAgent(env.action_space)
    summary = env.run(agent=agent, n_episodes=10)
    logger.info("random baseline score (mean max_x): %.1f", summary.score)
    env.close()
