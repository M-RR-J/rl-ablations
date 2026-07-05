"""Entry point for the `mario` command (and `python src/main.py`).

A run is defined by a YAML config; any field can be overridden on the CLI:

    mario                                  # configs/default.yaml
    mario --agent random --episodes 5      # override individual fields
    mario --mode train --actors 8          # parallel collection (mode: evaluate | play | train)
    mario --config configs/myrun.yaml      # a different config file
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from rl_ablations.config import Config, Mode, load_config
from rl_ablations.environments.mario import MarioEnvironment
from rl_factory.data_classes import PreprocessConfig, Wrapper
from rl_factory import agent_builder, algorithm
from rl_ablations.output import save_run
from rl_factory.training.runtime import seed_run
from rl_factory.training.trainer import Trainer

if TYPE_CHECKING:
    from rl_factory.data_classes import Agent, TrainerConfig
    from rl_factory.training.strategy import TrainStrategy

logger = logging.getLogger(__name__)


def build_mario_env() -> MarioEnvironment:
    """The env builder the strategies spawn per actor / env (module-level for spawn)."""
    return MarioEnvironment()


def build_strategy(config: Config, trainer_config: TrainerConfig) -> TrainStrategy:
    """The training strategy for the selected model — the `Algorithm` registry picks on- vs
    off-policy and wires the builders; here we supply the Mario env builder."""
    return algorithm(config.agent).make_strategy(build_mario_env, trainer_config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Mario RL agent.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"),
                        help="YAML config file with the run's defaults")
    # Optional overrides — any value given here replaces the config file's.
    parser.add_argument("--mode", help="what to do (evaluate | play | train)")
    parser.add_argument("--agent", help="which agent (random | dqn)")
    parser.add_argument("--episodes", type=int, help="number of episodes (evaluate)")
    parser.add_argument("--steps", type=int, help="training steps per actor (train)")
    parser.add_argument("--actors", type=int, help="number of parallel actors (train)")
    parser.add_argument("--seed", type=int, help="RNG seed")
    parser.add_argument("--checkpoint", help="weights file to load (evaluate); "
                        "defaults to <checkpoint_dir>/latest.pt")
    parser.add_argument("--render", action="store_true", default=None,
                        help="show the game in a window while evaluating")
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> Config:
    """Load the config file, then apply any CLI overrides on top."""
    config = load_config(path=args.config)
    overrides = {
        "mode": args.mode,
        "agent": args.agent,
        "n_episodes": args.episodes,
        "total_steps": args.steps,
        "n_actors": args.actors,
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "render": args.render,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    return config._replace(**overrides)


def _load_checkpoint(agent: Agent, config: Config) -> None:
    """Load trained weights into the agent before evaluating, if a checkpoint is available.

    Uses `--checkpoint` if given, else `<checkpoint_dir>/latest.pt`. Agents without weights
    (e.g. random) are skipped; a missing file evaluates the untrained network with a warning.
    """
    if config.agent == "random":   # no parameters to load
        return
    path = Path(config.checkpoint) if config.checkpoint else Path(config.checkpoint_dir) / "latest.pt"
    if not path.exists():
        logger.warning("no checkpoint at %s — evaluating an untrained agent", path)
        return

    import torch

    agent.load_weights(weights=torch.load(f=path, map_location="cpu"))
    logger.info("loaded weights from %s", path)


def main() -> None:
    # Shared format with the spawned actor processes — %(processName)s attributes each line
    # to the learner (MainProcess) or a specific actor.
    from rl_factory.training.trainer import LOG_FORMAT

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    config = resolve_config(parse_args())
    logger.info("config: %s", config)

    if config.mode == Mode.PLAY:
        # Human play renders the raw NES game, so skip all observation preprocessing.
        env = MarioEnvironment(PreprocessConfig(revoke=tuple(Wrapper)))
        env.play()                     # human keyboard play; ignores agent/episodes
        env.close()
        return

    if config.mode == Mode.TRAIN:
        from rl_factory.data_classes import TrainerConfig

        trainer_config = TrainerConfig(
            n_actors=config.n_actors,
            steps=config.total_steps,
            base_seed=config.seed,
            sync_every=config.sync_every,
            checkpoint_every=config.checkpoint_every,
            checkpoint_dir=Path(config.checkpoint_dir),
            buffer_capacity=config.buffer_capacity,
        )
        strategy = build_strategy(config=config, trainer_config=trainer_config)
        trainer = Trainer(strategy=strategy, config=trainer_config)
        trainer.run()
        return

    if config.mode == Mode.EVALUATE:
        env = MarioEnvironment(PreprocessConfig(revoke=config.revoke))
        seed_run(seed=config.seed, env=env)
        agent = agent_builder(config.agent)(env, 0.0)   # ε=0 -> greedy policy
        _load_checkpoint(agent=agent, config=config)
        summary = env.run(agent=agent, n_episodes=config.n_episodes, render=config.render)
        save_run(config=config, summary=summary)
        env.close()
        return

    raise ValueError(f"unknown mode {config.mode!r}; available: {[m.value for m in Mode]}")


if __name__ == "__main__":
    main()
