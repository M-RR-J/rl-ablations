"""Typed run configuration, loaded from a YAML file.

The YAML on disk is human-editable; once loaded it becomes a frozen, typed
`Config` object so the rest of the code gets attribute access and IDE help.
"""
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

import yaml


class Mode(StrEnum):
    """What a run does. A StrEnum so it compares as the plain YAML string."""
    EVALUATE = "evaluate"
    PLAY = "play"
    TRAIN = "train"


class Config(NamedTuple):
    mode: str            # what to do this run — see Mode ("evaluate" | "play" | "train")
    agent: str           # which agent to use — a name registered with rl-factory ("random", "dqn", "ppo", ...)
    n_episodes: int      # number of episodes to run (evaluate mode)
    seed: int            # RNG seed for reproducibility
    total_steps: int = 50_000      # training steps per actor (train mode)
    n_actors: int = 1              # number of parallel collection actors (train mode)
    buffer_capacity: int = 50_000  # replay buffer size (train mode)
    sync_every: int = 1_000        # broadcast learner weights to actors every N learner steps
    checkpoint_every: int = 10_000  # back up learner weights to disk every N learner steps
    checkpoint_dir: str = "checkpoints"  # where weight backups are written (train)
    checkpoint: str = ""           # weights file to load for evaluate ("" -> <checkpoint_dir>/latest.pt)
    render: bool = False           # show the game in a window while evaluating
    # Preprocessing wrappers to skip (see data_classes.Wrapper: "skip", "gray",
    # "resize", "framestack"). Empty = full preprocessing -> (4, 84, 84).
    revoke: list[str] = []


def load_config(path: Path) -> Config:
    """Read a YAML file into a Config. Unknown/missing keys raise a TypeError."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return Config(**data)
