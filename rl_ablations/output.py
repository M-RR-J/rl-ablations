"""Persist a run's config and results to a timestamped output folder.

Each run gets its own folder under runs/ (gitignored):

    runs/2026-06-24_15-30-00/
        config.yaml    # exact config that produced this run
        summary.json   # score, aggregates, and per-episode results
"""
import json
import logging
from datetime import datetime
from pathlib import Path

import yaml

from rl_ablations.config import Config
from rl_factory.data_classes import RunSummary

logger = logging.getLogger(__name__)


def save_run(config: Config, summary: RunSummary, root: Path = Path("runs")) -> Path:
    """Write the config snapshot and result summary; return the run folder."""
    run_dir = root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(file=run_dir / "config.yaml", mode="w") as f:
        yaml.safe_dump(data=config._asdict(), stream=f, sort_keys=False)

    with open(file=run_dir / "summary.json", mode="w") as f:
        json.dump(obj=_summary_to_dict(summary), fp=f, indent=2)

    logger.info("saved run to %s", run_dir)
    return run_dir


def _summary_to_dict(summary: RunSummary) -> dict:
    return {
        "score": summary.score,
        "mean_reward": summary.mean_reward,
        "completion_rate": summary.completion_rate,
        "episodes": [episode._asdict() for episode in summary.episodes],
    }
