"""Unit tests for the Checkpointer — backing up learner weights to disk."""
import torch

from rl_factory.training.checkpoint import Checkpointer


def a_state_dict() -> dict:
    return {"head.weight": torch.zeros(2, 3), "head.bias": torch.ones(2)}


def test_save_writes_numbered_file_and_latest(tmp_path):
    checkpointer = Checkpointer(directory=tmp_path)

    path = checkpointer.save(weights=a_state_dict(), step=42)

    assert path == tmp_path / "checkpoint_00000042.pt"
    assert path.exists()
    assert (tmp_path / "latest.pt").exists()


def test_saved_weights_round_trip(tmp_path):
    weights = a_state_dict()
    Checkpointer(directory=tmp_path).save(weights=weights, step=1)

    loaded = torch.load(f=tmp_path / "latest.pt")

    assert loaded.keys() == weights.keys()
    assert torch.equal(loaded["head.bias"], weights["head.bias"])


def test_creates_missing_directory(tmp_path):
    nested = tmp_path / "runs" / "checkpoints"
    Checkpointer(directory=nested)
    assert nested.is_dir()
