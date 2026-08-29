import json
from pathlib import Path

import numpy as np
import pytest

from embodied_lint.config import AuditConfig
from embodied_lint.contract import EpisodeContract, SignalContract
from embodied_lint.loader import EpisodeLoadError, discover_episodes, load_episode
from embodied_lint.model import Episode


def write_episode(path: Path, *, timestamp: bool = True, action_dim: int = 3) -> None:
    payload = {
        "action": np.zeros((12, action_dim), dtype=np.float32),
        "observation.state": np.zeros((12, 4), dtype=np.float32),
        "observation.images.front": np.zeros((12, 8, 10, 3), dtype=np.uint8),
        "task": np.asarray(["move the cube"]),
        "meta.action_type": np.asarray("delta"),
        "meta.action_space": np.asarray("joint"),
        "meta.units": np.asarray(["rad", "rad", "rad"]),
    }
    if timestamp:
        payload["timestamp"] = np.arange(12, dtype=np.float64) / 20
    np.savez(path, **payload)


def test_load_npz_and_discover(tmp_path: Path) -> None:
    path = tmp_path / "episode.npz"
    write_episode(path)
    item = load_episode(path)
    assert item.frame_count == 12
    assert item.action_dim == 3
    assert item.tasks == ("move the cube",)
    assert "observation.images.front" in item.observations
    assert item.metadata["action_type"] == "delta"
    assert item.metadata["units"] == ["rad", "rad", "rad"]
    assert discover_episodes(path) == (path,)
    assert discover_episodes(tmp_path) == (path,)


def test_missing_timestamp_is_marked_not_hidden(tmp_path: Path) -> None:
    path = tmp_path / "episode.npz"
    write_episode(path, timestamp=False)
    item = load_episode(path)
    assert item.metadata["synthetic_timestamps"] is True
    assert np.array_equal(item.timestamps, np.arange(12))


def test_loader_errors_are_actionable(tmp_path: Path) -> None:
    with pytest.raises(EpisodeLoadError, match="does not exist"):
        load_episode(tmp_path / "missing.npz")
    text = tmp_path / "episode.csv"
    text.write_text("x", encoding="utf-8")
    with pytest.raises(EpisodeLoadError, match=r"\.npz"):
        load_episode(text)
    no_action = tmp_path / "no_action.npz"
    np.savez(no_action, timestamp=np.arange(3))
    with pytest.raises(EpisodeLoadError, match="action"):
        load_episode(no_action)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(EpisodeLoadError, match=r"No \.npz"):
        discover_episodes(empty)


def test_pickle_payload_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.npz"
    np.savez(path, action=np.asarray([object()], dtype=object))
    with pytest.raises(EpisodeLoadError, match="safely decode"):
        load_episode(path)


def test_contract_roundtrip_and_clean_check(tmp_path: Path) -> None:
    path = tmp_path / "episode.npz"
    write_episode(path)
    item = load_episode(path)
    contract = EpisodeContract.lock(item, "so101-contract")
    output = tmp_path / "contract.json"
    contract.save(output)
    loaded = EpisodeContract.load(output)
    assert loaded.name == "so101-contract"
    assert loaded.action.shape == (3,)
    assert loaded.observations["observation.state"].shape == (4,)
    assert loaded.action_semantics["action_type"] == "delta"
    assert loaded.check(item, AuditConfig()) == []


def test_contract_detects_shape_dtype_keys_rate_task_and_range() -> None:
    base = Episode(
        "base",
        np.arange(20, dtype=np.float64) / 10,
        np.linspace(-0.2, 0.2, 60, dtype=np.float32).reshape(20, 3),
        {"observation.state": np.zeros((20, 4), dtype=np.float32)},
        ("move",),
    )
    contract = EpisodeContract.lock(base)
    candidate = Episode(
        "candidate",
        np.arange(20, dtype=np.float64) / 5,
        np.full((20, 2), 5, dtype=np.float64),
        {"unexpected": np.zeros((20, 2), dtype=np.int16)},
        (),
    )
    codes = {issue.code for issue in contract.check(candidate, AuditConfig())}
    assert {"EL301", "EL302", "EL311", "EL312", "EL321", "EL331"}.issubset(codes)

    same_shape = Episode(
        "range",
        base.timestamps,
        np.full((20, 3), 5, dtype=np.float32),
        {"observation.state": np.zeros((20, 5), dtype=np.float64)},
        ("move",),
    )
    codes = {issue.code for issue in contract.check(same_shape, AuditConfig())}
    assert {"EL303", "EL313", "EL314"}.issubset(codes)


def test_contract_schema_version_and_lock_validation() -> None:
    with pytest.raises(ValueError, match="2D"):
        EpisodeContract.lock(Episode("bad", np.arange(3), np.arange(3)))
    with pytest.raises(ValueError, match="non-finite"):
        EpisodeContract.lock(Episode("bad", np.arange(3), np.asarray([[0.0], [np.nan], [1.0]])))
    with pytest.raises(ValueError, match="schema version"):
        EpisodeContract.from_dict({"schema_version": 9})
    signal = SignalContract.from_dict({"shape": [2, 3], "dtype": "uint8"})
    assert signal.to_dict() == {"shape": [2, 3], "dtype": "uint8", "required": True}


def test_contract_file_requires_object(tmp_path: Path) -> None:
    path = tmp_path / "contract.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        EpisodeContract.load(path)


def test_contract_detects_missing_and_changed_action_semantics() -> None:
    base = Episode(
        "base",
        np.arange(10) / 10,
        np.zeros((10, 2), dtype=np.float32),
        metadata={"action_type": "delta", "action_space": "eef", "units": ["m", "rad"]},
    )
    contract = EpisodeContract.lock(base)
    missing = Episode("missing", base.timestamps, base.actions)
    changed = Episode(
        "changed",
        base.timestamps,
        base.actions,
        metadata={"action_type": "absolute", "action_space": "joint", "units": ["deg", "deg"]},
    )
    assert "EL341" in {issue.code for issue in contract.check(missing, AuditConfig())}
    assert "EL342" in {issue.code for issue in contract.check(changed, AuditConfig())}
