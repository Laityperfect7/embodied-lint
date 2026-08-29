"""Safe episode loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from embodied_lint.model import Episode

TIMESTAMP_KEYS = ("timestamp", "timestamps", "time", "time_s")
ACTION_KEYS = ("action", "actions")
TASK_KEYS = ("task", "tasks", "language_instruction", "prompt")


class EpisodeLoadError(ValueError):
    """An episode could not be decoded without unsafe pickle loading."""


def _first(mapping: dict[str, np.ndarray], keys: tuple[str, ...]) -> tuple[str, np.ndarray] | None:
    for key in keys:
        if key in mapping:
            return key, mapping[key]
    return None


def _tasks(value: np.ndarray | None) -> tuple[str, ...]:
    if value is None:
        return ()
    flattened = np.asarray(value).reshape(-1)
    return tuple(
        str(item.decode() if isinstance(item, bytes) else item).strip() for item in flattened
    )


def _metadata_value(value: np.ndarray) -> Any:
    raw = value.item() if value.ndim == 0 else value.tolist()
    if isinstance(raw, bytes):
        return raw.decode()
    if isinstance(raw, list):
        return [item.decode() if isinstance(item, bytes) else item for item in raw]
    return raw


def load_episode(path: str | Path) -> Episode:
    """Load a portable NPZ episode with pickle explicitly disabled."""
    episode_path = Path(path)
    if not episode_path.is_file():
        raise EpisodeLoadError(f"Episode file does not exist: {episode_path}")
    if episode_path.suffix.lower() != ".npz":
        raise EpisodeLoadError("The v0.1 loader accepts .npz episodes only.")
    try:
        with np.load(episode_path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
    except (OSError, ValueError) as exc:
        raise EpisodeLoadError(f"Could not safely decode NPZ episode: {episode_path}") from exc

    action_item = _first(arrays, ACTION_KEYS)
    if action_item is None:
        raise EpisodeLoadError("Episode is missing an 'action' or 'actions' array.")
    action_key, actions = action_item
    timestamp_item = _first(arrays, TIMESTAMP_KEYS)
    metadata: dict[str, Any] = {}
    if timestamp_item is None:
        frame_count = int(actions.shape[0]) if actions.ndim else 0
        timestamps = np.arange(frame_count, dtype=np.float64)
        timestamp_key = ""
        metadata["synthetic_timestamps"] = True
    else:
        timestamp_key, timestamps = timestamp_item

    task_item = _first(arrays, TASK_KEYS)
    task_key, task_array = task_item if task_item is not None else ("", None)
    metadata_keys = {key for key in arrays if key.startswith("meta.")}
    for key in metadata_keys:
        metadata[key.removeprefix("meta.")] = _metadata_value(arrays[key])
    reserved = {action_key, timestamp_key, task_key, "", *metadata_keys}
    observations = {key: value for key, value in arrays.items() if key not in reserved}
    return Episode(
        source=str(episode_path),
        timestamps=timestamps,
        actions=actions,
        observations=observations,
        tasks=_tasks(task_array),
        metadata=metadata,
    )


def discover_episodes(path: str | Path) -> tuple[Path, ...]:
    candidate = Path(path)
    if candidate.is_file():
        return (candidate,)
    if candidate.is_dir():
        episodes = tuple(sorted(candidate.rglob("*.npz")))
        if episodes:
            return episodes
        raise EpisodeLoadError(f"No .npz episodes found under: {candidate}")
    raise EpisodeLoadError(f"Episode path does not exist: {candidate}")
