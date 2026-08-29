"""Reproducible good and corrupted episode fixtures."""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_lint.model import Episode


def make_demo_episode(corrupted: bool = True, frames: int = 120) -> Episode:
    if frames < 20:
        raise ValueError("Demo episodes require at least 20 frames.")
    timestamps = np.arange(frames, dtype=np.float64) / 10.0
    actions = np.stack(
        [
            np.sin(np.linspace(0, 5, frames)),
            np.cos(np.linspace(0, 4, frames)) * 0.5,
            np.linspace(-0.4, 0.4, frames),
            np.zeros(frames),
        ],
        axis=1,
    ).astype(np.float32)
    state = np.cumsum(actions, axis=0).astype(np.float32) / 10
    yy, xx = np.indices((32, 48), dtype=np.uint16)
    images = np.empty((frames, 32, 48, 3), dtype=np.uint8)
    for index in range(frames):
        images[index, :, :, 0] = (xx + index * 3) % 256
        images[index, :, :, 1] = (yy * 4 + index) % 256
        images[index, :, :, 2] = (xx + yy + index * 2) % 256
    tasks = ("place the red block in the tray",)
    if corrupted:
        gap_at = frames // 2
        timestamps[gap_at:] += 1.2
        frozen_start = frames // 4
        images[frozen_start : frozen_start + 10] = images[frozen_start]
        dark_start = frames * 2 // 3
        images[dark_start : dark_start + 16] = 0
        actions[min(frames - 1, 88), 0] = 9.0
        actions[min(frames - 1, 91), 1] = np.nan
        tasks = ("do something",)
    return Episode(
        source="demo://corrupted" if corrupted else "demo://clean",
        timestamps=timestamps,
        actions=actions,
        observations={"observation.state": state, "observation.images.front": images},
        tasks=tasks,
        metadata={
            "action_type": "delta",
            "action_space": "joint",
            "coordinate_frame": "robot",
            "units": ["rad", "rad", "rad", "binary"],
            "gripper_polarity": "positive_open",
        },
    )


def save_npz(episode: Episode, path: str) -> None:
    payload: dict[str, Any] = {
        "timestamp": episode.timestamps,
        "action": episode.actions,
        "task": np.asarray(episode.tasks),
        **episode.observations,
        **{f"meta.{key}": np.asarray(value) for key, value in episode.metadata.items()},
    }
    np.savez_compressed(path, **payload)
