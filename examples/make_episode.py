"""Create a minimal EmbodiedLint-compatible episode fixture."""

import numpy as np


def main() -> None:
    frames = 60
    timestamps = np.arange(frames, dtype=np.float64) / 20
    actions = np.stack(
        [np.sin(np.linspace(0, 3, frames)), np.cos(np.linspace(0, 3, frames))], axis=1
    ).astype(np.float32)
    states = np.cumsum(actions, axis=0).astype(np.float32) / 20
    images = np.zeros((frames, 32, 48, 3), dtype=np.uint8)
    for index in range(frames):
        images[index, :, :, 0] = index * 3 % 256
        images[index, :, :, 1] = np.arange(48, dtype=np.uint8)

    np.savez_compressed(
        "episode.npz",
        timestamp=timestamps,
        action=actions,
        task=np.asarray(["move to the target"]),
        **{
            "observation.state": states,
            "observation.images.front": images,
        },
    )
    print("Wrote episode.npz")


if __name__ == "__main__":
    main()
