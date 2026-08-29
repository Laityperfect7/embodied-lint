# Format Integrations

## v0.1 boundary

The first release accepts NPZ episodes because the format is:

- available anywhere NumPy runs;
- explicit enough for contract fixtures;
- easy to generate from a robot loop, simulator, or dataset sample;
- safe when `allow_pickle=False`;
- small enough to use in CI.

It is not intended to replace LeRobotDataset, RLDS, HDF5, MCAP, rosbags, or encoded video storage.

## LeRobot v3 adapter pattern

Until the native reader lands, export one representative episode using the same processor path used by training:

```python
import numpy as np

sample = {
    "timestamp": timestamps,
    "action": actions,
    "task": np.asarray([task]),
}
for camera_name, frames in camera_arrays.items():
    sample[f"observation.images.{camera_name}"] = frames
sample["observation.state"] = states

np.savez_compressed("contract-fixture.npz", **sample)
```

Do not export only metadata: processor bugs often appear in the final dtype, shape, key mapping, or rate.

The native reader roadmap requires:

- LeRobotDataset v3 feature and episode metadata validation;
- sampled video decode rather than loading full episodes into RAM;
- processor-visible names and tensor layout;
- explicit upstream release fixtures;
- no implicit data upload.

## OpenPI, OpenVLA, and GR00T profiles

Target profiles are intentionally absent from v0.1. A trustworthy profile must name an upstream version and source its assertions from official configuration or example code. It cannot guess that every checkpoint in a family uses the same cameras, state order, action dimension, or normalization key.

A future profile will extend a locked contract with:

- required observation keys and ordering;
- image size, layout, dtype, and padding/crop semantics;
- action/state feature names and dimensions;
- control rate and action horizon;
- normalization-statistics provenance;
- action semantics and embodiment identifiers.

## CI fixture strategy

Do not commit private robot recordings to a public repository. Create a minimal synthetic or consented fixture that preserves shapes, dtypes, timing, and representative action statistics without identifiable image content.

