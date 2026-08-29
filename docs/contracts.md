# Data Contracts

An EmbodiedLint contract is a small JSON file generated from a trusted episode and reviewed like code. It captures assumptions that otherwise live in notebook cells, processor classes, or tribal knowledge.

## Example

```json
{
  "schema_version": 1,
  "name": "so101-red-block-v1",
  "sample_rate_hz": 30.0,
  "action": {
    "shape": [6],
    "dtype": "float32",
    "required": true
  },
  "action_low": [-0.5, -0.4, -0.3, -0.2, -0.2, 0.0],
  "action_high": [0.5, 0.4, 0.3, 0.2, 0.2, 1.0],
  "task_required": true,
  "action_semantics": {
    "action_type": "delta",
    "action_space": "joint",
    "coordinate_frame": "robot",
    "units": ["rad", "rad", "rad", "rad", "rad", "binary"],
    "gripper_polarity": "positive_open"
  },
  "observations": {
    "observation.images.front": {
      "shape": [480, 640, 3],
      "dtype": "uint8",
      "required": true
    },
    "observation.state": {
      "shape": [6],
      "dtype": "float32",
      "required": true
    }
  }
}
```

## Why lock observed ranges?

Action range drift often reveals a deeper semantic mismatch: degrees instead of radians, millimeters instead of meters, absolute instead of delta commands, a reversed gripper convention, or normalization statistics from another embodiment.

The v0.1 range is the observed per-channel minimum and maximum with a 5% span margin. It is intentionally labeled distribution evidence, not a robot limit. Future semantic manifests will separate:

- physical joint/workspace bounds;
- normalized model ranges;
- training-distribution quantiles;
- controller saturation limits.

## Version control workflow

1. Lock from a reviewed, known-good training episode.
2. Commit the JSON next to the training configuration.
3. Scan every new collection, converted dataset fixture, and deployment capture.
4. Review contract diffs explicitly when hardware, processor, or policy changes.
5. Give intentional breaking changes a new contract name/version.

Do not regenerate a contract automatically when a scan fails. That turns a regression detector into a rubber stamp.
