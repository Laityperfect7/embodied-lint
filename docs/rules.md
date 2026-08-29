# Rule Reference

EmbodiedLint rule IDs are stable public output. A rule may gain better evidence without changing its ID; a semantic change requires a new ID.

Severity has a narrow meaning:

- **Error** — the episode is structurally invalid or breaks an explicit locked contract.
- **Warning** — the pattern is suspicious but can be legitimate for a documented task or embodiment.
- **Info** — useful context that should not block a default gate.

## Schema — EL1xx

| ID | Default | Finding | Common legitimate exception |
| --- | --- | --- | --- |
| EL101 | Error | Capture timestamps are missing and were synthesized | Deliberately untimed offline demonstrations; do not use them for rate-sensitive training |
| EL102 | Error | Timestamp array is not one-dimensional | None in the v0.1 contract |
| EL103 | Error | Action is not `[time, action_dim]` | Temporal action chunks must be flattened or represented by a future typed contract |
| EL104 | Error | Action and timestamp lengths differ | None; silent truncation is intentionally rejected |
| EL105 | Warning | Episode is shorter than `min_frames` | Unit tests, calibration poses, or intentional micro-trajectories |
| EL111 | Error | Observation length differs from episode time | Event annotations should use metadata rather than aligned observation keys |
| EL112 | Error | Camera-like signal is not THWC | Encoded video paths belong in a native dataset reader, not the NPZ pixel fixture |
| EL113 | Warning | Camera-like signal is not `uint8` | Explicitly normalized or HDR capture; lock and document the dtype |

## Timing — EL2xx

| ID | Default | Finding | Tuning guidance |
| --- | --- | --- | --- |
| EL201 | Error | Non-finite timestamps | Fix at collection; no threshold |
| EL202 | Error | Duplicate or reversed timestamps | Use a monotonic clock and capture order |
| EL203 | Error | Interval exceeds `median × max_gap_factor` | Increase only for event-driven policies |
| EL204 | Warning | Interval standard deviation / median is too high | Hardware-triggered sensors can use a tighter threshold |

EL203 describes a timing gap, not proof that a frame was dropped. The report deliberately uses evidence language rather than inventing a root cause.

## Locked contract — EL3xx

| ID | Default | Finding |
| --- | --- | --- |
| EL301 | Error | Action tail shape changed |
| EL302 | Error | Action dtype changed |
| EL303 | Warning | More than 1% of action values exceed the training-time observed range plus 5% margin |
| EL311 | Error | Required observation key is missing |
| EL312 | Warning | New observation key appeared |
| EL313 | Error | Observation tail shape changed |
| EL314 | Error | Observation dtype changed |
| EL321 | Error | A contract-required task is absent |
| EL331 | Error | Median control rate drift exceeds `rate_tolerance_ratio` |
| EL341 | Error | Required action-semantics metadata is missing |
| EL342 | Error | Action type, space, frame, units, or gripper convention changed |

A locked range is evidence of distribution drift, not a physical joint limit. Physical limits require a robot manifest planned for a later release.

## Numeric — EL4xx

| ID | Default | Finding |
| --- | --- | --- |
| EL401 | Error | NaN or infinity in an action or numeric observation |

EmbodiedLint never replaces or interpolates invalid values.

## Action — EL5xx

| ID | Default | Finding | Common legitimate exception |
| --- | --- | --- | --- |
| EL501 | Warning | One or more channels have near-zero variance | Padding dimensions, fixed gripper, or unused embodiment channels |
| EL502 | Warning | Consecutive action vectors are unchanged for most of the episode | Hold-position tasks or absolute-position controllers |
| EL503 | Warning | Large fraction of values are at normalized ±limits | Binary gripper channels; exclude through a future semantic manifest |
| EL504 | Warning | Robust MAD z-score finds abrupt action steps | Intentional contact, release, or mode transitions |

These rules do not infer absolute versus delta semantics. A warning should lead to contract documentation, not automatic deletion.

## Vision — EL6xx

| ID | Default | Finding | Method |
| --- | --- | --- | --- |
| EL601 | Error | Sampled image content repeats for a configured run | BLAKE2s over every eighth pixel |
| EL602 | Warning | More than 10% of sampled frames are dark | Mean RGB luminance proxy |
| EL603 | Warning | More than 10% of sampled frames are bright | Mean RGB luminance proxy |

EL601 can trigger in a truly static scene. Increase `frozen_run_frames` or run it alongside motion-aware rules when the robot remains stationary for long periods.

## Language — EL7xx

| ID | Default | Finding |
| --- | --- | --- |
| EL701 | Warning | No non-empty task/prompt |
| EL702 | Warning | Placeholder task such as `test`, `task`, or `do something` |
| EL703 | Warning | Frame-aligned task text changes inside one episode |

These are deterministic string checks. v0.1 does not call a VLM or judge whether pixels semantically match an instruction.

## Split and deployment drift — EL8xx

| ID | Default | Finding |
| --- | --- | --- |
| EL801 | Error | Baseline and candidate episode fingerprints are identical |
| EL802 | Warning | Standardized action mean shift exceeds `distribution_shift_z` |
| EL803 | Warning | Action standard-deviation ratio exceeds `std_ratio_limit` |

EL801 catches exact leakage, not near duplicates or clips from the same parent video. Provenance-aware and perceptual duplicate checks are roadmap work.

## Scoring

The score is a compact display heuristic:

- start at 100;
- subtract 15 per error;
- subtract 5 per warning;
- subtract 1 per info finding;
- floor at 0.

Grades are A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60, and F below 60. CI should gate on severity, not score. A score cannot prove that a policy will work or that a robot is safe.
