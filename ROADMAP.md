# Roadmap

EmbodiedLint will stay a read-only preflight tool. Conversion, training, dataset hosting, and robot control are explicit non-goals.

## 0.2 — Native data, not just fixtures

- LeRobot v3 metadata, Parquet, and sampled video reader.
- Dataset-directory aggregation with per-episode findings.
- Bounded-memory scans and configurable sampling.
- JUnit output and stable JSON Schema.

Acceptance criteria: validate public LeRobot v3 fixtures on Linux, macOS, and Windows without loading full video collections into RAM.

## 0.3 — Action semantics

- Robot manifest for action type: absolute, delta, or velocity.
- Space: joint, end-effector, base, or composite.
- Coordinate frame and unit declarations.
- Quaternion order/norm, gripper polarity, feature ordering, and padding masks.
- Physical bound versus normalized range separation.

Acceptance criteria: every semantic rule has a corrupted fixture and a documented legitimate exception; no rule silently guesses semantics.

## 0.4 — Cross-modal causality

- Camera/action fixed-lag evidence.
- Long-episode clock drift.
- State response after action commands.
- Frozen vision while proprioception moves.
- Multi-camera timing alignment when source timestamps exist.

Acceptance criteria: synthetic lag injection recovers known offsets within one sample across supported rates, with confidence reported.

## 0.5 — Target profiles

- Versioned profiles for selected OpenPI, SmolVLA, OpenVLA, and GR00T releases.
- Processor-visible key, layout, dtype, horizon, and normalization checks.
- Profile source links and compatibility matrix generated from CI fixtures.
- Clear distinction between family defaults and checkpoint-specific contracts.

Acceptance criteria: every advertised profile names an upstream commit/release and passes a fixture derived from official example code.

## 0.6 — Leakage and provenance

- Near-duplicate episode search across train/validation/test.
- Parent-video and clip provenance.
- Operator, robot, scene, and task split audits.
- Baseline suppression to block only new findings.
- Third-party rule entry points.

## 1.0 — Stable preflight boundary

- Stable rule IDs, contract schema, report schemas, and exit codes.
- Upgrade and deprecation policy.
- Reproducible corruption benchmark.
- Performance and memory budgets.
- Independent review of privacy and unsafe-input handling.

