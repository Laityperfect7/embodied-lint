<p align="center"><img src="assets/banner.svg" alt="EmbodiedLint" width="100%"></p>

<p align="center">
  <a href="https://github.com/Laityperfect7/embodied-lint/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Laityperfect7/embodied-lint/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3b82f6.svg">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-22c55e.svg"></a>
  <img alt="Local only" src="https://img.shields.io/badge/data-local--only-14b8a6.svg">
</p>

**EmbodiedLint catches robot-data contract bugs before they become model failures.** Lock a trusted training episode, scan new recordings, compare validation or deployment data, and fail CI on deterministic evidence—not vibes.

```text
$ embodiedlint scan rollout.npz --contract robot.contract.json

EmbodiedLint  F · 30/100
Result        FAIL (3 errors, 5 warnings)

ERROR  EL203  Control stream contains dropped-time gaps
ERROR  EL401  Numeric signal contains NaN or infinity
ERROR  EL601  Camera stream contains a frozen run
WARN   EL702  Task uses placeholder language
```

> **Status:** v0.1 is an alpha, framework-neutral NPZ reference implementation. It proves the contract and reporting model; native LeRobot v3 readers and versioned VLA target profiles are roadmap work, not claimed features.

## The problem is no longer “do we have a VLA?”

It is “why does this checkpoint freeze, drift, or command tiny actions on my robot?” The cause is often upstream of the model:

- train and deploy use different image keys, shapes, or dtypes;
- action channels changed order, units, range, or embodiment;
- validation inherited incompatible normalization statistics;
- a 10 Hz dataset is replayed through a 5 Hz control loop;
- camera frames freeze while proprioception and actions continue;
- timestamps hide drops, reversal, jitter, or blocking inference;
- task text is missing, unstable, or still says `do something`.

EmbodiedLint turns those assumptions into a versioned gate.

## Ten-second demo

```bash
git clone https://github.com/Laityperfect7/embodied-lint.git
cd embodied-lint
python -m pip install -e .
embodiedlint demo --html report.html --json report.json --sarif report.sarif
```

The demo creates a deterministic corrupted episode in memory. It needs no camera, robot, GPU, network, or model weights.

<p align="center"><img src="assets/report-preview.svg" alt="EmbodiedLint self-contained HTML report" width="100%"></p>

## The contract workflow

### 1. Lock known-good training data

```bash
embodiedlint lock train_episode.npz \
  --name so101-red-block-v1 \
  --output robot.contract.json
```

The contract records:

- action tail shape and dtype;
- action ranges with a small observed-data margin;
- every observation key, tail shape, and dtype;
- median control frequency;
- whether language is required;
- explicit action type, space, coordinate frame, units, and gripper convention when provided;
- a schema version suitable for code review.

### 2. Gate validation or deployment data

```bash
embodiedlint scan deploy_episode.npz \
  --contract robot.contract.json \
  --html preflight.html \
  --sarif preflight.sarif \
  --fail-on error
```

### 3. Compare distributions and split integrity

```bash
embodiedlint compare train_episode.npz validation_episode.npz \
  --json split-diff.json \
  --fail-on warning
```

The comparison reuses the inferred training contract, checks action mean/variance drift, and catches exact episode leakage by deterministic content fingerprint.

## What v0.1 catches

| Family | Examples | Stable IDs |
| --- | --- | --- |
| Schema | missing capture time, action/observation length mismatch, invalid image layout | `EL101–EL113` |
| Timing | NaN clocks, reversed timestamps, dropped-time gaps, jitter | `EL201–EL204` |
| Contract | action shape/dtype/range and semantic drift, missing keys, camera shape changes, rate mismatch | `EL301–EL342` |
| Numeric | NaN and infinity in any numeric signal | `EL401` |
| Action | zero-variance channels, stuck actions, saturation, robust spikes | `EL501–EL504` |
| Vision | sampled frozen runs, dark sequences, overexposure | `EL601–EL603` |
| Language | missing, placeholder, or changing instructions | `EL701–EL703` |
| Split drift | exact leakage, action mean shift, variance shift | `EL801–EL803` |

Every finding includes severity, evidence, signal, optional frame range, and a remediation. See the complete [rule reference](docs/rules.md), including false-positive boundaries.

## Portable episode format

The v0.1 reader intentionally starts with a safe, transparent NPZ boundary:

```python
import numpy as np

np.savez_compressed(
    "episode.npz",
    timestamp=timestamps,  # [T], seconds, monotonic
    action=actions,  # [T, A]
    task=np.asarray(["place the block"]),
    **{
        "observation.state": states,  # [T, S]
        "observation.images.front": front_rgb,  # [T, H, W, C], uint8
        "meta.action_type": np.asarray("delta"),
        "meta.action_space": np.asarray("joint"),
        "meta.coordinate_frame": np.asarray("robot"),
        "meta.units": np.asarray(["rad", "rad", "rad", "binary"]),
    },
)
```

Accepted timestamp aliases are `timestamp`, `timestamps`, `time`, and `time_s`; action accepts `action` or `actions`. Other arrays remain named observations. Pickle loading is disabled, so object payloads fail closed.

This is not a proposal for another robotics storage format. It is a small interoperability fixture while native readers are built. See [format integrations](docs/integrations.md).

## CI-native output

EmbodiedLint emits four views from the same `AuditReport`:

- **terminal** for local iteration;
- **JSON** with a versioned schema and deterministic fingerprint;
- **SARIF 2.1** for annotations and code scanning;
- **HTML** with no CDN, JavaScript, image upload, or external asset.

Machine-readable schemas live in [`schemas/`](schemas/).

```yaml
- name: Preflight robot episode
  run: |
    python -m pip install -e .
    embodiedlint scan fixtures/episode.npz \
      --contract contracts/robot.contract.json \
      --sarif reports/embodiedlint.sarif \
      --fail-on error
```

Exit code `0` means the selected threshold passed, `2` means findings crossed it, and `1` means the input or configuration could not be read.

## Honest positioning

EmbodiedLint does not pretend general data-quality tooling is an empty market.

| Project | Strongest focus | EmbodiedLint difference |
| --- | --- | --- |
| [Forge](https://github.com/arpitg1304/forge) | Broad conversion, scoring, filtering, deduplication, and studio workflows | Narrow, read-only train/deploy contract gates with stable CI findings |
| [lerobot-doctor](https://github.com/jashshah999/lerobot-doctor) | LeRobot dataset integrity and policy gates | Framework-neutral contract lock/compare semantics |
| [Calibra](https://github.com/omertt27/Calibra) | Dataset quality, coverage, and curation | Version-controlled schema/rate/range compatibility before inference |

The long-term moat is not another collection of generic blur metrics. It is reproducible evidence that data, processors, checkpoints, and robot control semantics agree.

## Privacy and safety

- Everything runs locally. EmbodiedLint has no telemetry or upload path.
- Reports include metrics and issue evidence, not image pixels.
- NPZ object arrays and pickle payloads are rejected.
- Rules are read-only; they never delete, rewrite, “repair,” or upload source data.
- Fingerprints are deterministic content digests, not reversible media copies.

EmbodiedLint is a research preflight tool. It is **not** a safety controller, collision checker, or functional-safety certification. Keep independent motion limits, emergency stops, and robot-side validation.

## What it does not do

- train, fine-tune, serve, or benchmark a VLA;
- convert whole datasets between storage formats;
- claim that a high heuristic score guarantees policy success;
- infer undocumented action semantics from numbers alone;
- use a VLM to make default pass/fail decisions;
- mutate source episodes.

## Roadmap

1. LeRobot v3 metadata/Parquet/video reader with zero-copy sampling.
2. Explicit action semantics: absolute/delta/velocity, joint/EEF, frames, and units.
3. Versioned `pi0`, `smolvla`, `openvla`, and `groot` profiles tied to upstream releases.
4. Camera/action lag, state response, and clock-drift evidence.
5. Near-duplicate leakage across directories and provenance-aware split checks.
6. JUnit output, baseline suppression, and third-party rule plugins.

Acceptance criteria live in [ROADMAP.md](ROADMAP.md).

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=embodied_lint --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
```

The test suite uses generated episodes and requires no hardware or network. Contributions must include a corruption fixture that proves a rule fails for the intended reason and stays silent on a clean control.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing a rule. The best contributions describe one silent model failure, link it to an upstream contract, provide a minimal corrupted fixture, and document legitimate cases that must not fail.

## Why now?

The market evidence behind this scope is documented in [docs/why-now.md](docs/why-now.md). The short version: VLA models are proliferating faster than stable data/processor/robot contracts, and the costly failures are often silent.

## License

[MIT](LICENSE) © 2026 EmbodiedLint contributors.
