# Why Now

EmbodiedLint is based on a narrow market observation: open VLA models and training stacks are growing faster than stable contracts between data, processors, checkpoints, and robots.

The result is a class of expensive silent failures—training converges, but deployment freezes, emits tiny actions, drifts, or uses the wrong observation features.

## Public signals

- LeRobot is actively evolving its dataset format; the [LeRobotDataset v3 documentation](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx) describes the current multimodal layout, while [issue #3786](https://github.com/huggingface/lerobot/issues/3786) shows that conversion can still produce visual features and statistics that downstream code cannot reliably use.
- A LeRobot user reported that adding a validation split produced near-zero deployment actions across ACT, π0, and SmolVLA, with normalization mismatch suspected in [issue #2851](https://github.com/huggingface/lerobot/issues/2851).
- OpenVLA users continue to report custom-data pipelines that look correct offline but fail on the robot, including action/normalization questions in [issue #312](https://github.com/openvla/openvla/issues/312).
- OpenPI examples make the observation contract concrete—named camera keys, padded 224×224 images, state vectors, prompts, and exact action-chunk shapes—rather than exposing one universal schema. See the official [DROID client example](https://github.com/Physical-Intelligence/openpi/blob/main/examples/droid/main.py).
- LeRobot documents real-time chunking specifically because slow VLA inference can make ordinary synchronous control discontinuous. See its official [inference documentation](https://github.com/huggingface/lerobot/blob/main/docs/source/inference.mdx).
- The ecosystem already has strong broad data tools such as [Forge](https://github.com/arpitg1304/forge). That is why EmbodiedLint is not another converter or studio: its focus is reviewable train/deploy contracts and CI evidence.

## Product thesis

The most shareable promise is not “support every model.” It is:

> Give me one episode and the contract it must satisfy; tell me exactly which assumption broke.

That promise works on CPU, without a robot, before a costly training run, and inside ordinary CI. The near-term opportunity is to become the preflight boundary that complements upstream frameworks rather than competing with their models, storage, or training loops.

## What would invalidate the thesis?

- Upstream frameworks converge on one versioned, cross-embodiment contract and enforce it end to end.
- Native framework validators cover processor-visible tensors, action semantics, split leakage, and train/deploy drift with stable machine-readable findings.
- Users consistently prefer automatic mutation over read-only evidence.

The roadmap should be revisited if those conditions become true.

