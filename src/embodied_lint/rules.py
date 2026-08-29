"""Deterministic, evidence-first episode rules."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import ClassVar, Protocol

import numpy as np

from embodied_lint.config import AuditConfig
from embodied_lint.model import Episode, Issue, Severity


class Rule(Protocol):
    code: str
    description: str

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]: ...


class SchemaRule:
    code = "EL100"
    description = "Required arrays, lengths, image layout, and timestamp provenance."

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        issues: list[Issue] = []
        if episode.metadata.get("synthetic_timestamps"):
            issues.append(
                Issue(
                    "EL101",
                    Severity.ERROR,
                    "Capture timestamps are missing",
                    "The loader had to synthesize timestamps from frame indices.",
                    "Record monotonic capture timestamps in seconds; do not infer "
                    "timing after collection.",
                    signal="timestamp",
                )
            )
        if episode.timestamps.ndim != 1:
            issues.append(
                Issue(
                    "EL102",
                    Severity.ERROR,
                    "Timestamp array is not one-dimensional",
                    f"Received timestamp shape {episode.timestamps.shape}.",
                    "Store exactly one capture timestamp per control step.",
                    signal="timestamp",
                )
            )
        if episode.actions.ndim != 2:
            issues.append(
                Issue(
                    "EL103",
                    Severity.ERROR,
                    "Action array is not [time, action_dim]",
                    f"Received action shape {episode.actions.shape}.",
                    "Flatten action features into a stable second dimension.",
                    signal="action",
                )
            )
        elif episode.actions.shape[0] != episode.frame_count:
            issues.append(
                Issue(
                    "EL104",
                    Severity.ERROR,
                    "Action and timestamp lengths differ",
                    f"Found {episode.actions.shape[0]} actions and "
                    f"{episode.frame_count} timestamps.",
                    "Repair alignment at collection time; do not silently truncate either signal.",
                    signal="action",
                )
            )
        if episode.frame_count < config.min_frames:
            issues.append(
                Issue(
                    "EL105",
                    Severity.WARNING,
                    "Episode is too short for reliable checks",
                    f"Found {episode.frame_count} frames; recommended minimum is "
                    f"{config.min_frames}.",
                    "Collect a longer episode or treat downstream statistics as low confidence.",
                )
            )
        for key, value in episode.observations.items():
            if value.ndim == 0 or value.shape[0] != episode.frame_count:
                length = 0 if value.ndim == 0 else int(value.shape[0])
                issues.append(
                    Issue(
                        "EL111",
                        Severity.ERROR,
                        "Observation length breaks episode alignment",
                        f"{key!r} has {length} steps; expected {episode.frame_count}.",
                        "Preserve a shared step index across observation, state, "
                        "and action signals.",
                        signal=key,
                    )
                )
            if "image" in key.lower() or "camera" in key.lower():
                if value.ndim != 4 or value.shape[-1] not in (1, 3, 4):
                    issues.append(
                        Issue(
                            "EL112",
                            Severity.ERROR,
                            "Image signal is not [time, height, width, channels]",
                            f"{key!r} has shape {value.shape}.",
                            "Convert images to explicit THWC layout before locking "
                            "a model contract.",
                            signal=key,
                        )
                    )
                elif value.dtype != np.uint8:
                    issues.append(
                        Issue(
                            "EL113",
                            Severity.WARNING,
                            "Captured image dtype is not uint8",
                            f"{key!r} uses {value.dtype}.",
                            "Document normalized images explicitly or keep capture "
                            "data as RGB uint8.",
                            signal=key,
                        )
                    )
        return issues


class TimingRule:
    code = "EL200"
    description = "Non-finite, non-monotonic, gapped, and jittery control timestamps."

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        timestamps = episode.timestamps
        if timestamps.ndim != 1 or timestamps.size < 2:
            return []
        issues: list[Issue] = []
        nonfinite = np.flatnonzero(~np.isfinite(timestamps))
        if nonfinite.size:
            issues.append(
                Issue(
                    "EL201",
                    Severity.ERROR,
                    "Timestamps contain NaN or infinity",
                    f"Found {nonfinite.size} non-finite timestamps.",
                    "Fix the capture clock and reject incomplete records at ingestion.",
                    signal="timestamp",
                    frames=(int(nonfinite[0]), int(nonfinite[-1])),
                    evidence={"count": int(nonfinite.size)},
                )
            )
            return issues
        deltas = np.diff(timestamps)
        nonpositive = np.flatnonzero(deltas <= 0)
        if nonpositive.size:
            issues.append(
                Issue(
                    "EL202",
                    Severity.ERROR,
                    "Timestamps are not strictly increasing",
                    f"Found {nonpositive.size} duplicate or reversed intervals.",
                    "Use a monotonic clock and serialize samples in capture order.",
                    signal="timestamp",
                    frames=(int(nonpositive[0]), int(nonpositive[-1] + 1)),
                )
            )
        positive = deltas[deltas > 0]
        if positive.size == 0:
            return issues
        median = float(np.median(positive))
        gaps = np.flatnonzero(deltas > median * config.max_gap_factor)
        if gaps.size:
            max_gap = float(np.max(deltas[gaps]))
            issues.append(
                Issue(
                    "EL203",
                    Severity.ERROR,
                    "Control stream contains dropped-time gaps",
                    f"Largest interval is {max_gap:.4f}s versus a {median:.4f}s median.",
                    "Inspect capture backpressure, transport stalls, and blocking inference calls.",
                    signal="timestamp",
                    frames=(int(gaps[0]), int(gaps[-1] + 1)),
                    evidence={"max_gap_s": max_gap, "median_step_s": median},
                )
            )
        jitter = float(np.std(positive) / median) if median > 0 else 0.0
        if jitter > config.max_jitter_ratio:
            issues.append(
                Issue(
                    "EL204",
                    Severity.WARNING,
                    "Control frequency is unstable",
                    f"Interval jitter ratio is {jitter:.3f}; limit is "
                    f"{config.max_jitter_ratio:.3f}.",
                    "Measure scheduling latency and record source-side timestamps.",
                    signal="timestamp",
                    evidence={"jitter_ratio": jitter},
                )
            )
        return issues


class NumericRule:
    code = "EL400"
    description = "NaN and infinity in actions or numeric observations."

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        del config
        signals: list[tuple[str, np.ndarray]] = [("action", episode.actions)]
        signals.extend(episode.observations.items())
        issues: list[Issue] = []
        for name, value in signals:
            if not np.issubdtype(value.dtype, np.number):
                continue
            nonfinite = np.flatnonzero(~np.isfinite(value).reshape(-1))
            if nonfinite.size:
                issues.append(
                    Issue(
                        "EL401",
                        Severity.ERROR,
                        "Numeric signal contains NaN or infinity",
                        f"{name!r} contains {nonfinite.size} non-finite values.",
                        "Reject the episode or repair values from a traceable raw source.",
                        signal=name,
                        evidence={"count": int(nonfinite.size)},
                    )
                )
        return issues


class ActionRule:
    code = "EL500"
    description = "Stuck, constant, saturated, and robustly anomalous action channels."

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        actions = episode.actions
        if actions.ndim != 2 or actions.shape[0] < 2 or not np.issubdtype(actions.dtype, np.number):
            return []
        issues: list[Issue] = []
        finite_actions = np.where(np.isfinite(actions), actions, np.nan)
        std = np.nanstd(finite_actions, axis=0)
        constant = np.flatnonzero(std <= config.zero_variance_std)
        if constant.size:
            issues.append(
                Issue(
                    "EL501",
                    Severity.WARNING,
                    "Action channels have near-zero variance",
                    f"Constant channels: {constant.tolist()}.",
                    "Confirm unused dimensions, actuator mapping, and normalization statistics.",
                    signal="action",
                    evidence={"channels": constant.tolist()},
                )
            )
        deltas = np.linalg.norm(np.diff(finite_actions, axis=0), axis=1)
        stuck_ratio = float(np.mean(deltas <= config.zero_variance_std))
        if stuck_ratio >= config.stuck_action_ratio:
            issues.append(
                Issue(
                    "EL502",
                    Severity.WARNING,
                    "Episode actions are almost entirely stuck",
                    f"{stuck_ratio:.1%} of consecutive action steps are unchanged.",
                    "Check teleoperation capture, policy output scaling, and "
                    "action chunk execution.",
                    signal="action",
                    evidence={"stuck_ratio": stuck_ratio},
                )
            )
        saturation = np.abs(finite_actions) >= config.saturation_value
        saturation_ratio = float(np.nanmean(saturation)) if saturation.size else 0.0
        if saturation_ratio >= config.saturation_ratio:
            issues.append(
                Issue(
                    "EL503",
                    Severity.WARNING,
                    "Actions frequently sit on normalized limits",
                    f"{saturation_ratio:.1%} of values are at or beyond "
                    f"±{config.saturation_value:.2f}.",
                    "Verify clipping, unit conversion, and whether the action space is normalized.",
                    signal="action",
                    evidence={"saturation_ratio": saturation_ratio},
                )
            )
        median = np.nanmedian(finite_actions, axis=0)
        mad = np.nanmedian(np.abs(finite_actions - median), axis=0)
        scale = np.where(mad > 1e-9, mad * 1.4826, np.nan)
        robust_z = np.abs((finite_actions - median) / scale)
        outlier_rows = np.flatnonzero(np.any(robust_z > config.robust_outlier_z, axis=1))
        if outlier_rows.size:
            issues.append(
                Issue(
                    "EL504",
                    Severity.WARNING,
                    "Action trace contains abrupt robust outliers",
                    f"Found {outlier_rows.size} anomalous control steps.",
                    "Inspect the cited steps for unit jumps, encoder resets, or unsafe spikes.",
                    signal="action",
                    frames=(int(outlier_rows[0]), int(outlier_rows[-1])),
                    evidence={"count": int(outlier_rows.size)},
                )
            )
        return issues


def _image_fingerprint(image: np.ndarray) -> bytes:
    sample = np.ascontiguousarray(image[::8, ::8, :3] if image.ndim == 3 else image[::8, ::8])
    return hashlib.blake2s(sample.tobytes(), digest_size=8).digest()


class VisionRule:
    code = "EL600"
    description = "Frozen, dark, and overexposed camera sequences."

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        issues: list[Issue] = []
        for key in episode.image_keys:
            images = episode.observations[key]
            fingerprints = [_image_fingerprint(image) for image in images]
            longest = 1
            run = 1
            run_end = 0
            for index in range(1, len(fingerprints)):
                if fingerprints[index] == fingerprints[index - 1]:
                    run += 1
                    if run > longest:
                        longest = run
                        run_end = index
                else:
                    run = 1
            if longest >= config.frozen_run_frames:
                issues.append(
                    Issue(
                        "EL601",
                        Severity.ERROR,
                        "Camera stream contains a frozen run",
                        f"{key!r} repeats the same sampled content for {longest} frames.",
                        "Check camera transport, decode errors, and last-frame replay behavior.",
                        signal=key,
                        frames=(run_end - longest + 1, run_end),
                        evidence={"longest_run": longest},
                    )
                )
            sample_indices = np.linspace(0, len(images) - 1, min(len(images), 64), dtype=int)
            sampled = images[sample_indices, ..., :3].astype(np.float32)
            luma = np.mean(sampled, axis=(1, 2, 3))
            dark_ratio = float(np.mean(luma < config.dark_luma))
            bright_ratio = float(np.mean(luma > config.bright_luma))
            if dark_ratio > 0.10:
                issues.append(
                    Issue(
                        "EL602",
                        Severity.WARNING,
                        "Camera sequence contains dark frames",
                        f"{dark_ratio:.1%} of sampled {key!r} frames are below "
                        "the luminance threshold.",
                        "Inspect lighting, exposure, lens occlusion, and decode failures.",
                        signal=key,
                        evidence={"dark_ratio": dark_ratio},
                    )
                )
            if bright_ratio > 0.10:
                issues.append(
                    Issue(
                        "EL603",
                        Severity.WARNING,
                        "Camera sequence contains overexposed frames",
                        f"{bright_ratio:.1%} of sampled {key!r} frames exceed "
                        "the luminance threshold.",
                        "Inspect auto-exposure, reflective surfaces, and lighting transitions.",
                        signal=key,
                        evidence={"bright_ratio": bright_ratio},
                    )
                )
        return issues


class TaskRule:
    code = "EL700"
    description = "Missing, placeholder, and inconsistent language instructions."
    placeholders: ClassVar[frozenset[str]] = frozenset(
        {"task", "todo", "none", "n/a", "do something", "test"}
    )

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        del config
        if not episode.tasks or not any(task.strip() for task in episode.tasks):
            return [
                Issue(
                    "EL701",
                    Severity.WARNING,
                    "Episode has no language instruction",
                    "No non-empty task or prompt was found.",
                    "Record the exact instruction presented during collection.",
                    signal="task",
                )
            ]
        normalized = [task.strip().lower() for task in episode.tasks if task.strip()]
        issues: list[Issue] = []
        placeholders = sorted(set(normalized).intersection(self.placeholders))
        if placeholders:
            issues.append(
                Issue(
                    "EL702",
                    Severity.WARNING,
                    "Task uses placeholder language",
                    f"Placeholder instructions found: {', '.join(placeholders)}.",
                    "Use a concrete, reproducible instruction grounded in the "
                    "collected trajectory.",
                    signal="task",
                )
            )
        if len(set(normalized)) > 1 and len(normalized) == episode.frame_count:
            changes = sum(left != right for left, right in pairwise(normalized))
            if changes > 0:
                issues.append(
                    Issue(
                        "EL703",
                        Severity.WARNING,
                        "Task text changes inside one episode",
                        f"Instruction changes {changes} time(s) across the trajectory.",
                        "Split task transitions into explicit episodes or event annotations.",
                        signal="task",
                        evidence={"changes": changes},
                    )
                )
        return issues


DEFAULT_RULES: tuple[Rule, ...] = (
    SchemaRule(),
    TimingRule(),
    NumericRule(),
    ActionRule(),
    VisionRule(),
    TaskRule(),
)


def rule_catalog(rules: Sequence[Rule] = DEFAULT_RULES) -> Iterable[tuple[str, str]]:
    return ((rule.code, rule.description) for rule in rules)
