"""Versionable train/deploy data contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from embodied_lint.config import AuditConfig
from embodied_lint.model import Episode, Issue, Severity


@dataclass(frozen=True)
class SignalContract:
    shape: tuple[int, ...]
    dtype: str
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "dtype": self.dtype, "required": self.required}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignalContract:
        return cls(
            shape=tuple(int(value) for value in data["shape"]),
            dtype=str(data["dtype"]),
            required=bool(data.get("required", True)),
        )


@dataclass(frozen=True)
class EpisodeContract:
    name: str
    sample_rate_hz: float | None
    action: SignalContract
    observations: dict[str, SignalContract]
    task_required: bool
    action_semantics: Mapping[str, Any]
    action_low: tuple[float, ...] | None = None
    action_high: tuple[float, ...] | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_semantics", MappingProxyType(dict(self.action_semantics)))

    @classmethod
    def lock(cls, episode: Episode, name: str = "robot-data-contract") -> EpisodeContract:
        if episode.actions.ndim != 2:
            raise ValueError("A contract can only be locked from a 2D action array.")
        if not np.all(np.isfinite(episode.actions)):
            raise ValueError("A trusted contract episode cannot contain non-finite actions.")
        finite_actions = np.where(np.isfinite(episode.actions), episode.actions, np.nan)
        lows = np.nanmin(finite_actions, axis=0)
        highs = np.nanmax(finite_actions, axis=0)
        span = np.maximum(highs - lows, 1e-6)
        lows = lows - span * 0.05
        highs = highs + span * 0.05
        return cls(
            name=name,
            sample_rate_hz=episode.sample_rate_hz,
            action=SignalContract(tuple(episode.actions.shape[1:]), str(episode.actions.dtype)),
            observations={
                key: SignalContract(tuple(value.shape[1:]), str(value.dtype))
                for key, value in sorted(episode.observations.items())
            },
            task_required=bool(episode.tasks),
            action_semantics={
                key: episode.metadata[key]
                for key in (
                    "action_type",
                    "action_space",
                    "coordinate_frame",
                    "units",
                    "gripper_polarity",
                )
                if key in episode.metadata
            },
            action_low=tuple(float(value) for value in lows),
            action_high=tuple(float(value) for value in highs),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "sample_rate_hz": self.sample_rate_hz,
            "action": self.action.to_dict(),
            "action_low": list(self.action_low) if self.action_low is not None else None,
            "action_high": list(self.action_high) if self.action_high is not None else None,
            "task_required": self.task_required,
            "action_semantics": dict(self.action_semantics),
            "observations": {
                key: value.to_dict() for key, value in sorted(self.observations.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeContract:
        version = int(data.get("schema_version", 0))
        if version != 1:
            raise ValueError(f"Unsupported contract schema version: {version}.")
        return cls(
            schema_version=version,
            name=str(data["name"]),
            sample_rate_hz=(
                float(data["sample_rate_hz"]) if data.get("sample_rate_hz") is not None else None
            ),
            action=SignalContract.from_dict(data["action"]),
            action_low=(
                tuple(float(value) for value in data["action_low"])
                if data.get("action_low") is not None
                else None
            ),
            action_high=(
                tuple(float(value) for value in data["action_high"])
                if data.get("action_high") is not None
                else None
            ),
            task_required=bool(data.get("task_required", False)),
            action_semantics=data.get("action_semantics", {}),
            observations={
                key: SignalContract.from_dict(value)
                for key, value in data.get("observations", {}).items()
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> EpisodeContract:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Contract root must be an object.")
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    def check(self, episode: Episode, config: AuditConfig) -> list[Issue]:
        issues: list[Issue] = []
        if episode.actions.ndim == 2:
            shape = tuple(episode.actions.shape[1:])
            if shape != self.action.shape:
                issues.append(
                    Issue(
                        "EL301",
                        Severity.ERROR,
                        "Action shape breaks the locked contract",
                        f"Expected action tail shape {self.action.shape}, received {shape}.",
                        "Use the same action ordering and embodiment used to lock the contract.",
                        signal="action",
                    )
                )
            if str(episode.actions.dtype) != self.action.dtype:
                issues.append(
                    Issue(
                        "EL302",
                        Severity.ERROR,
                        "Action dtype changed",
                        f"Expected {self.action.dtype}, received {episode.actions.dtype}.",
                        "Cast at the data boundary and version intentional dtype changes.",
                        signal="action",
                    )
                )
            if (
                self.action_low is not None
                and self.action_high is not None
                and shape == self.action.shape
            ):
                low = np.asarray(self.action_low)
                high = np.asarray(self.action_high)
                finite = np.isfinite(episode.actions)
                outside = finite & ((episode.actions < low) | (episode.actions > high))
                ratio = float(np.mean(outside)) if outside.size else 0.0
                if ratio > 0.01:
                    issues.append(
                        Issue(
                            "EL303",
                            Severity.WARNING,
                            "Action range drifted beyond training bounds",
                            f"{ratio:.1%} of finite action values exceed the locked range.",
                            "Verify units, normalization statistics, and "
                            "absolute-versus-delta semantics.",
                            signal="action",
                            evidence={"outside_ratio": ratio},
                        )
                    )

        expected = set(self.observations)
        actual = set(episode.observations)
        missing = sorted(expected.difference(actual))
        unexpected = sorted(actual.difference(expected))
        if missing:
            issues.append(
                Issue(
                    "EL311",
                    Severity.ERROR,
                    "Required observation keys are missing",
                    f"Missing keys: {', '.join(missing)}.",
                    "Restore the training-time key mapping before model preprocessing.",
                    evidence={"missing": missing},
                )
            )
        if unexpected:
            issues.append(
                Issue(
                    "EL312",
                    Severity.WARNING,
                    "Unexpected observation keys appeared",
                    f"New keys: {', '.join(unexpected)}.",
                    "Confirm that the target policy ignores or explicitly maps these signals.",
                    evidence={"unexpected": unexpected},
                )
            )
        for key in sorted(expected.intersection(actual)):
            value = episode.observations[key]
            expected_signal = self.observations[key]
            tail = tuple(value.shape[1:]) if value.ndim else ()
            if tail != expected_signal.shape:
                issues.append(
                    Issue(
                        "EL313",
                        Severity.ERROR,
                        "Observation shape changed",
                        f"{key!r}: expected {expected_signal.shape}, received {tail}.",
                        "Match training-time camera resolution, channel order, and "
                        "vector dimensions.",
                        signal=key,
                    )
                )
            if str(value.dtype) != expected_signal.dtype:
                issues.append(
                    Issue(
                        "EL314",
                        Severity.ERROR,
                        "Observation dtype changed",
                        f"{key!r}: expected {expected_signal.dtype}, received {value.dtype}.",
                        "Apply the same capture and preprocessing dtype used for training.",
                        signal=key,
                    )
                )
        if self.task_required and not any(task.strip() for task in episode.tasks):
            issues.append(
                Issue(
                    "EL321",
                    Severity.ERROR,
                    "Language instruction is missing",
                    "The locked contract requires a non-empty task instruction.",
                    "Attach the task text used by the policy tokenizer.",
                    signal="task",
                )
            )
        if self.action_semantics:
            missing_semantics = sorted(set(self.action_semantics).difference(episode.metadata))
            if missing_semantics:
                issues.append(
                    Issue(
                        "EL341",
                        Severity.ERROR,
                        "Action semantics metadata is missing",
                        f"Missing semantic fields: {', '.join(missing_semantics)}.",
                        "Carry action type, space, frame, units, and gripper convention "
                        "from collection through deployment.",
                        signal="action",
                        evidence={"missing": missing_semantics},
                    )
                )
            mismatched = {
                key: {"expected": expected, "received": episode.metadata.get(key)}
                for key, expected in self.action_semantics.items()
                if key in episode.metadata and episode.metadata[key] != expected
            }
            if mismatched:
                issues.append(
                    Issue(
                        "EL342",
                        Severity.ERROR,
                        "Action semantics changed",
                        f"Semantic fields differ: {', '.join(sorted(mismatched))}.",
                        "Restore the training convention or version an explicit adapter "
                        "and a new contract.",
                        signal="action",
                        evidence={"mismatched": mismatched},
                    )
                )
        if self.sample_rate_hz and episode.sample_rate_hz:
            drift = abs(episode.sample_rate_hz - self.sample_rate_hz) / self.sample_rate_hz
            if drift > config.rate_tolerance_ratio:
                issues.append(
                    Issue(
                        "EL331",
                        Severity.ERROR,
                        "Control frequency breaks the locked contract",
                        f"Expected {self.sample_rate_hz:.2f} Hz, received "
                        f"{episode.sample_rate_hz:.2f} Hz.",
                        "Resample deliberately or restore the training-time control "
                        "loop frequency.",
                        signal="timestamp",
                        evidence={"relative_drift": drift},
                    )
                )
        return issues
