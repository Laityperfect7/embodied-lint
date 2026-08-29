"""Core, framework-neutral audit data contracts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Severity(IntEnum):
    """Issue severity ordered for threshold comparisons."""

    INFO = 1
    WARNING = 2
    ERROR = 3

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def parse(cls, value: str) -> Severity:
        try:
            return cls[value.upper()]
        except KeyError as exc:
            raise ValueError(f"Unknown severity: {value!r}.") from exc


@dataclass(frozen=True)
class Issue:
    """One deterministic finding with evidence and a remediation."""

    code: str
    severity: Severity
    title: str
    message: str
    recommendation: str
    signal: str | None = None
    frames: tuple[int, int] | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code.startswith("EL") or not self.code[2:].isdigit():
            raise ValueError("Issue codes must use the stable EL### form.")
        object.__setattr__(self, "evidence", MappingProxyType(dict(self.evidence)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.label,
            "title": self.title,
            "message": self.message,
            "recommendation": self.recommendation,
            "signal": self.signal,
            "frames": list(self.frames) if self.frames is not None else None,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class Episode:
    """A named robot episode represented by aligned NumPy signals."""

    source: str
    timestamps: NDArray[np.float64]
    actions: NDArray[Any]
    observations: Mapping[str, NDArray[Any]] = field(default_factory=dict)
    tasks: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamps", np.asarray(self.timestamps, dtype=np.float64))
        object.__setattr__(self, "actions", np.asarray(self.actions))
        object.__setattr__(
            self,
            "observations",
            MappingProxyType(
                {name: np.asarray(value) for name, value in self.observations.items()}
            ),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def frame_count(self) -> int:
        return int(self.timestamps.shape[0]) if self.timestamps.ndim else 0

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1]) if self.actions.ndim == 2 else 0

    @property
    def duration_s(self) -> float:
        if self.frame_count < 2:
            return 0.0
        return max(0.0, float(self.timestamps[-1] - self.timestamps[0]))

    @property
    def sample_rate_hz(self) -> float | None:
        if self.frame_count < 2:
            return None
        deltas = np.diff(self.timestamps)
        valid = deltas[np.isfinite(deltas) & (deltas > 0)]
        if valid.size == 0:
            return None
        return float(1.0 / np.median(valid))

    @property
    def image_keys(self) -> tuple[str, ...]:
        return tuple(
            key
            for key, value in self.observations.items()
            if value.ndim == 4 and value.shape[-1] in (1, 3, 4)
        )

    def fingerprint(self) -> str:
        """Hash signal identity and sampled content without reading every image byte."""
        digest = hashlib.blake2s(digest_size=16)
        digest.update(str(self.timestamps.shape).encode())
        digest.update(str(self.actions.shape).encode())
        for name, value in sorted(self.observations.items()):
            digest.update(name.encode())
            digest.update(str(value.shape).encode())
            digest.update(str(value.dtype).encode())
            if value.size:
                sample = np.ascontiguousarray(value.reshape(-1)[:: max(1, value.size // 256)])
                digest.update(sample.tobytes())
        if self.actions.size:
            digest.update(np.ascontiguousarray(self.actions).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class AuditReport:
    """Serializable audit result used by every reporter."""

    source: str
    fingerprint: str
    score: int
    grade: str
    issues: tuple[Issue, ...]
    metrics: Mapping[str, Any]
    traces: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    contract_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "traces", MappingProxyType(dict(self.traces)))

    @property
    def errors(self) -> int:
        return sum(issue.severity == Severity.ERROR for issue in self.issues)

    @property
    def warnings(self) -> int:
        return sum(issue.severity == Severity.WARNING for issue in self.issues)

    @property
    def passed(self) -> bool:
        return self.errors == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source": self.source,
            "fingerprint": self.fingerprint,
            "score": self.score,
            "grade": self.grade,
            "passed": self.passed,
            "contract": self.contract_name,
            "summary": {"errors": self.errors, "warnings": self.warnings},
            "metrics": dict(self.metrics),
            "issues": [issue.to_dict() for issue in self.issues],
            "traces": {name: list(values) for name, values in self.traces.items()},
        }
