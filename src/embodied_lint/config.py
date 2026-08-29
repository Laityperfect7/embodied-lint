"""Audit thresholds with JSON/TOML loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import tomllib


@dataclass(frozen=True)
class AuditConfig:
    min_frames: int = 8
    max_gap_factor: float = 3.0
    max_jitter_ratio: float = 0.25
    frozen_run_frames: int = 6
    dark_luma: float = 8.0
    bright_luma: float = 247.0
    stuck_action_ratio: float = 0.97
    saturation_value: float = 0.98
    saturation_ratio: float = 0.20
    zero_variance_std: float = 1e-6
    robust_outlier_z: float = 8.0
    rate_tolerance_ratio: float = 0.10
    distribution_shift_z: float = 2.0
    std_ratio_limit: float = 3.0

    def __post_init__(self) -> None:
        if self.min_frames < 1 or self.frozen_run_frames < 2:
            raise ValueError("Frame-count thresholds are invalid.")
        ratios = (
            self.max_jitter_ratio,
            self.stuck_action_ratio,
            self.saturation_ratio,
            self.rate_tolerance_ratio,
        )
        if any(value < 0 for value in ratios):
            raise ValueError("Ratio thresholds must be non-negative.")

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> AuditConfig:
        allowed = {item.name for item in fields(cls)}
        unknown = set(data).difference(allowed)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path | None) -> AuditConfig:
        if path is None:
            return cls()
        config_path = Path(path)
        if config_path.suffix.lower() == ".json":
            data = json.loads(config_path.read_text(encoding="utf-8"))
        elif config_path.suffix.lower() in (".toml", ".tml"):
            parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
            data = parsed.get("embodiedlint", parsed)
        else:
            raise ValueError("Configuration must be JSON or TOML.")
        if not isinstance(data, dict):
            raise ValueError("Configuration root must be an object/table.")
        return cls.from_mapping(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
