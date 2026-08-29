import json
from pathlib import Path

import numpy as np
import pytest

from embodied_lint.config import AuditConfig
from embodied_lint.model import AuditReport, Episode, Issue, Severity


def episode() -> Episode:
    return Episode(
        source="memory://episode",
        timestamps=np.arange(10, dtype=np.float64) / 10,
        actions=np.zeros((10, 3), dtype=np.float32),
        observations={
            "observation.state": np.zeros((10, 4), dtype=np.float32),
            "observation.images.front": np.zeros((10, 8, 12, 3), dtype=np.uint8),
        },
        tasks=("pick up the cube",),
    )


def test_severity_parse_and_label() -> None:
    assert Severity.parse("warning") == Severity.WARNING
    assert Severity.ERROR.label == "error"
    with pytest.raises(ValueError, match="Unknown severity"):
        Severity.parse("fatal")


def test_issue_validation_and_serialization() -> None:
    issue = Issue(
        "EL123",
        Severity.WARNING,
        "Title",
        "Message",
        "Fix it.",
        signal="action",
        frames=(1, 2),
        evidence={"count": 2},
    )
    assert issue.to_dict()["frames"] == [1, 2]
    with pytest.raises(TypeError):
        issue.evidence["bad"] = 1  # type: ignore[index]
    with pytest.raises(ValueError, match="EL"):
        Issue("BAD", Severity.ERROR, "x", "x", "x")


def test_episode_properties_and_fingerprint() -> None:
    item = episode()
    assert item.frame_count == 10
    assert item.action_dim == 3
    assert item.duration_s == 0.9
    assert item.sample_rate_hz == pytest.approx(10)
    assert item.image_keys == ("observation.images.front",)
    assert item.fingerprint() == item.fingerprint()
    changed = Episode(
        item.source,
        item.timestamps,
        np.ones_like(item.actions),
        item.observations,
        item.tasks,
    )
    assert changed.fingerprint() != item.fingerprint()


def test_episode_handles_short_or_invalid_layout() -> None:
    short = Episode("short", np.asarray([0.0]), np.asarray([1.0]))
    assert short.duration_s == 0
    assert short.sample_rate_hz is None
    assert short.action_dim == 0


def test_report_summary() -> None:
    issue = Issue("EL100", Severity.ERROR, "x", "x", "x")
    report = AuditReport("source", "abc", 85, "B", (issue,), {"frames": 1})
    assert report.errors == 1
    assert report.warnings == 0
    assert not report.passed
    assert report.to_dict()["summary"] == {"errors": 1, "warnings": 0}


def test_config_validation_and_loading(tmp_path: Path) -> None:
    json_path = tmp_path / "config.json"
    json_path.write_text(json.dumps({"min_frames": 12}), encoding="utf-8")
    assert AuditConfig.load(json_path).min_frames == 12
    toml_path = tmp_path / "config.toml"
    toml_path.write_text("[embodiedlint]\nmax_gap_factor = 4.0\n", encoding="utf-8")
    assert AuditConfig.load(toml_path).max_gap_factor == 4
    assert AuditConfig.load(None).min_frames == 8
    with pytest.raises(ValueError, match="Unknown"):
        AuditConfig.from_mapping({"not_a_setting": 1})
    with pytest.raises(ValueError, match="Frame-count"):
        AuditConfig(min_frames=0)
    with pytest.raises(ValueError, match="Ratio"):
        AuditConfig(max_jitter_ratio=-1)
    with pytest.raises(ValueError, match="JSON or TOML"):
        AuditConfig.load(tmp_path / "config.yaml")
