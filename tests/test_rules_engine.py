import numpy as np

from embodied_lint.demo import make_demo_episode
from embodied_lint.engine import Auditor, compare_episodes
from embodied_lint.model import Episode


def codes(episode: Episode) -> set[str]:
    return {issue.code for issue in Auditor().audit(episode).issues}


def test_corrupted_demo_exercises_high_value_rules() -> None:
    report = Auditor().audit(make_demo_episode(corrupted=True))
    assert not report.passed
    assert report.score < 60
    assert {"EL203", "EL401", "EL504", "EL601", "EL602", "EL702"}.issubset(
        {issue.code for issue in report.issues}
    )
    assert report.metrics["frames"] == 120
    assert len(report.traces["action_norm"]) == 119  # One NaN norm is excluded.


def test_clean_demo_has_no_errors() -> None:
    report = Auditor().audit(make_demo_episode(corrupted=False))
    assert report.passed
    assert report.errors == 0


def test_schema_timing_and_task_edge_cases() -> None:
    item = Episode(
        "bad",
        np.asarray([0.0, 0.1, 0.1, 0.05]),
        np.zeros((3,), dtype=np.float32),
        {
            "observation.state": np.zeros((2, 3), dtype=np.float32),
            "camera.front": np.zeros((4, 8, 8, 2), dtype=np.float32),
        },
        ("left", "left", "right", "right"),
    )
    result = codes(item)
    assert {"EL103", "EL105", "EL111", "EL112", "EL202", "EL703"}.issubset(result)


def test_missing_timestamp_and_image_dtype() -> None:
    item = Episode(
        "bad",
        np.arange(10, dtype=np.float64),
        np.zeros((10, 2), dtype=np.float32),
        {"observation.images.front": np.zeros((10, 4, 4, 3), dtype=np.float32)},
        metadata={"synthetic_timestamps": True},
    )
    assert {"EL101", "EL113", "EL701"}.issubset(codes(item))


def test_nonfinite_timestamp_short_circuits_timing_stats() -> None:
    item = Episode(
        "bad",
        np.asarray([0.0, np.nan, 0.2, 0.3]),
        np.zeros((4, 2), dtype=np.float32),
    )
    assert "EL201" in codes(item)


def test_action_stuck_saturation_and_bright_frames() -> None:
    actions = np.ones((20, 2), dtype=np.float32)
    images = np.full((20, 4, 4, 3), 255, dtype=np.uint8)
    item = Episode(
        "bad",
        np.arange(20, dtype=np.float64) / 10,
        actions,
        {"observation.images.front": images},
        ("task",),
    )
    result = codes(item)
    assert {"EL501", "EL502", "EL503", "EL601", "EL603", "EL702"}.issubset(result)


def test_compare_detects_exact_leakage() -> None:
    item = make_demo_episode(corrupted=False)
    report = compare_episodes(item, item)
    assert "EL801" in {issue.code for issue in report.issues}
    assert not report.passed


def test_compare_detects_action_shift_and_variance() -> None:
    base = Episode(
        "train",
        np.arange(30) / 10,
        np.stack([np.linspace(-1, 1, 30), np.linspace(-1, 1, 30)], axis=1).astype(np.float32),
        metadata={"action_type": "delta"},
    )
    candidate = Episode(
        "deploy",
        np.arange(30) / 10,
        np.stack([np.linspace(10, 20, 30), np.linspace(-0.01, 0.01, 30)], axis=1).astype(
            np.float32
        ),
        metadata={"action_type": "delta"},
    )
    result = {issue.code for issue in compare_episodes(base, candidate).issues}
    assert {"EL303", "EL802", "EL803"}.issubset(result)
