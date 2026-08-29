import json
from pathlib import Path

import pytest

from embodied_lint.cli import main
from embodied_lint.demo import make_demo_episode, save_npz
from embodied_lint.engine import Auditor
from embodied_lint.reporters import html_report, json_report, sarif_report, terminal_report


def test_reporters_are_self_contained_and_escaped() -> None:
    report = Auditor().audit(make_demo_episode(corrupted=True))
    terminal = terminal_report(report, color=False)
    assert "PREFLIGHT" not in terminal
    assert "EL203" in terminal
    payload = json.loads(json_report(report))
    assert payload["schema_version"] == 1
    sarif = json.loads(sarif_report(report))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "EmbodiedLint"
    page = html_report(report)
    assert "<!doctype html>" in page
    assert "PREFLIGHT FAILED" in page
    assert "https://" not in page


def test_cli_doctor_rules_and_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["privacy"].startswith("local-only")
    assert main(["rules"]) == 0
    assert "EL100" in capsys.readouterr().out
    html = tmp_path / "report.html"
    data = tmp_path / "demo.npz"
    assert main(["demo", "--no-color", "--html", str(html), "--episode", str(data)]) == 0
    assert html.is_file() and data.is_file()


def test_cli_scan_lock_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean = tmp_path / "clean.npz"
    bad = tmp_path / "bad.npz"
    save_npz(make_demo_episode(corrupted=False), str(clean))
    save_npz(make_demo_episode(corrupted=True), str(bad))
    contract = tmp_path / "contract.json"
    assert main(["lock", str(clean), "-o", str(contract), "--name", "demo-contract"]) == 0
    capsys.readouterr()
    result = main(
        [
            "scan",
            str(bad),
            "--contract",
            str(contract),
            "--no-color",
            "--fail-on",
            "error",
        ]
    )
    assert result == 2
    assert "EL203" in capsys.readouterr().out
    assert main(["compare", str(clean), str(bad), "--no-color", "--fail-on", "none"]) == 0


def test_cli_reports_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["scan", str(tmp_path / "missing.npz")])
    assert caught.value.code == 1
    assert "does not exist" in capsys.readouterr().err


def test_scan_directory_and_warning_threshold(tmp_path: Path) -> None:
    first = tmp_path / "a.npz"
    second = tmp_path / "b.npz"
    save_npz(make_demo_episode(corrupted=False), str(first))
    save_npz(make_demo_episode(corrupted=False), str(second))
    assert main(["scan", str(tmp_path), "--no-color", "--fail-on", "warning"]) == 2


def test_save_npz_rejects_too_short_demo() -> None:
    with pytest.raises(ValueError, match="20"):
        make_demo_episode(frames=10)
