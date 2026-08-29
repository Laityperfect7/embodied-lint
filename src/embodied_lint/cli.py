"""EmbodiedLint command-line interface."""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence

import numpy as np

from embodied_lint import __version__
from embodied_lint.config import AuditConfig
from embodied_lint.contract import EpisodeContract
from embodied_lint.demo import make_demo_episode, save_npz
from embodied_lint.engine import Auditor, compare_episodes
from embodied_lint.loader import EpisodeLoadError, discover_episodes, load_episode
from embodied_lint.model import AuditReport, Severity
from embodied_lint.reporters import (
    html_report,
    json_report,
    sarif_report,
    terminal_report,
    write_text,
)
from embodied_lint.rules import rule_catalog


def _emit(report: AuditReport, args: argparse.Namespace) -> None:
    print(terminal_report(report, color=not args.no_color))
    if getattr(args, "html", None):
        write_text(args.html, html_report(report))
    if getattr(args, "json", None):
        write_text(args.json, json_report(report))
    if getattr(args, "sarif", None):
        write_text(args.sarif, sarif_report(report))


def _should_fail(report: AuditReport, threshold: str) -> bool:
    if threshold == "none":
        return False
    target = Severity.parse(threshold)
    return any(issue.severity >= target for issue in report.issues)


def _scan(args: argparse.Namespace) -> int:
    config = AuditConfig.load(args.config)
    contract = EpisodeContract.load(args.contract) if args.contract else None
    paths = discover_episodes(args.path)
    reports = [Auditor(config).audit(load_episode(path), contract) for path in paths]
    for index, report in enumerate(reports):
        if index:
            print()
        _emit(report, args)
    return 2 if any(_should_fail(report, args.fail_on) for report in reports) else 0


def _lock(args: argparse.Namespace) -> int:
    episode = load_episode(args.path)
    contract = EpisodeContract.lock(episode, name=args.name)
    contract.save(args.output)
    print(f"Locked {contract.name!r} to {args.output}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    report = compare_episodes(
        load_episode(args.baseline),
        load_episode(args.candidate),
        AuditConfig.load(args.config),
    )
    _emit(report, args)
    return 2 if _should_fail(report, args.fail_on) else 0


def _demo(args: argparse.Namespace) -> int:
    episode = make_demo_episode(corrupted=not args.clean)
    report = Auditor().audit(episode)
    if args.episode:
        save_npz(episode, args.episode)
    _emit(report, args)
    return 0


def _rules(_: argparse.Namespace) -> int:
    for code, description in rule_catalog():
        print(f"{code}  {description}")
    return 0


def _doctor(_: argparse.Namespace) -> int:
    print(
        json.dumps(
            {
                "embodiedlint": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "privacy": "local-only; NPZ pickle loading disabled",
            },
            indent=2,
        )
    )
    return 0


def _report_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--html", help="Write a self-contained HTML report.")
    parser.add_argument("--json", help="Write a stable JSON report.")
    parser.add_argument("--sarif", help="Write SARIF 2.1 for CI/code scanning.")
    parser.add_argument("--no-color", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodiedlint",
        description="Preflight checks for robot episodes before they become model failures.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Audit one NPZ episode or a directory of episodes.")
    scan.add_argument("path")
    scan.add_argument("--contract", help="Check against a locked training contract.")
    scan.add_argument("--config", help="JSON or TOML threshold configuration.")
    scan.add_argument("--fail-on", choices=("none", "warning", "error"), default="error")
    _report_args(scan)
    scan.set_defaults(handler=_scan)

    lock = subparsers.add_parser("lock", help="Lock a trusted episode into a versioned contract.")
    lock.add_argument("path")
    lock.add_argument("--output", "-o", default="embodied.contract.json")
    lock.add_argument("--name", default="robot-data-contract")
    lock.set_defaults(handler=_lock)

    compare = subparsers.add_parser(
        "compare", help="Compare trusted training data with validation/deploy data."
    )
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--config")
    compare.add_argument("--fail-on", choices=("none", "warning", "error"), default="error")
    _report_args(compare)
    compare.set_defaults(handler=_compare)

    demo = subparsers.add_parser("demo", help="Run a hardware-free corrupted episode audit.")
    demo.add_argument("--clean", action="store_true")
    demo.add_argument("--episode", help="Optionally save the generated NPZ fixture.")
    _report_args(demo)
    demo.set_defaults(handler=_demo)

    rules = subparsers.add_parser("rules", help="List built-in deterministic rule families.")
    rules.set_defaults(handler=_rules)
    doctor = subparsers.add_parser("doctor", help="Inspect the local runtime and privacy mode.")
    doctor.set_defaults(handler=_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (EpisodeLoadError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(1, f"embodiedlint: error: {exc}\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
