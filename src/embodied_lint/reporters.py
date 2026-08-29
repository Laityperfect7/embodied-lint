"""Terminal, JSON, SARIF, and self-contained HTML reporters."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from embodied_lint.model import AuditReport, Issue, Severity


def terminal_report(report: AuditReport, color: bool = True) -> str:
    colors = {
        Severity.ERROR: "\033[31m",
        Severity.WARNING: "\033[33m",
        Severity.INFO: "\033[36m",
    }
    reset = "\033[0m"
    lines = [
        f"EmbodiedLint  {report.grade} · {report.score}/100",
        f"Source        {report.source}",
        f"Result        {'PASS' if report.passed else 'FAIL'} "
        f"({report.errors} errors, {report.warnings} warnings)",
    ]
    if report.contract_name:
        lines.append(f"Contract      {report.contract_name}")
    lines.append("")
    if not report.issues:
        lines.append("PASS  No deterministic issues found.")
    for issue in report.issues:
        prefix = issue.severity.label.upper()
        if color:
            prefix = f"{colors[issue.severity]}{prefix}{reset}"
        signal = f" [{issue.signal}]" if issue.signal else ""
        lines.append(f"{prefix:<17} {issue.code}{signal}  {issue.title}")
        lines.append(f"                  {issue.message}")
        lines.append(f"                  Fix: {issue.recommendation}")
    return "\n".join(lines)


def json_report(report: AuditReport) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"


def sarif_report(report: AuditReport) -> str:
    rules: dict[str, Issue] = {}
    for issue in report.issues:
        rules.setdefault(issue.code, issue)
    level = {
        Severity.ERROR: "error",
        Severity.WARNING: "warning",
        Severity.INFO: "note",
    }
    payload: dict[str, Any] = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "EmbodiedLint",
                        "informationUri": "https://github.com/Laityperfect7/embodied-lint",
                        "rules": [
                            {
                                "id": code,
                                "name": issue.title,
                                "shortDescription": {"text": issue.title},
                                "help": {"text": issue.recommendation},
                            }
                            for code, issue in sorted(rules.items())
                        ],
                    }
                },
                "results": [
                    {
                        "ruleId": issue.code,
                        "level": level[issue.severity],
                        "message": {"text": f"{issue.message} Fix: {issue.recommendation}"},
                        "locations": [
                            {
                                "physicalLocation": {
                                    "artifactLocation": {"uri": report.source},
                                    **(
                                        {
                                            "region": {
                                                "startLine": issue.frames[0] + 1,
                                                "endLine": issue.frames[1] + 1,
                                            }
                                        }
                                        if issue.frames is not None
                                        else {}
                                    ),
                                }
                            }
                        ],
                        "properties": {"signal": issue.signal, "evidence": dict(issue.evidence)},
                    }
                    for issue in report.issues
                ],
            }
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _sparkline(values: tuple[float, ...], width: int = 760, height: int = 120) -> str:
    finite = [value for value in values if value == value and abs(value) != float("inf")]
    if len(finite) < 2:
        return '<div class="empty">No trace available</div>'
    low, high = min(finite), max(finite)
    span = max(high - low, 1e-9)
    points = []
    for index, value in enumerate(finite):
        x = index * width / max(len(finite) - 1, 1)
        y = height - ((value - low) / span) * (height - 12) - 6
        points.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Action norm trace">'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#65e6a9" '
        'stroke-width="3" vector-effect="non-scaling-stroke"/></svg>'
    )


def html_report(report: AuditReport) -> str:
    severity_class = {
        Severity.ERROR: "error",
        Severity.WARNING: "warning",
        Severity.INFO: "info",
    }
    issue_cards = []
    for issue in report.issues:
        frame_text = (
            f" · frames {issue.frames[0]}-{issue.frames[1]}" if issue.frames is not None else ""
        )
        signal_text = f" · {html.escape(issue.signal)}" if issue.signal else ""
        issue_cards.append(
            f"""<article class="issue {severity_class[issue.severity]}">
              <div class="issue-head"><span>{issue.severity.label.upper()}</span>
              <code>{issue.code}</code>{signal_text}{frame_text}</div>
              <h3>{html.escape(issue.title)}</h3>
              <p>{html.escape(issue.message)}</p>
              <p class="fix"><strong>Fix:</strong> {html.escape(issue.recommendation)}</p>
            </article>"""
        )
    if not issue_cards:
        issue_cards.append(
            '<article class="issue pass"><h3>No deterministic issues found.</h3></article>'
        )
    metric_cards = "".join(
        f'<div class="metric"><span>{html.escape(str(key).replace("_", " ").title())}</span>'
        f"<strong>{html.escape(str(value))}</strong></div>"
        for key, value in report.metrics.items()
    )
    trace = _sparkline(report.traces.get("action_norm", ()))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>EmbodiedLint · {html.escape(report.source)}</title>
<style>
:root{{--bg:#071019;--panel:#101c29;--muted:#8fa7b9;--text:#eef8ff;--green:#65e6a9;
--red:#ff6b78;--yellow:#ffd166;--blue:#62c8ff}}*{{box-sizing:border-box}}
body{{margin:0;background:radial-gradient(circle at 80% 0,#153443 0,transparent 34%),var(--bg);
color:var(--text);font:15px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}}main{{max-width:1040px;
margin:auto;padding:48px 24px 80px}}header{{display:flex;justify-content:space-between;gap:24px;
align-items:flex-end;margin-bottom:30px}}.brand{{color:var(--green);font-weight:800;letter-spacing:.08em}}
h1{{font-size:clamp(28px,5vw,52px);margin:8px 0 4px;line-height:1.05}}.source{{color:var(--muted);
word-break:break-all}}.grade{{width:140px;height:140px;border:2px solid var(--green);border-radius:28px;
display:grid;place-content:center;text-align:center;background:#65e6a90c}}.grade strong{{font-size:64px;line-height:.9}}
.grade span{{color:var(--muted)}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
gap:12px;margin:24px 0}}.metric,.trace,.issue{{background:color-mix(in srgb,var(--panel) 94%,white 6%);
border:1px solid #ffffff14;border-radius:16px;padding:18px}}.metric span{{display:block;color:var(--muted);
font-size:12px;text-transform:uppercase}}.metric strong{{font-size:25px}}h2{{margin:34px 0 12px}}
.trace svg{{width:100%;height:120px}}.issues{{display:grid;gap:12px}}.issue{{border-left:4px solid var(--blue)}}
.issue.error{{border-left-color:var(--red)}}.issue.warning{{border-left-color:var(--yellow)}}
.issue.pass{{border-left-color:var(--green)}}.issue-head{{font-size:12px;color:var(--muted);text-transform:uppercase}}
.issue-head span{{font-weight:800;margin-right:8px}}.error .issue-head span{{color:var(--red)}}
.warning .issue-head span{{color:var(--yellow)}}h3{{margin:8px 0 4px}}p{{margin:5px 0}}
.fix{{color:#c7d9e5}}footer{{color:var(--muted);margin-top:36px;font-size:12px}}
@media(max-width:640px){{header{{align-items:flex-start;flex-direction:column}}.grade{{width:100%;height:90px}}}}
</style></head><body><main><header><div><div class="brand">EMBODIEDLINT</div>
<h1>{"PASS" if report.passed else "PREFLIGHT FAILED"}</h1><div class="source">{html.escape(report.source)}</div></div>
<div class="grade"><strong>{report.grade}</strong><span>{report.score}/100</span></div></header>
<section class="metrics">{metric_cards}</section><h2>Action norm</h2><section class="trace">{trace}</section>
<h2>Findings</h2><section class="issues">{"".join(issue_cards)}</section>
<footer>Deterministic report · fingerprint {html.escape(report.fingerprint)} · EmbodiedLint v0.1<br>
Research preflight only. This report is not a robot safety certification.</footer></main></body></html>"""


def write_text(path: str | Path, content: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
