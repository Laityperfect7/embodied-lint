"""Audit and train/deploy comparison engines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from embodied_lint.config import AuditConfig
from embodied_lint.contract import EpisodeContract
from embodied_lint.model import AuditReport, Episode, Issue, Severity
from embodied_lint.rules import DEFAULT_RULES, Rule


def _score(issues: Sequence[Issue]) -> tuple[int, str]:
    penalties = {Severity.ERROR: 15, Severity.WARNING: 5, Severity.INFO: 1}
    score = max(0, 100 - sum(penalties[issue.severity] for issue in issues))
    grade = (
        "A"
        if score >= 90
        else "B"
        if score >= 80
        else "C"
        if score >= 70
        else "D"
        if score >= 60
        else "F"
    )
    return score, grade


class Auditor:
    def __init__(
        self,
        config: AuditConfig | None = None,
        rules: Sequence[Rule] = DEFAULT_RULES,
    ) -> None:
        self.config = config or AuditConfig()
        self.rules = tuple(rules)

    def audit(self, episode: Episode, contract: EpisodeContract | None = None) -> AuditReport:
        issues: list[Issue] = []
        for rule in self.rules:
            issues.extend(rule.check(episode, self.config))
        if contract is not None:
            issues.extend(contract.check(episode, self.config))
        issues.sort(key=lambda item: (-int(item.severity), item.code, item.signal or ""))
        score, grade = _score(issues)
        action_norm = (
            np.linalg.norm(episode.actions.astype(np.float64), axis=1)
            if episode.actions.ndim == 2 and np.issubdtype(episode.actions.dtype, np.number)
            else np.asarray([], dtype=np.float64)
        )
        metrics = {
            "frames": episode.frame_count,
            "duration_s": round(episode.duration_s, 6),
            "sample_rate_hz": (
                round(episode.sample_rate_hz, 6) if episode.sample_rate_hz is not None else None
            ),
            "action_dim": episode.action_dim,
            "observations": len(episode.observations),
            "image_streams": len(episode.image_keys),
            "errors": sum(issue.severity == Severity.ERROR for issue in issues),
            "warnings": sum(issue.severity == Severity.WARNING for issue in issues),
        }
        traces = {
            "action_norm": tuple(float(value) for value in action_norm if np.isfinite(value)),
        }
        return AuditReport(
            source=episode.source,
            fingerprint=episode.fingerprint(),
            score=score,
            grade=grade,
            issues=tuple(issues),
            metrics=metrics,
            traces=traces,
            contract_name=contract.name if contract is not None else None,
        )


def compare_episodes(
    baseline: Episode,
    candidate: Episode,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Compare trusted training data with validation or deployment data."""
    audit_config = config or AuditConfig()
    contract = EpisodeContract.lock(baseline, name="inferred-baseline")
    issues = contract.check(candidate, audit_config)
    if baseline.fingerprint() == candidate.fingerprint():
        issues.append(
            Issue(
                "EL801",
                Severity.ERROR,
                "Exact episode leakage detected",
                "Baseline and candidate fingerprints are identical.",
                "Keep source episodes and derived clips in exactly one data split.",
                evidence={"fingerprint": baseline.fingerprint()},
            )
        )
    if (
        baseline.actions.ndim == candidate.actions.ndim == 2
        and baseline.action_dim == candidate.action_dim
    ):
        base = baseline.actions.astype(np.float64)
        other = candidate.actions.astype(np.float64)
        base_mean = np.nanmean(base, axis=0)
        other_mean = np.nanmean(other, axis=0)
        base_std = np.nanstd(base, axis=0)
        other_std = np.nanstd(other, axis=0)
        safe_std = np.where(base_std > 1e-9, base_std, np.nan)
        mean_shift = np.abs(other_mean - base_mean) / safe_std
        shifted = np.flatnonzero(mean_shift > audit_config.distribution_shift_z)
        if shifted.size:
            issues.append(
                Issue(
                    "EL802",
                    Severity.WARNING,
                    "Action distribution shifted across splits",
                    f"Channels {shifted.tolist()} exceed the standardized mean-shift limit.",
                    "Verify units, normalization scope, operators, robots, and split strategy.",
                    signal="action",
                    evidence={"channels": shifted.tolist()},
                )
            )
        ratio = np.divide(
            other_std,
            base_std,
            out=np.full_like(other_std, np.inf),
            where=base_std > 1e-9,
        )
        changed = np.flatnonzero(
            (ratio > audit_config.std_ratio_limit) | (ratio < 1 / audit_config.std_ratio_limit)
        )
        if changed.size:
            issues.append(
                Issue(
                    "EL803",
                    Severity.WARNING,
                    "Action variance changed across splits",
                    f"Channels {changed.tolist()} exceed the variance-ratio limit.",
                    "Check split representativeness and normalization statistics provenance.",
                    signal="action",
                    evidence={"channels": changed.tolist()},
                )
            )
    issues.sort(key=lambda item: (-int(item.severity), item.code))
    score, grade = _score(issues)
    return AuditReport(
        source=f"{baseline.source} -> {candidate.source}",
        fingerprint=f"{baseline.fingerprint()}:{candidate.fingerprint()}",
        score=score,
        grade=grade,
        issues=tuple(issues),
        metrics={
            "baseline_frames": baseline.frame_count,
            "candidate_frames": candidate.frame_count,
            "errors": sum(issue.severity == Severity.ERROR for issue in issues),
            "warnings": sum(issue.severity == Severity.WARNING for issue in issues),
        },
        contract_name=contract.name,
    )
