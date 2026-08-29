"""EmbodiedLint public API."""

from embodied_lint.config import AuditConfig
from embodied_lint.contract import EpisodeContract, SignalContract
from embodied_lint.engine import Auditor, compare_episodes
from embodied_lint.loader import EpisodeLoadError, discover_episodes, load_episode
from embodied_lint.model import AuditReport, Episode, Issue, Severity

__version__ = "0.1.0"

__all__ = [
    "AuditConfig",
    "AuditReport",
    "Auditor",
    "Episode",
    "EpisodeContract",
    "EpisodeLoadError",
    "Issue",
    "Severity",
    "SignalContract",
    "compare_episodes",
    "discover_episodes",
    "load_episode",
]
