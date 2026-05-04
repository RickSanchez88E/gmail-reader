from __future__ import annotations

import dataclasses
import hashlib
import json
from abc import ABC, abstractmethod

from ats_score.schemas import JobDescription, Platform, PlatformScore, Resume, ScorerConfig


class PlatformScorer(ABC):
    """Abstract base class for all platform-specific ATS scorers."""

    config: ScorerConfig  # class attribute set by each concrete scorer

    @property
    @abstractmethod
    def platform(self) -> Platform:
        ...

    @abstractmethod
    def score(self, resume: Resume, jd: JobDescription) -> PlatformScore:
        ...

    def score_batch(
        self,
        resumes: list[Resume],
        jd: JobDescription,
    ) -> list[PlatformScore]:
        """Default: sequential. Workday/Greenhouse may override for batched embedding."""
        return [self.score(resume, jd) for resume in resumes]


def weighted_average_available(
    layers: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Fuse only available layers, renormalizing weights.

    Returns 0.0 if no layers have data. Callers MUST add a risk_flag
    "insufficient_data" when this returns 0.0.
    """
    active = {k: v for k, v in weights.items() if k in layers}
    total_w = sum(active.values())
    if total_w == 0:
        return 0.0
    return sum(layers[k] * active[k] for k in active) / total_w


def compute_config_hash(config: ScorerConfig) -> str:
    """SHA-256 of canonical JSON representation of config, truncated to 16 hex chars.

    Uses dataclasses.asdict() for serialization.
    Canonical form: sorted keys, no whitespace.
    """
    config_dict = dataclasses.asdict(config)
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
