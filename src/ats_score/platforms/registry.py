from __future__ import annotations

from ats_score.schemas import Platform
from ats_score.platforms.base import PlatformScorer

_REGISTRY: dict[Platform, type[PlatformScorer]] = {}


def register(platform: Platform, scorer_cls: type[PlatformScorer]) -> None:
    """Register a scorer class for a platform. Called at module import time by each scorer."""
    _REGISTRY[platform] = scorer_cls


def get_platform_scorer(platform: Platform, **overrides) -> PlatformScorer:
    """Instantiate and return a scorer for the given platform.

    Raises KeyError with helpful message if platform not registered.
    **overrides are passed to the scorer constructor (for config overrides).
    """
    if platform not in _REGISTRY:
        available = [p.value for p in _REGISTRY]
        raise KeyError(
            f"Platform {platform!r} not registered. Available: {available}"
        )
    return _REGISTRY[platform](**overrides)


def list_platforms() -> list[Platform]:
    """Return list of all registered platforms."""
    return list(_REGISTRY.keys())
