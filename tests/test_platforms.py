from __future__ import annotations

import pytest

from ats_score.platforms import get_platform_scorer, list_platforms
from ats_score.platforms.greenhouse import GreenhouseScorer
from ats_score.platforms.taleo import TaleoScorer
from ats_score.platforms.workday import WorkdayScorer
from ats_score.schemas import Platform


class TestRegistry:
    def test_list_platforms(self):
        """All three platforms should be registered."""
        platforms = list_platforms()
        assert Platform.TALEO_LEGACY in platforms
        assert Platform.WORKDAY_SEMANTIC in platforms
        assert Platform.GREENHOUSE_SCORECARD in platforms
        assert len(platforms) == 3

    @pytest.mark.parametrize(
        ("platform", "expected_type"),
        [
            (Platform.TALEO_LEGACY, TaleoScorer),
            (Platform.WORKDAY_SEMANTIC, WorkdayScorer),
            (Platform.GREENHOUSE_SCORECARD, GreenhouseScorer),
        ],
    )
    def test_get_platform_scorer(self, platform, expected_type):
        scorer = get_platform_scorer(platform)
        assert isinstance(scorer, expected_type)
        assert scorer.platform == platform

    def test_get_platform_scorer_unknown(self):
        """Unknown platform raises helpful KeyError."""
        with pytest.raises(KeyError) as exc_info:
            get_platform_scorer("nonexistent")  # type: ignore[arg-type]
        msg = str(exc_info.value)
        assert "taleo_legacy" in msg or "workday_semantic" in msg or "greenhouse_scorecard" in msg

    def test_registry_returns_different_instances(self):
        """Each call to get_platform_scorer returns a new instance."""
        s1 = get_platform_scorer(Platform.TALEO_LEGACY)
        s2 = get_platform_scorer(Platform.TALEO_LEGACY)
        assert s1 is not s2

    def test_get_platform_scorer_with_overrides(self):
        """Overrides can customize scorer config at construction time."""
        scorer = get_platform_scorer(
            Platform.TALEO_LEGACY,
            scorer_version="2.0.0",
            weights={"required": 0.8, "preferred": 0.1, "bm25_chunk": 0.1},
        )
        assert scorer.config.scorer_version == "2.0.0"
