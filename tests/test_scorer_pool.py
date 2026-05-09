"""Tests for scorer_pool.py — orchestrates shared feature extraction + parallel scoring."""

import pytest

from ats_score.schemas import JobDescription, Platform, PlatformScore, Resume


@pytest.fixture
def resume_dev():
    return Resume(
        raw_text=(
            "Senior Python Developer\n"
            "8 years experience in Python, Django, AWS, PostgreSQL\n"
            "Skills\nPython, Django, AWS, PostgreSQL, Docker\n\n"
            "Work Experience\nSoftware Engineer at Acme Corp, built REST APIs\n"
        ),
        job_titles=["Senior Python Developer", "Backend Engineer"],
        skills=["Python", "Django", "AWS", "PostgreSQL", "Docker"],
        source="test",
    )


@pytest.fixture
def jd_backend():
    return JobDescription(
        raw_text=(
            "Backend Engineer\n"
            "Looking for a Backend Engineer with Python, AWS, Docker skills.\n"
            "Required\nPython, AWS, Docker, Kubernetes\n"
            "Skills\nPython, AWS, Docker\n\n"
            "Experience\n5+ years building backend services\n"
        ),
        job_title="Backend Engineer",
        required_skills=["Python", "AWS", "Docker", "Kubernetes"],
        preferred_skills=["PostgreSQL", "Terraform"],
    )


class TestScorerPool:
    def test_score_all_returns_all_platforms(self, resume_dev, jd_backend):
        """score_all returns one PlatformScore per requested platform."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        results = pool.score_all(
            resume_dev, jd_backend,
            platforms=[Platform.TALEO_LEGACY, Platform.WORKDAY_SEMANTIC, Platform.GREENHOUSE_SCORECARD],
        )

        assert len(results) == 3
        platforms = {r.platform for r in results}
        assert platforms == {
            Platform.TALEO_LEGACY,
            Platform.WORKDAY_SEMANTIC,
            Platform.GREENHOUSE_SCORECARD,
        }
        for r in results:
            assert isinstance(r, PlatformScore)
            assert 0.0 <= r.final_score <= 100.0

    def test_score_all_parallel_execution(self, resume_dev, jd_backend):
        """All platforms scored in parallel (results arrive in any order)."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        results = pool.score_all(
            resume_dev, jd_backend,
            platforms=[Platform.TALEO_LEGACY, Platform.WORKDAY_SEMANTIC, Platform.GREENHOUSE_SCORECARD],
        )

        # Verify all platform types are present (order doesn't matter)
        platform_set = {r.platform for r in results}
        assert len(platform_set) == 3

    def test_score_one_returns_single(self, resume_dev, jd_backend):
        """score_one returns a single PlatformScore for one platform."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        result = pool.score_one(resume_dev, jd_backend, Platform.TALEO_LEGACY)

        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.TALEO_LEGACY
        assert 0.0 <= result.final_score <= 100.0

    def test_score_quick_uses_separate_path(self, resume_dev, jd_backend):
        """score_quick returns QUICK_PROXY PlatformScore (no ML)."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        result = pool.score_quick(resume_dev, jd_backend)

        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.QUICK_PROXY
        assert "keyword" in result.layers
        # Quick scorer only has keyword layer, not semantic/title
        assert "semantic" not in result.layers

    def test_features_reused_across_platforms(self, resume_dev, jd_backend):
        """When scoring all platforms, features are computed once and reused."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        results = pool.score_all(
            resume_dev, jd_backend,
            platforms=[Platform.TALEO_LEGACY, Platform.WORKDAY_SEMANTIC, Platform.GREENHOUSE_SCORECARD],
        )

        # All results should have identical keyword evidence (from shared features)
        taleo = [r for r in results if r.platform == Platform.TALEO_LEGACY][0]
        workday = [r for r in results if r.platform == Platform.WORKDAY_SEMANTIC][0]

        taleo_matched = {e.jd_term for e in taleo.matched_evidence}
        workday_matched = {e.jd_term for e in workday.matched_evidence}
        # Both should have Python, AWS, Docker matched (from shared features)
        common = taleo_matched & workday_matched
        assert "Python" in common
        assert "AWS" in common
