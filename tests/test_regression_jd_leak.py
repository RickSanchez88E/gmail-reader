"""Regression: JD data must NOT leak into AtsResume fields.

Constructing AtsResume with JD job_titles or skills inflates
title_similarity and skills_jaccard, producing untrustworthy full scores.
"""

import pytest

from ats_score.schemas import JobDescription, Platform, Resume


@pytest.fixture
def resume_unrelated():
    """Restaurant manager — completely unrelated to software engineering."""
    return Resume(
        raw_text=(
            "Restaurant Manager\n"
            "10 years experience in Italian cuisine, kitchen management, staff training\n"
            "Skills: Menu planning, food safety, vendor negotiation, team leadership\n"
        ),
        job_titles=["Restaurant Manager"],
        skills=["Menu Planning", "Food Safety", "Vendor Negotiation", "Team Leadership"],
        source="test",
    )


@pytest.fixture
def jd_backend():
    """Backend Engineer JD with specific title and skills."""
    return JobDescription(
        raw_text=(
            "Backend Engineer\n"
            "Looking for a Backend Engineer with Python, AWS, Docker skills.\n"
            "Required: 5+ years Python, AWS or GCP, Docker, PostgreSQL."
        ),
        job_title="Backend Engineer",
        required_skills=["Python", "AWS", "Docker", "PostgreSQL", "Kubernetes"],
        preferred_skills=["Terraform", "GraphQL"],
    )


class TestJDDataNeverLeaksIntoResume:
    """When scoring, JD title/skills must never contaminate resume fields."""

    def test_pairwise_features_not_inflated_by_jd_leak(self, resume_unrelated, jd_backend):
        """Full scoring of unrelated resume must NOT produce inflated scores.

        If JD data leaks into AtsResume.job_titles or AtsResume.skills,
        title_similarity and skills_jaccard will be near 1.0.
        """
        from ats_score.pairwise_features import FullFeatureExtractor

        extractor = FullFeatureExtractor()
        features = extractor.extract(resume_unrelated, jd_backend)

        # Skills Jaccard: restaurant skills vs engineering skills = 0 overlap
        assert features.skills_jaccard == 0.0, (
            f"skills_jaccard={features.skills_jaccard} — "
            "JD skills leaked into resume skills"
        )

        # Title similarity: "Restaurant Manager" vs "Backend Engineer" should be low
        assert features.title_similarity < 0.5, (
            f"title_similarity={features.title_similarity} — "
            "JD title leaked into resume job_titles"
        )

        # Keyword overlap: "Menu Planning" doesn't contain "Python"
        assert features.keyword_overlap_required == 0.0, (
            f"keyword_overlap_required={features.keyword_overlap_required} — "
            "JD keywords should not match restaurant resume"
        )

    def test_full_score_not_inflated(self, resume_unrelated, jd_backend):
        """Full multi-platform scoring must produce low scores for unrelated resume."""
        from ats_score.scorer_pool import ScorerPool

        pool = ScorerPool()
        results = pool.score_all(
            resume_unrelated, jd_backend,
            platforms=[
                Platform.TALEO_LEGACY,
                Platform.WORKDAY_SEMANTIC,
                Platform.GREENHOUSE_SCORECARD,
            ],
        )

        for r in results:
            # Taleo: keyword overlap is 0, but BM25 chunk score has a small baseline
            if r.platform == Platform.TALEO_LEGACY:
                assert r.final_score < 10.0, (
                    f"Taleo score={r.final_score} for unrelated resume — "
                    "inflated beyond BM25 baseline"
                )

            # Workday: title + semantic + skills
            if r.platform == Platform.WORKDAY_SEMANTIC:
                # BGE semantic baseline gives ~0.57 for any professional text,
                # so 60 is acceptable when only semantic fires.
                # The critical check: no inflated skills or title layers.
                assert r.final_score < 60.0, (
                    f"Workday score={r.final_score} for unrelated resume — "
                    f"layers={list(r.layers.keys())} — inflated"
                )
                # Skills layer must not be present or must not be 1.0
                if "skills" in r.layers:
                    assert r.layers["skills"].score < 0.2, (
                        f"Workday skills layer={r.layers['skills'].score} — inflated by JD leak"
                    )
                # Title layer must not be present or must not be 0.9+
                if "title" in r.layers:
                    assert r.layers["title"].score < 0.2, (
                        f"Workday title layer={r.layers['title'].score} — inflated by JD leak"
                    )

            # Greenhouse: semantic + title + sections
            if r.platform == Platform.GREENHOUSE_SCORECARD:
                assert r.final_score < 60.0, (
                    f"Greenhouse score={r.final_score} for unrelated resume — inflated"
                )

    def test_quick_score_returns_zero(self, resume_unrelated, jd_backend):
        """Quick scorer (keyword-only) should be 0 for totally unrelated resume."""
        from ats_score.quick_scorer import QuickScorer

        scorer = QuickScorer()
        result = scorer.score(resume_unrelated, jd_backend)

        assert result.final_score == 0.0, (
            f"Quick score={result.final_score} — keyword-only on unrelated resume should be 0"
        )
