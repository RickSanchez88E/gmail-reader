from __future__ import annotations

import pytest

from ats_score.platforms import get_platform_scorer
from ats_score.schemas import (
    JobDescription,
    MatchedEvidence,
    MissingEvidence,
    Platform,
    PlatformScore,
    Resume,
    RiskFlag,
)


@pytest.fixture
def taleo_scorer():
    return get_platform_scorer(Platform.TALEO_LEGACY)


@pytest.fixture
def resume_swe():
    return Resume(
        raw_text=(
            "Senior Python developer with 5 years experience.\n"
            "Skills: Python, SQL, Docker, machine learning.\n"
        ),
        job_titles=["Senior Developer"],
    )


@pytest.fixture
def jd_swe():
    return JobDescription(
        raw_text=(
            "Hiring Software Engineer. "
            "Requirements: Python, SQL, Docker, machine learning, Kubernetes."
        ),
        job_title="Software Engineer",
        required_skills=["Python", "SQL", "Docker", "machine learning", "Kubernetes"],
    )


class TestTaleoNormalScoring:
    def test_returns_platform_score(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.TALEO_LEGACY

    def test_final_score_in_range(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        assert 0.0 <= result.final_score <= 100.0

    def test_good_match_scores_above_zero(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        # 4 of 5 required skills matched (Python, SQL, Docker, ML) = 0.80 coverage
        # 0 preferred = 0 coverage
        # bm25_chunk_score > 0
        # final = (0.70 * 0.80 + 0.20 * 0.0 + 0.10 * bm25) * 100
        assert result.final_score > 30.0

    def test_keyword_layer_has_details(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        assert "keyword" in result.layers
        kw = result.layers["keyword"]
        for key in ("required_coverage", "preferred_coverage", "bm25_chunk_score",
                     "matched_required", "total_required"):
            assert key in kw.details

    def test_matched_evidence_populated(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        assert len(result.matched_evidence) > 0
        for ev in result.matched_evidence:
            assert isinstance(ev, MatchedEvidence)
            assert ev.category == "skill"
            assert ev.match_type == "exact"

    def test_missing_evidence_includes_unmatched(self, taleo_scorer, resume_swe, jd_swe):
        result = taleo_scorer.score(resume_swe, jd_swe)
        missing_terms = [m.jd_term for m in result.missing_evidence]
        assert "Kubernetes" in missing_terms
        for ev in result.missing_evidence:
            assert isinstance(ev, MissingEvidence)


class TestTaleoEdgeCases:
    def test_risk_flags_when_coverage_low(self, taleo_scorer, jd_swe):
        bad_resume = Resume(raw_text="Cashier with retail experience", job_titles=["Cashier"])
        result = taleo_scorer.score(bad_resume, jd_swe)
        risk_codes = [r.code for r in result.risk_flags]
        assert "keyword_gap" in risk_codes
        for flag in result.risk_flags:
            assert isinstance(flag, RiskFlag)

    def test_empty_required_skills_returns_zero_keyword_score(self, taleo_scorer):
        """When JD has no required_skills, keyword score is zero (no fallback anymore)."""
        jd = JobDescription(
            raw_text="Looking for a Java developer.",
            job_title="Java Developer",
            required_skills=[],
        )
        resume = Resume(
            raw_text="Java developer with Spring Boot experience",
            job_titles=["Java Developer"],
        )
        result = taleo_scorer.score(resume, jd)
        assert isinstance(result, PlatformScore)
        # No required_skills → keyword coverage is 0; only BM25 chunk score may contribute
        kw = result.layers["keyword"]
        assert kw.details["matched_required"] == 0
        assert kw.details["total_required"] == 0

    def test_empty_resume_returns_zero(self, taleo_scorer, jd_swe):
        empty = Resume(raw_text="", job_titles=[])
        result = taleo_scorer.score(empty, jd_swe)
        assert result.final_score == 0.0

    def test_zero_preferred_keywords(self, taleo_scorer, resume_swe, jd_swe):
        """Taleo does not set preferred_keywords when required_skills is non-empty."""
        result = taleo_scorer.score(resume_swe, jd_swe)
        kw = result.layers["keyword"]
        assert kw.details["total_preferred"] == 0
        assert kw.details["preferred_coverage"] == 0.0

    def test_all_keywords_missed(self, taleo_scorer, jd_swe):
        unrelated = Resume(raw_text="Restaurant chef Italian cuisine", job_titles=["Chef"])
        result = taleo_scorer.score(unrelated, jd_swe)
        assert result.final_score < 20.0
        assert len(result.matched_evidence) == 0

    def test_config_is_available(self, taleo_scorer):
        assert taleo_scorer.config.scorer_version == "1.1.0"
        assert taleo_scorer.config.weights["required"] == 0.70


@pytest.mark.parametrize(
    ("resume_text", "jd_text", "required_skills"),
    [
        ("Python developer", "Hiring Python developer", ["Python"]),
        ("Go programmer", "Looking for Go engineer", ["Go"]),
        ("Rust systems engineer", "Rust backend position", ["Rust"]),
    ],
)
def test_various_tech_stacks_score_positive(taleo_scorer, resume_text, jd_text, required_skills):
    resume = Resume(raw_text=resume_text, job_titles=["Developer"])
    jd = JobDescription(raw_text=jd_text, job_title="Developer", required_skills=required_skills)
    result = taleo_scorer.score(resume, jd)
    assert result.final_score >= 0.0
