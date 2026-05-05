from __future__ import annotations

import pytest

from ats_score.platforms import get_platform_scorer
from ats_score.schemas import (
    JobDescription,
    Platform,
    PlatformScore,
    Resume,
    RiskFlag,
)


@pytest.fixture
def workday_scorer():
    return get_platform_scorer(Platform.WORKDAY_SEMANTIC)


@pytest.fixture
def resume_match():
    return Resume(
        raw_text="Machine learning engineer with deep learning experience.",
        skills=["machine learning", "deep learning", "python"],
        job_titles=["ML Engineer"],
    )


@pytest.fixture
def jd_match():
    return JobDescription(
        raw_text="Looking for an ML engineer with deep learning knowledge.",
        job_title="ML Engineer",
        required_skills=["machine learning", "deep learning", "python"],
    )


class TestWorkdayNormalScoring:
    def test_returns_platform_score(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.WORKDAY_SEMANTIC

    def test_final_score_in_range(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert 0.0 <= result.final_score <= 100.0

    def test_good_match_scores_above_zero(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert result.final_score > 20.0

    def test_semantic_layer_present(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert "semantic" in result.layers

    def test_skills_layer_present_when_skills_match(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert "skills" in result.layers

    def test_title_layer_present_when_titles_match(self, workday_scorer, resume_match, jd_match):
        result = workday_scorer.score(resume_match, jd_match)
        assert "title" in result.layers


class TestWorkdaySkillNormalization:
    def test_normalize_expands_abbreviation(self, workday_scorer):
        """_normalize_skill expands known abbreviations."""
        assert workday_scorer._normalize_skill("NLP") == "natural language processing"
        assert workday_scorer._normalize_skill("ML") == "machine learning"
        assert workday_scorer._normalize_skill("API") == "application programming interface"

    def test_normalize_passthrough_full_forms(self, workday_scorer):
        assert workday_scorer._normalize_skill("python") == "python"
        assert workday_scorer._normalize_skill("docker") == "docker"

    def test_normalize_multi_word(self, workday_scorer):
        result = workday_scorer._normalize_skill("NLP models")
        assert "natural language processing" in result
        assert "models" in result

    def test_normalize_strips_period(self, workday_scorer):
        assert workday_scorer._normalize_skill("aws.") == "amazon web services"

    def test_jaccard_matches_normalized_skills(self, workday_scorer):
        """JD abbreviations match resume full-forms via normalization in Jaccard score."""
        resume = Resume(
            raw_text="ML engineer with DL expertise",
            skills=["machine learning", "deep learning"],
            job_titles=["Engineer"],
        )
        jd = JobDescription(
            raw_text="ML engineer needed",
            job_title="Engineer",
            required_skills=["ml", "dl"],
        )
        result = workday_scorer.score(resume, jd)
        assert result.final_score > 0.0
        assert "skills" in result.layers

    def test_normalized_skills_appear_in_matched_evidence(self, workday_scorer):
        """JD abbreviations matched against resume full-forms appear in evidence."""
        resume = Resume(
            raw_text="ML expert",
            skills=["machine learning"],
            job_titles=["Scientist"],
        )
        jd = JobDescription(
            raw_text="ML expert needed",
            job_title="Scientist",
            required_skills=["ml"],
        )
        result = workday_scorer.score(resume, jd)
        ev_terms = [e.jd_term for e in result.matched_evidence]
        assert "ml" in ev_terms


class TestWorkdayEdgeCases:
    def test_missing_title_still_scores(self, workday_scorer):
        """Without title layer, fusion renormalizes to semantic + skills."""
        resume = Resume(
            raw_text="Data scientist with Python and ML experience",
            skills=["python", "machine learning"],
            job_titles=[],
        )
        jd = JobDescription(
            raw_text="Looking for a data scientist",
            job_title="Data Scientist",
            required_skills=["python", "machine learning"],
        )
        result = workday_scorer.score(resume, jd)
        assert result.final_score > 0.0
        assert "title" not in result.layers

    def test_no_skills_uses_text_fallback(self, workday_scorer):
        """When resume has no .skills, it falls back to _extract_skills_from_text."""
        resume = Resume(
            raw_text="Python developer skilled in Django and Flask",
            skills=[],
            job_titles=["Developer"],
        )
        jd = JobDescription(
            raw_text="Python developer needed",
            job_title="Developer",
            required_skills=["Python"],
        )
        result = workday_scorer.score(resume, jd)
        assert result.final_score >= 0.0

    def test_missing_critical_skills_risk(self, workday_scorer):
        """When JD requires skills absent from resume, missing_critical_skills flagged."""
        resume = Resume(
            raw_text="Generic admin",
            skills=["email", "scheduling"],
            job_titles=["Assistant"],
        )
        jd = JobDescription(
            raw_text="Senior engineer needed",
            job_title="Assistant",
            required_skills=["Kubernetes", "Docker", "Terraform"],
        )
        result = workday_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "missing_critical_skills" in risk_codes
        for flag in result.risk_flags:
            assert isinstance(flag, RiskFlag)

    def test_title_mismatch_risk(self, workday_scorer):
        """Unrelated title flags title_mismatch risk."""
        resume = Resume(
            raw_text="Chef with culinary experience",
            skills=["cooking"],
            job_titles=["Head Chef"],
        )
        jd = JobDescription(
            raw_text="Software engineer needed",
            job_title="Software Engineer",
            required_skills=["Python"],
        )
        result = workday_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "title_mismatch" in risk_codes

    def test_stuffing_risk_detected(self, workday_scorer):
        """Repeated JD keyword usage in resume triggers stuffing flag."""
        jd_text = "python django flask aws docker kubernetes postgresql redis mongodb elasticsearch kafka rabbitmq nginx react angular vue typescript javascript html"
        resume_text = " ".join(f"{t} " * 6 for t in jd_text.split())
        resume = Resume(
            raw_text=resume_text,
            skills=["python"],
            job_titles=["Developer"],
        )
        jd = JobDescription(
            raw_text=jd_text,
            job_title="Developer",
            required_skills=["python"],
        )
        result = workday_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "keyword_stuffing" in risk_codes

    def test_insufficient_data_risk(self, workday_scorer):
        """Fully empty resume triggers insufficient_data risk."""
        resume = Resume(raw_text="", skills=[], job_titles=[])
        jd = JobDescription(raw_text="", job_title="", required_skills=[])
        result = workday_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "insufficient_data" in risk_codes

    def test_config_available(self, workday_scorer):
        assert workday_scorer.config.scorer_version == "1.1.0"
        assert workday_scorer.config.weights["semantic"] == 0.50
