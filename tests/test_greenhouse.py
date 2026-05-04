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
def greenhouse_scorer():
    return get_platform_scorer(Platform.GREENHOUSE_SCORECARD)


@pytest.fixture
def resume_full():
    return Resume(
        raw_text=(
            "Skills:\n"
            "Python, Django, SQL, Docker\n"
            "\n"
            "Experience:\n"
            "5 years as a senior Python developer building web applications\n"
            "\n"
            "Projects:\n"
            "Built a Django web application with PostgreSQL backend\n"
            "\n"
            "Education:\n"
            "Bachelor of Science in Computer Science\n"
        ),
        skills=["Python", "Django", "SQL", "Docker"],
        job_titles=["Senior Python Developer"],
    )


@pytest.fixture
def jd_full():
    return JobDescription(
        raw_text=(
            "Skills:\n"
            "Python, Django, Kubernetes, Docker, Machine Learning\n"
            "\n"
            "Experience:\n"
            "Looking for 5+ years experience with Django, Python, and Kubernetes\n"
            "\n"
            "Education:\n"
            "Master's degree required\n"
        ),
        job_title="Senior Python Developer",
        required_skills=["Python", "Django", "Kubernetes", "Docker"],
    )


class TestGreenhouseNormalScoring:
    def test_returns_platform_score(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.GREENHOUSE_SCORECARD

    def test_final_score_in_range(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert 0.0 <= result.final_score <= 100.0

    def test_good_match_scores_positive(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert result.final_score > 20.0

    def test_semantic_layer_present(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert "semantic" in result.layers

    def test_title_layer_present(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert "title" in result.layers

    def test_section_layers_present(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        section_keys = [k for k in result.layers if k.startswith("section_")]
        assert len(section_keys) > 0

    def test_matched_evidence_populated(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        assert len(result.matched_evidence) > 0

    def test_missing_evidence_includes_unmatched(self, greenhouse_scorer, resume_full, jd_full):
        result = greenhouse_scorer.score(resume_full, jd_full)
        missing_terms = [m.jd_term for m in result.missing_evidence]
        # Keyword "experience" is extracted from JD text but not in resume skills
        assert len(missing_terms) > 0


class TestGreenhouseMissingSections:
    def test_missing_projects_section_still_scores(self, greenhouse_scorer):
        """When resume has no 'projects' section, score renormalizes by available weights."""
        resume = Resume(
            raw_text=(
                "Skills:\n"
                "Python, Django\n"
                "\n"
                "Experience:\n"
                "5 years experience with Django\n"
            ),
            skills=["Python", "Django"],
            job_titles=["Developer"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\n"
                "Python, Django, Docker\n"
                "\n"
                "Experience:\n"
                "Looking for Python developer with 5 years experience\n"
                "\n"
                "Projects:\n"
                "Web application experience\n"
            ),
            job_title="Developer",
            required_skills=["Python", "Django", "Docker"],
        )
        result = greenhouse_scorer.score(resume, jd)
        assert result.final_score > 0.0
        # Should have at least semantic, skills section, experience section
        assert any(k.startswith("section_") for k in result.layers)

    def test_missing_education_section_still_scores(self, greenhouse_scorer):
        resume = Resume(
            raw_text=(
                "Skills:\n"
                "Python, SQL\n"
                "\n"
                "Experience:\n"
                "3 years Python developer\n"
            ),
            skills=["Python", "SQL"],
            job_titles=["Developer"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\n"
                "Python, SQL\n"
                "\n"
                "Experience:\n"
                "Python developer needed\n"
                "\n"
                "Education:\n"
                "Bachelor's degree preferred\n"
            ),
            job_title="Developer",
            required_skills=["Python", "SQL"],
        )
        result = greenhouse_scorer.score(resume, jd)
        assert result.final_score > 0.0

    def test_missing_section_risk_flagged(self, greenhouse_scorer):
        """Missing section in resume that exists in JD should be flagged."""
        resume = Resume(
            raw_text="Skills:\nPython\n\nExperience:\n3 years\n",
            skills=["Python"],
            job_titles=["Dev"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\nPython\n\nExperience:\n3 years\n\nEducation:\nBachelor\n"
            ),
            job_title="Dev",
            required_skills=["Python"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "missing_section" in risk_codes


class TestGreenhouseEducationMismatch:
    def test_education_mismatch_flagged(self, greenhouse_scorer):
        """JD requires master's, resume has bachelor's → education_mismatch risk."""
        resume = Resume(
            raw_text=(
                "Skills:\n"
                "Python\n"
                "\n"
                "Experience:\n"
                "3 years Python developer\n"
                "\n"
                "Education:\n"
                "Bachelor of Science\n"
            ),
            skills=["Python"],
            job_titles=["Developer"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\n"
                "Python\n"
                "\n"
                "Experience:\n"
                "Python developer needed\n"
                "\n"
                "Education:\n"
                "Master's degree required\n"
            ),
            job_title="Developer",
            required_skills=["Python"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "education_mismatch" in risk_codes

    def test_education_match_no_risk(self, greenhouse_scorer):
        """When resume and JD both have bachelor's, no education_mismatch."""
        resume = Resume(
            raw_text=(
                "Skills:\nPython\n\nExperience:\n3 years\n\nEducation:\nBachelor of Science\n"
            ),
            skills=["Python"],
            job_titles=["Dev"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\nPython\n\nExperience:\n3 years\n\nEducation:\nBachelor's degree\n"
            ),
            job_title="Dev",
            required_skills=["Python"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "education_mismatch" not in risk_codes


class TestGreenhouseExperienceGap:
    def test_experience_gap_flagged(self, greenhouse_scorer):
        """JD asks for 5yr, resume has 2yr → experience_gap risk."""
        resume = Resume(
            raw_text=(
                "Skills:\n"
                "Python\n"
                "\n"
                "Experience:\n"
                "2 years experience as a junior Python developer\n"
            ),
            skills=["Python"],
            job_titles=["Junior Developer"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\n"
                "Python\n"
                "\n"
                "Experience:\n"
                "Looking for 5+ years experience\n"
            ),
            job_title="Senior Developer",
            required_skills=["Python"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "experience_gap" in risk_codes

    def test_experience_gap_not_flagged_when_sufficient(self, greenhouse_scorer):
        """JD asks for 3yr, resume has 5yr → no experience_gap."""
        resume = Resume(
            raw_text=(
                "Skills:\nPython\n\nExperience:\n5 years experience\n"
            ),
            skills=["Python"],
            job_titles=["Dev"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\nPython\n\nExperience:\n3+ years experience\n"
            ),
            job_title="Dev",
            required_skills=["Python"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "experience_gap" not in risk_codes


class TestGreenhouseRiskFlags:
    def test_multiple_risks_detected(self, greenhouse_scorer):
        """Poor match triggers multiple risk flags."""
        resume = Resume(
            raw_text="Skills:\nCooking\n\nExperience:\n1 year\n\nEducation:\nHigh School\n",
            skills=["cooking"],
            job_titles=["Chef"],
        )
        jd = JobDescription(
            raw_text=(
                "Skills:\n"
                "Python, Kubernetes, Docker, AWS, Terraform\n"
                "\n"
                "Experience:\n"
                "Python Kubernetes Docker AWS Terraform\n"
                "Senior engineer with 5+ years experience required\n"
                "\n"
                "Education:\n"
                "Master's degree in Computer Science\n"
            ),
            job_title="Senior Software Engineer",
            required_skills=["Python", "Kubernetes", "Docker", "AWS", "Terraform"],
        )
        result = greenhouse_scorer.score(resume, jd)
        risk_codes = [r.code for r in result.risk_flags]
        assert "keyword_gap" in risk_codes
        assert "title_mismatch" in risk_codes
        assert "missing_critical_skills" in risk_codes

    def test_risk_flags_populated(self, greenhouse_scorer):
        """Risk flags list is always present."""
        result = greenhouse_scorer.score(
            Resume(raw_text="Python", skills=["Python"], job_titles=["Dev"]),
            JobDescription(raw_text="Python dev", job_title="Dev", required_skills=["Python"]),
        )
        assert isinstance(result.risk_flags, list)


class TestGreenhouseConfig:
    def test_config_defaults(self, greenhouse_scorer):
        assert greenhouse_scorer.config.scorer_version == "1.0.0"
        assert greenhouse_scorer.config.weights["section_skills"] == 0.20
        assert greenhouse_scorer.config.weights["semantic"] == 0.25
        assert len(greenhouse_scorer.config.risk_rules) == 6
