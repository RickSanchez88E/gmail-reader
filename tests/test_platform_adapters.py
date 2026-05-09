"""Tests for platform scorers as lightweight adapters over PairwiseFeatures.

When features are provided, scorers must NOT re-compute embeddings, BM25, or other NLP.
They should only apply weights, thresholds, risk rules, and format evidence.
"""

import pytest

from ats_score.schemas import JobDescription, Platform, PlatformScore, Resume


@pytest.fixture
def resume_python_dev():
    return Resume(
        raw_text=(
            "Senior Python Developer\n"
            "8 years experience in Python, Django, AWS, PostgreSQL\n"
            "Skills\nPython, Django, AWS, PostgreSQL, Docker\n\n"
            "Work Experience\nSoftware Engineer at Acme Corp\n"
        ),
        job_titles=["Senior Python Developer", "Backend Engineer"],
        skills=["Python", "Django", "AWS", "PostgreSQL", "Docker"],
        source="test",
    )


@pytest.fixture
def jd_backend_role():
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


@pytest.fixture
def pairwise_features(resume_python_dev, jd_backend_role):
    from ats_score.pairwise_features import FullFeatureExtractor
    extractor = FullFeatureExtractor()
    return extractor.extract(resume_python_dev, jd_backend_role)


class TestTaleoWithFeatures:
    def test_score_with_features_matches_without(self, resume_python_dev, jd_backend_role, pairwise_features):
        """TaleoScorer with features gives same result as without (within tolerance)."""
        from ats_score.platforms.taleo import TaleoScorer

        scorer = TaleoScorer()
        result_without = scorer.score(resume_python_dev, jd_backend_role)
        result_with = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        # Scores should be identical since same data is used
        assert result_with.final_score == pytest.approx(result_without.final_score, abs=0.01)
        assert result_with.platform == Platform.TALEO_LEGACY
        assert "keyword" in result_with.layers

    def test_score_with_features_uses_keyword_overlap(self, resume_python_dev, jd_backend_role, pairwise_features):
        """TaleoScorer reads keyword coverage directly from features."""
        from ats_score.platforms.taleo import TaleoScorer

        scorer = TaleoScorer()
        result = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        details = result.layers["keyword"].details
        assert details["matched_required"] == len(pairwise_features.matched_required)
        assert details["total_required"] == len(jd_backend_role.required_skills)

    def test_risk_flag_with_features(self):
        """Risk flags generated via features path when coverage is low."""
        from ats_score.pairwise_features import FullFeatureExtractor
        from ats_score.platforms.taleo import TaleoScorer

        # Only 1 of 5 required keywords match → 20% coverage → below 50% threshold
        resume = Resume(
            raw_text="Python developer",
            job_titles=["Developer"],
            skills=["Python"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Senior role needing Python, AWS, Docker, Kubernetes, Terraform",
            job_title="Senior Engineer",
            required_skills=["Python", "AWS", "Docker", "Kubernetes", "Terraform"],
            preferred_skills=[],
        )

        extractor = FullFeatureExtractor()
        features = extractor.extract(resume, jd)

        scorer = TaleoScorer()
        result = scorer.score(resume, jd, features=features)

        # Low coverage → keyword_gap should fire
        risk_codes = [r.code for r in result.risk_flags]
        assert "keyword_gap" in risk_codes


class TestWorkdayWithFeatures:
    def test_score_with_features_matches_without(self, resume_python_dev, jd_backend_role, pairwise_features):
        """WorkdayScorer with features gives equivalent result."""
        from ats_score.platforms.workday import WorkdayScorer

        scorer = WorkdayScorer()
        result_without = scorer.score(resume_python_dev, jd_backend_role)
        result_with = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        assert result_with.platform == Platform.WORKDAY_SEMANTIC
        # Should be close (same embeddings used)
        assert result_with.final_score == pytest.approx(result_without.final_score, abs=2.0)
        assert "semantic" in result_with.layers

    def test_score_with_features_has_all_layers(self, resume_python_dev, jd_backend_role, pairwise_features):
        """Workday layers present when features provided."""
        from ats_score.platforms.workday import WorkdayScorer

        scorer = WorkdayScorer()
        result = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        assert "semantic" in result.layers
        assert "title" in result.layers  # resume has titles and jd has title
        # Note: "skills" layer only appears when skills_jaccard > 0

    def test_backward_compat_without_features(self, resume_python_dev, jd_backend_role):
        """WorkdayScorer still works without features argument."""
        from ats_score.platforms.workday import WorkdayScorer

        scorer = WorkdayScorer()
        result = scorer.score(resume_python_dev, jd_backend_role)

        assert isinstance(result, PlatformScore)
        assert result.platform == Platform.WORKDAY_SEMANTIC
        assert 0.0 <= result.final_score <= 100.0


class TestGreenhouseWithFeatures:
    def test_score_with_features_matches_without(self, resume_python_dev, jd_backend_role, pairwise_features):
        """GreenhouseScorer with features gives equivalent result."""
        from ats_score.platforms.greenhouse import GreenhouseScorer

        scorer = GreenhouseScorer()
        result_without = scorer.score(resume_python_dev, jd_backend_role)
        result_with = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        assert result_with.platform == Platform.GREENHOUSE_SCORECARD
        assert result_with.final_score == pytest.approx(result_without.final_score, abs=2.0)
        assert "semantic" in result_with.layers

    def test_section_evidence_with_features(self, resume_python_dev, jd_backend_role, pairwise_features):
        """Evidence production works with pre-computed features."""
        from ats_score.platforms.greenhouse import GreenhouseScorer

        scorer = GreenhouseScorer()
        result = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        assert len(result.matched_evidence) > 0
        assert len(result.missing_evidence) > 0  # Kubernetes missing

    def test_backward_compat_without_features(self, resume_python_dev, jd_backend_role):
        """GreenhouseScorer still works without features argument."""
        from ats_score.platforms.greenhouse import GreenhouseScorer

        scorer = GreenhouseScorer()
        result = scorer.score(resume_python_dev, jd_backend_role)

        assert isinstance(result, PlatformScore)
        assert 0.0 <= result.final_score <= 100.0

    def test_risk_flags_with_features(self, resume_python_dev, jd_backend_role, pairwise_features):
        """Risk flags generated when using features."""
        from ats_score.platforms.greenhouse import GreenhouseScorer

        scorer = GreenhouseScorer()
        result = scorer.score(resume_python_dev, jd_backend_role, features=pairwise_features)

        risk_codes = [r.code for r in result.risk_flags]
        # At minimum keyword_gap should fire (Kubernetes missing)
        assert len(risk_codes) >= 1
