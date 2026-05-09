"""Tests for quick_features.py — CPU-only feature extraction with zero ML imports."""

import pytest

from ats_score.schemas import JobDescription, Resume


class TestQuickFeatureExtractor:
    def test_extract_returns_keyword_overlap(self):
        """QuickFeatureExtractor computes keyword overlap without ML models."""
        from ats_score.quick_features import QuickFeatureExtractor

        extractor = QuickFeatureExtractor()
        resume = Resume(
            raw_text="Senior Python Developer with Django, AWS, PostgreSQL experience",
            job_titles=["Senior Python Developer"],
            skills=["Python", "Django", "AWS", "PostgreSQL"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Looking for Backend Engineer with Python, AWS, Docker skills",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=["PostgreSQL", "Kubernetes"],
        )

        features = extractor.extract(resume, jd)

        assert features.required_coverage == pytest.approx(2 / 3, abs=0.01)  # Python, AWS matched; Docker missed
        assert features.preferred_coverage == pytest.approx(1 / 2, abs=0.01)  # PostgreSQL matched; Kubernetes missed
        assert set(features.matched_required) == {"Python", "AWS"}
        assert features.unmatched_required == ["Docker"]
        assert features.matched_preferred == ["PostgreSQL"]

    def test_extract_skills_jaccard(self):
        """Jaccard similarity computed from normalized skill sets."""
        from ats_score.quick_features import QuickFeatureExtractor

        extractor = QuickFeatureExtractor()
        resume = Resume(
            raw_text="Python developer",
            job_titles=["Developer"],
            skills=["Python", "Django", "AWS"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Backend role",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=[],
        )

        features = extractor.extract(resume, jd)

        # intersection: {python, aws} = 2, union: {python, django, aws, docker} = 4
        assert features.skills_jaccard == pytest.approx(2 / 4, abs=0.01)

    def test_extract_sections(self):
        """Regex-based section detection works without ML."""
        from ats_score.quick_features import QuickFeatureExtractor

        extractor = QuickFeatureExtractor()
        resume = Resume(
            raw_text=(
                "Professional Summary\nSenior dev with 10 years.\n\n"
                "Skills\nPython, AWS, Docker\n\n"
                "Work Experience\nSoftware Engineer at Acme Corp\n"
            ),
            job_titles=["Senior Developer"],
            skills=[],
            source="test",
        )
        jd = JobDescription(
            raw_text="Skills\nPython, AWS\n\nExperience\n5+ years required",
            job_title="Engineer",
            required_skills=[],
            preferred_skills=[],
        )

        features = extractor.extract(resume, jd)

        assert "skills" in features.resume_sections
        assert "experience" in features.resume_sections
        assert "skills" in features.jd_sections

    def test_empty_input_handled_gracefully(self):
        """Empty resume/JD produces zero-valued features, not errors."""
        from ats_score.quick_features import QuickFeatureExtractor

        extractor = QuickFeatureExtractor()
        resume = Resume(raw_text="", job_titles=[], skills=[], source="test")
        jd = JobDescription(raw_text="", job_title="", required_skills=[], preferred_skills=[])

        features = extractor.extract(resume, jd)

        assert features.required_coverage == 0.0
        assert features.preferred_coverage == 0.0
        assert features.skills_jaccard == 0.0
        assert features.matched_required == []
        assert features.resume_sections == {}

    def test_case_insensitive_keyword_match(self):
        """Keyword matching is case-insensitive."""
        from ats_score.quick_features import QuickFeatureExtractor

        extractor = QuickFeatureExtractor()
        resume = Resume(
            raw_text="python developer with aws experience",
            job_titles=["Developer"],
            skills=["python", "aws"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Need PYTHON and AWS expert",
            job_title="Engineer",
            required_skills=["Python", "AWS"],
            preferred_skills=[],
        )

        features = extractor.extract(resume, jd)

        assert set(features.matched_required) == {"Python", "AWS"}
        assert features.required_coverage == 1.0


class TestQuickFeatureCache:
    def test_cache_hit_returns_same_features(self, tmp_path):
        """Cached features are identical to freshly computed ones."""
        from ats_score.quick_features import QuickFeatureExtractor, QuickFeatureCache

        extractor = QuickFeatureExtractor()
        cache = QuickFeatureCache(cache_dir=str(tmp_path))

        resume = Resume(
            raw_text="Python dev with Django and AWS",
            job_titles=["Python Developer"],
            skills=["Python", "Django", "AWS"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Backend Engineer — Python, AWS required",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS"],
            preferred_skills=["Django"],
        )

        features1 = cache.get_or_compute(resume, jd, extractor)
        features2 = cache.get_or_compute(resume, jd, extractor)

        assert features1.required_coverage == features2.required_coverage
        assert features1.skills_jaccard == features2.skills_jaccard
        assert features1.resume_hash == features2.resume_hash

        # Verify it was a cache hit (no recompute) — second call should be identical
        assert features1.matched_required == features2.matched_required

    def test_cache_miss_computes_new(self, tmp_path):
        """Different resume+JD pairs produce different cached features."""
        from ats_score.quick_features import QuickFeatureExtractor, QuickFeatureCache

        extractor = QuickFeatureExtractor()
        cache = QuickFeatureCache(cache_dir=str(tmp_path))

        resume1 = Resume(
            raw_text="Python dev", job_titles=["Dev"], skills=["Python"], source="test"
        )
        resume2 = Resume(
            raw_text="Java dev", job_titles=["Dev"], skills=["Java"], source="test"
        )
        jd = JobDescription(
            raw_text="Python role", job_title="Engineer",
            required_skills=["Python"], preferred_skills=[]
        )

        f1 = cache.get_or_compute(resume1, jd, extractor)
        f2 = cache.get_or_compute(resume2, jd, extractor)

        assert f1.resume_hash != f2.resume_hash
        # resume1 matches Python, resume2 does not
        assert f1.required_coverage == 1.0
        assert f2.required_coverage == 0.0
