"""Tests for pairwise_features.py — full NLP feature extraction with caching."""

from ats_score.schemas import JobDescription, Resume


class TestFullFeatureExtractor:
    def test_extract_all_fields(self):
        """FullFeatureExtractor returns all cross-text features."""
        from ats_score.pairwise_features import FullFeatureExtractor

        extractor = FullFeatureExtractor()
        resume = Resume(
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
        jd = JobDescription(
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

        features = extractor.extract(resume, jd)

        # Hashes
        assert len(features.resume_hash) == 32
        assert len(features.jd_hash) == 32
        assert features.resume_hash != features.jd_hash

        # Semantic similarity (should be > 0 for related texts)
        assert 0.0 <= features.semantic_similarity <= 1.0
        assert features.semantic_similarity > 0.3  # related fields

        # Title similarity
        assert 0.0 <= features.title_similarity <= 1.0

        # Keyword overlap
        assert features.keyword_overlap_required > 0
        assert len(features.matched_required) >= 3  # Python, AWS, Docker
        assert "Kubernetes" in features.unmatched_required

        # BM25 chunk score
        assert 0.0 <= features.bm25_chunk_score <= 1.0

        # BM25 section scores
        assert isinstance(features.bm25_section_scores, dict)

        # Sections
        assert len(features.resume_sections) > 0
        assert "skills" in features.resume_sections

        # Skills Jaccard
        assert features.skills_jaccard > 0

        # Model versions
        assert features.model_version == "1.0.0"
        assert features.extractor_version == "1.0.0"

    def test_unrelated_texts_low_semantic(self):
        """Semantic similarity is low for unrelated resume/JD."""
        from ats_score.pairwise_features import FullFeatureExtractor

        extractor = FullFeatureExtractor()
        resume = Resume(
            raw_text="Restaurant Manager with 10 years Italian cuisine experience",
            job_titles=["Restaurant Manager"],
            skills=["Menu Planning", "Food Safety"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Senior Backend Engineer — Python, AWS, distributed systems",
            job_title="Senior Backend Engineer",
            required_skills=["Python", "AWS", "Docker", "Kubernetes"],
            preferred_skills=[],
        )

        features = extractor.extract(resume, jd)

        # Keyword coverage should be 0
        assert features.keyword_overlap_required == 0.0
        # Semantic similarity should be low for unrelated fields
        assert features.semantic_similarity < 0.6

    def test_empty_input_handled(self):
        """Empty resume/JD produces zero-valued features, no crash."""
        from ats_score.pairwise_features import FullFeatureExtractor

        extractor = FullFeatureExtractor()
        resume = Resume(raw_text="", job_titles=[], skills=[], source="test")
        jd = JobDescription(raw_text="", job_title="", required_skills=[], preferred_skills=[])

        features = extractor.extract(resume, jd)

        assert features.semantic_similarity == 0.0
        assert features.title_similarity == 0.0
        assert features.keyword_overlap_required == 0.0
        assert features.bm25_chunk_score == 0.0


class TestPairwiseFeatureCache:
    def test_cache_hit_returns_same(self, tmp_path):
        """Cached PairwiseFeatures identical to freshly computed."""
        from ats_score.pairwise_features import FullFeatureExtractor, PairwiseFeatureCache

        extractor = FullFeatureExtractor()
        cache = PairwiseFeatureCache(cache_dir=str(tmp_path))

        resume = Resume(
            raw_text="Senior Python Developer with Django, AWS, PostgreSQL",
            job_titles=["Senior Python Developer"],
            skills=["Python", "Django", "AWS", "PostgreSQL"],
            source="test",
        )
        jd = JobDescription(
            raw_text="Backend Engineer — Python, AWS required",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS", "Docker"],
            preferred_skills=["PostgreSQL"],
        )

        f1 = cache.get_or_compute(resume, jd, extractor)
        f2 = cache.get_or_compute(resume, jd, extractor)

        assert f1.semantic_similarity == f2.semantic_similarity
        assert f1.title_similarity == f2.title_similarity
        assert f1.bm25_chunk_score == f2.bm25_chunk_score
        assert f1.keyword_overlap_required == f2.keyword_overlap_required
        assert f1.resume_hash == f2.resume_hash

    def test_cache_miss_different_jd(self, tmp_path):
        """Different JDs produce different cached features for the same resume."""
        from ats_score.pairwise_features import FullFeatureExtractor, PairwiseFeatureCache

        extractor = FullFeatureExtractor()
        cache = PairwiseFeatureCache(cache_dir=str(tmp_path))

        resume = Resume(
            raw_text="Python developer with AWS and Django",
            job_titles=["Python Developer"],
            skills=["Python", "AWS", "Django"],
            source="test",
        )
        jd1 = JobDescription(
            raw_text="Backend Engineer — Python, AWS required",
            job_title="Backend Engineer",
            required_skills=["Python", "AWS"],
            preferred_skills=[],
        )
        jd2 = JobDescription(
            raw_text="Frontend Developer — React, CSS required",
            job_title="Frontend Developer",
            required_skills=["React", "CSS"],
            preferred_skills=[],
        )

        f1 = cache.get_or_compute(resume, jd1, extractor)
        f2 = cache.get_or_compute(resume, jd2, extractor)

        assert f1.jd_hash != f2.jd_hash
        # jd1 matches Python/AWS, jd2 matches none
        assert f1.keyword_overlap_required > 0
        assert f2.keyword_overlap_required == 0.0
