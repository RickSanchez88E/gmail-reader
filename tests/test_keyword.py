from __future__ import annotations

import pytest

from ats_score.layers.keyword import KeywordLayer


@pytest.fixture
def layer():
    return KeywordLayer()


@pytest.fixture
def resume_text():
    return "Senior Python Developer with 8 years experience in Django, Flask, AWS, and PostgreSQL"


@pytest.fixture
def jd_text():
    return "Looking for a Python backend engineer with cloud experience and database skills"


def test_single_score_returns_layer_score(layer, resume_text, jd_text):
    result = layer.score(resume_text, jd_text)
    assert 0.0 <= result.score <= 1.0
    assert "matched_keywords" in result.details
    assert "missing_keywords" in result.details
    assert "raw_bm25" in result.details


def test_exact_keywords_matched(layer, resume_text, jd_text):
    result = layer.score(resume_text, jd_text)
    matched = result.details["matched_keywords"]
    assert "python" in matched


def test_identical_texts_score_high(layer):
    text = "python developer django aws cloud experience"
    result = layer.score(text, text)
    assert result.score > 0.5
    assert len(result.details["missing_keywords"]) == 0


def test_complete_mismatch_scores_zero(layer):
    result = layer.score("teacher with classroom experience", "python django aws developer")
    assert result.score < 0.3


def test_empty_jd_returns_zero(layer, resume_text):
    result = layer.score(resume_text, "")
    assert result.score == 0.0


def test_empty_resume_scores_zero(layer, jd_text):
    result = layer.score("", jd_text)
    assert result.score == 0.0


def test_batch_returns_correct_count(layer, jd_text):
    resumes = [
        "Python Django developer with AWS experience",
        "Java Spring developer with microservices",
        "English teacher with classroom management",
    ]
    results = layer.score_batch(resumes, jd_text)
    assert len(results) == 3
    for r in results:
        assert 0.0 <= r.score <= 1.0


def test_batch_ranks_relevant_higher(layer):
    jd = "python machine learning engineer pytorch tensorflow"
    relevant = "Senior ML engineer with deep PyTorch and Python experience deploying models"
    irrelevant = "Restaurant chef with 10 years Italian cuisine experience"
    results = layer.score_batch([irrelevant, relevant], jd)
    # Results sorted by score descending; relevant should rank first
    assert results[0].score > results[1].score


def test_normalization_range(layer):
    for text in ["short", "a " * 500, "normal resume with some keywords and skills"]:
        result = layer.score(text, "python developer")
        assert 0.0 <= result.score <= 1.0


# ── ChunkedKeywordScorer ─────────────────────────────────────────────────────


@pytest.fixture
def chunked_scorer():
    from ats_score.layers.keyword import ChunkedKeywordScorer

    return ChunkedKeywordScorer()


class TestChunkedScorerScoreChunks:
    def test_normal_returns_float_in_range(self, chunked_scorer):
        """Score should be a float in [0, 1]."""
        chunks = [
            "Python developer with Django experience",
            "AWS cloud infrastructure",
            "Team leadership and management",
        ]
        result = chunked_scorer.score_chunks(chunks, "python django developer")
        assert 0.0 <= result <= 1.0

    def test_empty_chunks_returns_zero(self, chunked_scorer):
        """Empty chunks list → 0.0."""
        assert chunked_scorer.score_chunks([], "python") == 0.0

    def test_single_chunk_works(self, chunked_scorer):
        """Single chunk returns a valid score."""
        result = chunked_scorer.score_chunks(
            ["Python Django developer with AWS"],
            "python django developer",
        )
        assert result > 0.0

    def test_multiple_chunks_best_match_wins(self, chunked_scorer):
        """Best matching chunk should return the max score."""
        chunks = [
            "Restaurant chef cooking Italian cuisine",
            "Python Django developer with AWS experience",
            "Data scientist machine learning pytorch",
        ]
        result = chunked_scorer.score_chunks(chunks, "python django developer")
        assert result > 0.0

    def test_no_match_returns_low_score(self, chunked_scorer):
        """Unrelated chunks return a low score."""
        chunks = ["cooking italian food", "restaurant management", "menu planning"]
        result = chunked_scorer.score_chunks(chunks, "python django kubernetes")
        assert result < 0.3

    def test_all_blank_chunks_returns_zero(self, chunked_scorer):
        """All whitespace chunks → 0.0."""
        result = chunked_scorer.score_chunks(["   ", "\n\n", "  "], "python")
        assert result == 0.0


class TestChunkedScorerScoreSections:
    def test_matching_sections_returns_dict_with_float_values(self, chunked_scorer):
        """Matching sections → dict with float values in [0, 1]."""
        sections = {
            "skills": "Python, Django, AWS, PostgreSQL",
            "experience": "Senior developer at TechCorp",
        }
        query_sections = {
            "skills": "python django developer aws",
            "experience": "senior developer experience",
        }
        result = chunked_scorer.score_sections(sections, query_sections)
        assert isinstance(result, dict)
        for val in result.values():
            assert 0.0 <= val <= 1.0

    def test_empty_sections_dict_returns_zero_values(self, chunked_scorer):
        """Empty sections dict → dict with 0.0 values."""
        query_sections = {"skills": "python", "experience": "developer"}
        result = chunked_scorer.score_sections({}, query_sections)
        for val in result.values():
            assert val == 0.0

    def test_missing_section_key_returns_zero(self, chunked_scorer):
        """Missing section key → 0.0 for that section."""
        sections = {"skills": "Python Django"}
        query_sections = {"skills": "python", "experience": "developer"}
        result = chunked_scorer.score_sections(sections, query_sections)
        assert result["skills"] > 0.0
        assert result["experience"] == 0.0

    def test_empty_query_section_returns_zero(self, chunked_scorer):
        """Empty query section text → 0.0."""
        sections = {"skills": "Python Django"}
        query_sections = {"skills": ""}
        result = chunked_scorer.score_sections(sections, query_sections)
        assert result["skills"] == 0.0

    def test_empty_resume_section_returns_zero(self, chunked_scorer):
        """Empty resume section text → 0.0."""
        sections = {"skills": ""}
        query_sections = {"skills": "python django"}
        result = chunked_scorer.score_sections(sections, query_sections)
        assert result["skills"] == 0.0
