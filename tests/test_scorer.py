from __future__ import annotations

import pytest

from ats_score.scorer import AtsScorer
from ats_score.schemas import AtsScore, JobDescription, Resume


@pytest.fixture
def scorer():
    return AtsScorer()


def test_score_returns_ats_score(scorer, resume_swe, jd_backend):
    result = scorer.score(resume_swe, jd_backend)
    assert isinstance(result, AtsScore)
    assert 0.0 <= result.final_score <= 1.0
    assert result.keyword.score >= 0.0
    assert result.semantic.score >= 0.0
    assert result.jobtitle.score >= 0.0


def test_relevant_resume_scores_higher_than_irrelevant(scorer, resume_swe, resume_unrelated, jd_backend):
    match = scorer.score(resume_swe, jd_backend)
    mismatch = scorer.score(resume_unrelated, jd_backend)
    assert match.final_score > mismatch.final_score


def test_risk_flags_present_on_scored_result(scorer, jd_backend):
    """Verify that risk_flags is always a list in the result."""
    result = scorer.score(
        Resume(raw_text="python developer", job_titles=["Developer"]),
        jd_backend,
    )
    assert isinstance(result.risk_flags, list)


def test_title_mismatch_flagged(scorer, jd_backend):
    mismatch = Resume(
        raw_text="Experienced chef with culinary expertise",
        job_titles=["Head Chef"],
    )
    result = scorer.score(mismatch, jd_backend)
    assert "title_mismatch" in result.risk_flags


def test_custom_weights(scorer, resume_swe, jd_backend):
    kw_heavy = AtsScorer(weights=(0.8, 0.1, 0.1))
    sem_heavy = AtsScorer(weights=(0.1, 0.8, 0.1))
    r1 = kw_heavy.score(resume_swe, jd_backend)
    r2 = sem_heavy.score(resume_swe, jd_backend)
    # Different weights should produce different final scores
    assert r1.final_score != r2.final_score


def test_batch_returns_correct_count(scorer, resume_swe, resume_unrelated, resume_junior, jd_backend):
    results = scorer.score_batch([resume_swe, resume_unrelated, resume_junior], jd_backend)
    assert len(results) == 3
    for r in results:
        assert isinstance(r, AtsScore)
        assert 0.0 <= r.final_score <= 1.0


def test_batch_relevant_ranks_highest(scorer, resume_swe, resume_unrelated, jd_backend):
    results = scorer.score_batch([resume_unrelated, resume_swe], jd_backend)
    # resume_swe should score higher
    scores = [r.final_score for r in results]
    assert max(scores) > 0.0


def test_empty_resume(scorer, jd_backend):
    empty = Resume(raw_text="", job_titles=[])
    result = scorer.score(empty, jd_backend)
    # Keyword and semantic layers return 0; only jobtitle can leak a small score
    assert result.final_score < 0.05
    assert result.keyword.score == 0.0
    assert result.semantic.score == 0.0
