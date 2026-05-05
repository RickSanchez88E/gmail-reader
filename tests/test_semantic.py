from __future__ import annotations

import pytest

from ats_score.layers.semantic import SemanticLayer


@pytest.fixture
def layer():
    return SemanticLayer()


@pytest.fixture
def resume_text():
    return "Senior Python Developer with 8 years experience in Django, Flask, AWS, and PostgreSQL"


@pytest.fixture
def jd_text():
    return "Looking for a Python backend engineer with cloud experience and database skills"


def test_score_returns_layer_score(layer, resume_text, jd_text):
    result = layer.score(resume_text, jd_text)
    assert 0.0 <= result.score <= 1.0
    assert "model" in result.details


def test_identical_texts_score_high(layer):
    text = "python developer with aws cloud experience building rest apis"
    result = layer.score(text, text)
    assert result.score > 0.9


def test_semantically_similar_scores_higher_than_different(layer, resume_text):
    jd_match = "Backend Python engineer needed for cloud infrastructure team"
    jd_mismatch = "Restaurant chef specializing in Italian cuisine and pastry"
    match = layer.score(resume_text, jd_match)
    mismatch = layer.score(resume_text, jd_mismatch)
    assert match.score > mismatch.score


def test_empty_input_returns_zero(layer):
    assert layer.score("", "python developer").score == 0.0
    assert layer.score("python developer", "").score == 0.0


def test_batch_returns_correct_count(layer, jd_text):
    resumes = [
        "Python Django developer with AWS experience",
        "Java Spring developer with microservices",
        "Retail store manager with team leadership",
    ]
    results = layer.score_batch(resumes, jd_text)
    assert len(results) == 3
    for r in results:
        assert 0.0 <= r.score <= 1.0


def test_batch_ranks_relevant_higher(layer):
    jd = "senior python machine learning engineer with pytorch experience"
    relevant = "Senior ML engineer with deep PyTorch and Python experience deploying models"
    irrelevant = "Restaurant chef with 10 years Italian cuisine experience"
    results = layer.score_batch([irrelevant, relevant], jd)
    assert results[1].score > results[0].score


def test_encoder_can_be_swapped(layer, resume_text, jd_text):
    class DummyEncoder:
        def encode(self, texts, **kwargs):
            import numpy as np

            return np.array([[0.5]] * len(texts))

    layer.set_encoder(DummyEncoder())
    result = layer.score(resume_text, jd_text)
    # Both get 0.5 embedding → dot product = 0.25 after normalize
    assert 0.0 <= result.score <= 1.0


def test_embedding_dimension(layer, resume_text):
    import numpy as np

    emb = layer.encoder.encode([resume_text])
    assert emb.shape == (1, 768)
