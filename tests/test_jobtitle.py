from __future__ import annotations

import pytest

from ats_score.layers.jobtitle import JobTitleLayer


@pytest.fixture
def layer():
    return JobTitleLayer()


def test_score_identical_titles(layer):
    result = layer.score(["Software Engineer"], "Software Engineer")
    assert result.score > 0.9
    assert result.details["matched_title"] == "Software Engineer"


def test_score_semantically_similar_titles(layer):
    result = layer.score(
        ["Senior Python Developer", "Java Backend Engineer", "Data Scientist"],
        "Backend Software Engineer",
    )
    assert 0.0 <= result.score <= 1.0
    assert result.details["matched_title"] in [
        "Senior Python Developer",
        "Java Backend Engineer",
        "Data Scientist",
    ]
    assert len(result.details["all_scores"]) == 3


def test_score_ranks_closest_highest(layer):
    result = layer.score(
        ["Restaurant Chef", "Python Backend Developer"],
        "Backend Software Engineer",
    )
    assert (
        result.details["all_scores"]["Python Backend Developer"]
        > result.details["all_scores"]["Restaurant Chef"]
    )


def test_missing_title_returns_zero(layer):
    assert layer.score([], "Software Engineer").score == 0.0
    assert layer.score(["Software Engineer"], "").score == 0.0
    assert layer.score([], "").score == 0.0


def test_single_title(layer):
    result = layer.score(["Data Analyst"], "Data Scientist")
    assert 0.0 <= result.score <= 1.0
    assert result.details["matched_title"] == "Data Analyst"


def test_cross_lingual_titles(layer):
    """JobBERT-v3 supports EN/DE/ES/ZH."""
    result = layer.score(
        ["高级软件开发人员", "Software Engineer"],
        "Senior Software Developer",
    )
    # At least one should be a decent match
    assert max(result.details["all_scores"].values()) > 0.3


def test_model_dimension(layer):
    import numpy as np

    emb = layer.encoder.encode(["Software Engineer"])
    assert emb.shape == (1, 1024)
