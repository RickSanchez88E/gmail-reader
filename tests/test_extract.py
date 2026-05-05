from __future__ import annotations

import pytest

from ats_score.extract import extract_job_titles, extract_text


def test_extract_text_pdf():
    result = extract_text("tests/fixtures/sample.pdf")
    assert "Software Engineer" in result
    assert "Python" in result


def test_extract_text_docx():
    result = extract_text("tests/fixtures/sample.docx")
    assert "Software Engineer" in result


def test_extract_text_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_text("resume.txt")


def test_extract_job_titles_from_experience_section():
    text = """
Senior Python Developer
Company Inc, 2020-2023

  Led backend team
"""
    titles = extract_job_titles(text)
    assert "Senior Python Developer" in titles


def test_extract_job_titles_fallback_to_first_line():
    text = "Backend Engineer\n\nI have 8 years of experience with Python..."
    titles = extract_job_titles(text)
    assert titles[0] == "Backend Engineer"


def test_extract_job_titles_empty():
    titles = extract_job_titles("")
    assert len(titles) <= 5
