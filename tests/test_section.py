from __future__ import annotations

import pytest

from ats_score.layers.section import SectionLayer


@pytest.fixture
def layer():
    return SectionLayer()


FULL_RESUME = """Professional Summary:
Experienced software engineer with 8 years in full-stack development.

Skills:
Python, Django, React, TypeScript, Docker, Kubernetes

Work Experience:
Senior Engineer at TechCorp (2020-present)
Led development of microservices architecture.

Education:
Master of Science in Computer Science
University of Technology
"""

NO_SECTIONS_TEXT = """This is just a plain paragraph of text.
There are no section headers here at all.
Just some random content that won't match any pattern.
"""

SINGLE_SECTION_TEXT = """Skills:
Python, Docker, Kubernetes, AWS, PostgreSQL
"""

CERTIFICATION_TEXT = """Certifications:
AWS Solutions Architect
Certified Kubernetes Administrator
"""

MIXED_CASE_TEXT = """PROFESSIONAL SUMMARY:
A brief summary of qualifications.

SKILLS:
Python, Java, Go

EXPERIENCE:
5 years as backend developer
"""


# ── split() ──────────────────────────────────────────────────────────────────


class TestSplit:
    def test_full_resume_returns_sections(self, layer):
        """Full resume with skills, experience, education → expected sections."""
        result = layer.split(FULL_RESUME)
        assert "skills" in result
        assert "experience" in result
        assert "education" in result

    def test_section_text_is_correctly_sliced(self, layer):
        """Skills section doesn't include experience content."""
        result = layer.split(FULL_RESUME)
        skills_text = result["skills"]
        experience_text = result["experience"]
        education_text = result["education"]
        assert "Docker" in skills_text
        assert "TechCorp" not in skills_text
        assert "TechCorp" in experience_text
        assert "Master of Science" in education_text

    def test_empty_text_returns_empty_dict(self, layer):
        """Empty text → {}."""
        assert layer.split("") == {}

    def test_no_section_headers_returns_empty_dict(self, layer):
        """Text with no section headers → {}."""
        result = layer.split(NO_SECTIONS_TEXT)
        assert result == {}

    def test_single_section_detected(self, layer):
        """Single section returned correctly."""
        result = layer.split(SINGLE_SECTION_TEXT)
        assert "skills" in result
        assert "Python" in result["skills"]
        assert "Docker" in result["skills"]

    def test_only_non_empty_sections_returned(self, layer):
        """Empty sections are excluded from results."""
        text = "Skills:   \n\n\nExperience:\nWorked at Acme Corp\nEducation:\n\n"
        result = layer.split(text)
        assert "experience" in result
        assert "skills" not in result
        assert "education" not in result

    def test_case_insensitivity(self, layer):
        """Different case variants of section names all match."""
        result = layer.split(MIXED_CASE_TEXT)
        assert "summary" in result
        assert "skills" in result
        assert "experience" in result

    def test_certification_matches_education(self, layer):
        """'Certifications' header maps to education key."""
        result = layer.split(CERTIFICATION_TEXT)
        assert "education" in result
        assert "AWS" in result["education"]

    def test_section_order_preserved(self, layer):
        """Sections appear in the order they appear in text."""
        result = layer.split(FULL_RESUME)
        keys = list(result.keys())
        assert keys == ["summary", "skills", "experience", "education"]

    def test_summary_section_content(self, layer):
        """Summary section contains the right content."""
        result = layer.split(FULL_RESUME)
        assert "summary" in result
        assert "software engineer" in result["summary"].lower()

    def test_alternative_header_forms(self, layer):
        """Various header forms like 'professional summary' and 'technical skills'."""
        text = "Professional Summary:\nLead developer\n\nTechnical Skills:\nPython, Go\n\nEmployment:\nEngineer at Co\n"
        result = layer.split(text)
        assert "summary" in result
        assert "skills" in result
        assert "experience" in result


# ── detect_sections() ────────────────────────────────────────────────────────


class TestDetectSections:
    def test_returns_ordered_list(self, layer):
        """Returns ordered list of found section names."""
        result = layer.detect_sections(FULL_RESUME)
        assert result == ["summary", "skills", "experience", "education"]

    def test_empty_text_returns_empty_list(self, layer):
        """Empty text → []."""
        assert layer.detect_sections("") == []

    def test_partial_sections(self, layer):
        """Only skills and education found."""
        text = "Skills:\nPython\n\nEducation:\nBachelor's\n"
        result = layer.detect_sections(text)
        assert result == ["skills", "education"]

    def test_no_matches_returns_empty_list(self, layer):
        """No section headers → []."""
        result = layer.detect_sections(NO_SECTIONS_TEXT)
        assert result == []

    def test_mixed_case_sections(self, layer):
        """Case-insensitive detection."""
        result = layer.detect_sections(MIXED_CASE_TEXT)
        assert "summary" in result
        assert "skills" in result
        assert "experience" in result

    def test_duplicate_sections_not_returned(self, layer):
        """Each section pattern matched at most once."""
        result = layer.detect_sections(FULL_RESUME)
        assert result.count("skills") == 1
