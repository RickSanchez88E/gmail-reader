from __future__ import annotations

import hashlib
from uuid import uuid4

import pytest

from ats_score.jd_parse import (
    JDStructured,
    _extract_json_from_text,
    validate_parsed_skills,
)


class TestSchemaVersion:
    def test_schema_version_default(self):
        """JDStructured has schema_version and parser_version defaults."""
        jd = JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a")
        assert jd.schema_version == "1"
        assert jd.parser_version == "1"

    def test_schema_version_custom(self):
        """schema_version and parser_version can be set."""
        jd = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw="x",
            jd_hash="a",
            schema_version="2",
            parser_version="3",
        )
        assert jd.schema_version == "2"
        assert jd.parser_version == "3"


class TestStatusValues:
    def test_ok_status(self):
        """'ok' status is accepted."""
        JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="ok")

    def test_failed_schema_status(self):
        """'failed_schema' status is accepted."""
        JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="failed_schema")

    def test_failed_qa_status(self):
        """'failed_qa' status is accepted."""
        JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="failed_qa")

    def test_failed_endpoint_status(self):
        """'failed_endpoint' status is accepted."""
        JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="failed_endpoint")

    def test_error_status(self):
        """'error' status is accepted."""
        JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="error")

    def test_invalid_status_rejected(self):
        """Unrecognized status raises ValidationError."""
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a", status="bogus")


class TestQAGateValidateSkills:
    """validate_parsed_skills() rejects bad LLM output."""

    @pytest.fixture
    def jd_raw(self):
        return (
            "Looking for a React developer with TypeScript, Kubernetes, "
            "and AWS experience. 5+ years required."
        )

    def test_accepts_clean_skills(self, jd_raw):
        """Clean technology skill names pass validation."""
        skills = ["React", "TypeScript", "Kubernetes", "AWS"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert len(cleaned) == 4
        assert errors == []

    def test_rejects_too_long_skill(self, jd_raw):
        """Skills longer than 80 characters are rejected."""
        skills = ["React", "A" * 81, "TypeScript"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert "React" in cleaned
        assert "TypeScript" in cleaned
        assert "A" * 81 not in cleaned
        assert any("too long" in e for e in errors)

    def test_rejects_sentence_like_skill(self, jd_raw):
        """Sentence-like skills (starts with verb, 4+ words) are rejected."""
        skills = [
            "React",
            "Work with cross-functional teams to deliver projects",
            "TypeScript",
        ]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert "React" in cleaned
        assert "TypeScript" in cleaned
        assert "Work with cross-functional teams" not in cleaned
        assert any("sentence" in e.lower() for e in errors)

    def test_rejects_stopword_only_skill(self, jd_raw):
        """Skills that are only stopwords are rejected."""
        skills = ["React", "the", "your", "Kubernetes", "can", "will"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert "React" in cleaned
        assert "Kubernetes" in cleaned
        assert any("stopword" in e.lower() for e in errors)

    def test_accepts_skill_where_words_appear_in_raw(self, jd_raw):
        """Multi-word skills pass if individual words appear in jd_raw (word-level match)."""
        skills = ["Experience with RESTful APIs", "Security Rules"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        # "Experience with RESTful APIs": "experience" IS in jd_raw → passes
        # "Security Rules": neither word is in jd_raw → fails
        assert len(cleaned) == 1
        assert cleaned[0] == "Experience with RESTful APIs"

    def test_accepts_skill_with_partial_word_match(self):
        """Skill passes if any word (≥3 chars) of the skill appears in jd_raw."""
        jd = "We need a developer with RESTful API and GraphQL experience"
        skills = ["Experience with RESTful APIs", "REST API design"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        # Both pass: "experience" and "REST" (from RESTful) appear in jd
        assert len(cleaned) == 2

    def test_rejects_wholly_hallucinated_skill(self):
        """Completely hallucinated skill (no words appear in jd_raw) is rejected."""
        jd = "Python developer needed for backend work"
        skills = ["COBOL", "Mainframe"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert len(cleaned) == 0
        assert any("not found" in e.lower() for e in errors)

    def test_deduplicates_canonical_names(self, jd_raw):
        """Same skill in different cases is deduplicated, keeping the canonical form."""
        skills = ["React", "react", "REACT"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert len(cleaned) == 1
        assert cleaned[0] == "React"

    def test_deduplicates_variations(self, jd_raw):
        """Variations like 'kubernetes', 'Kubernetes', and 'K8s' are deduped to canonical."""
        skills = ["Kubernetes", "kubernetes", "K8s"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert len(cleaned) == 1  # all map to canonical 'kubernetes'
        assert cleaned[0].lower() == "kubernetes"

    def test_deduplicates_with_skill_abbreviations(self, jd_raw):
        """Normalization-aware dedup: 'ml' and 'machine learning' dedup."""
        jd = "machine learning engineer with ML and NLP experience"
        skills = ["machine learning", "ml", "nlp"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        # ml and machine learning should be deduped
        cleaned_lower = [s.lower() for s in cleaned]
        # At most one of 'ml'/'machine learning'
        assert not ("ml" in cleaned_lower and "machine learning" in cleaned_lower)

    def test_short_acceptable_name(self, jd_raw):
        """Short but valid tech names (C#, Go, R) pass if found in JD text."""
        jd = "Go developer with C# and R experience"
        skills = ["Go", "C#", "R"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert "Go" in cleaned
        assert "C#" in cleaned
        assert errors == []

    def test_empty_skills_list_valid(self, jd_raw):
        """Empty skills list passes validation with no errors."""
        cleaned, errors = validate_parsed_skills([], jd_raw)
        assert cleaned == []
        assert errors == []

    def test_session_token_fails_qa(self, jd_raw):
        """'multiple projects' or generic session tokens fail QA."""
        skills = ["React", "multiple projects simultaneously"]
        cleaned, errors = validate_parsed_skills(skills, jd_raw)
        assert "multiple projects simultaneously" not in cleaned

    def test_skill_with_parenthetical(self, jd_raw):
        """Skill with parenthetical detail gets the core term extracted."""
        jd = "React (with hooks) and Node.js experience"
        skills = ["React (with hooks)", "Node.js"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert "React" in cleaned  # parenthetical stripped
        assert "Node.js" in cleaned

    # ---- short tech token matching ----

    def test_ai_skill_passes_when_ai_in_jd(self):
        """'ai' should pass QA when AI appears in the JD text.
        It gets canonicalized to 'artificial intelligence'."""
        jd = "Looking for an AI/ML engineer with GenAI experience"
        skills = ["ai"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        # ai canonicalizes to "artificial intelligence"
        cleaned_lower = [s.lower() for s in cleaned]
        assert "artificial intelligence" in cleaned_lower or "ai" in cleaned_lower
        assert not any("not found" in e.lower() for e in errors)

    def test_ml_skill_passes_when_ml_in_jd(self):
        """'ml' should pass QA when ML appears in the JD text."""
        jd = "Machine Learning and ML experience required"
        skills = ["ml"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any(s.lower() == "ml" or s.lower() == "machine learning" for s in cleaned)

    def test_ui_skill_passes_when_ui_in_jd(self):
        """'ui' should pass QA when UI appears in the JD text."""
        jd = "UI/UX designer needed"
        skills = ["ui"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any(s.lower() == "ui" for s in cleaned)

    def test_c_skill_passes_when_c_in_jd(self):
        """'c' should pass QA when C programming appears in the JD."""
        jd = "C programmer with systems experience"
        skills = ["c"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any(s.lower() == "c" for s in cleaned)

    def test_cplusplus_skill_passes(self):
        """'c++' should pass QA when C++ appears in the JD."""
        jd = "C++ developer needed for game engine"
        skills = ["c++"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any("c++" in s.lower() for s in cleaned)

    # ---- alias / normalized matching ----

    def test_cybersecurity_matches_cyber_security_in_jd(self):
        """'cybersecurity' should match when JD says 'cyber security'."""
        jd = "Must have experience in cyber security and threat analysis"
        skills = ["cybersecurity"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any("cybersecurity" in s.lower() for s in cleaned)

    def test_cicd_matches_cicd_in_jd(self):
        """'ci/cd' should match when JD says 'CICD pipeline'."""
        jd = "Experience with CICD pipeline and Jenkins"
        skills = ["ci/cd"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any("ci/cd" in s.lower() or "cicd" in s.lower() for s in cleaned)

    def test_nodejs_matches_node_js_in_jd(self):
        """'node.js' should match when JD says 'Node.js'."""
        jd = "Node.js backend developer needed"
        skills = ["Node.js"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any("node" in s.lower() for s in cleaned)

    # ---- debug trace for failed skills ----

    def test_qa_error_includes_skill_name(self):
        """QA error messages should include the skill that was rejected."""
        jd = "Python developer needed"
        skills = ["COBOL"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert any("cobol" in e.lower() for e in errors)

    def test_higher_owned_still_fails_qa(self):
        """'higher owned' should still fail QA (it's a hallucinated fragment)."""
        jd = "Senior engineer who owned higher-quality deliverables"
        skills = ["higher owned"]
        cleaned, errors = validate_parsed_skills(skills, jd)
        assert "higher owned" not in [s.lower() for s in cleaned]
        assert len(errors) > 0
    def test_extracts_from_code_block(self):
        """_extract_json_from_text handles ```json ... ``` blocks."""
        text = "Some text\n```json\n{\"job_title\": \"Engineer\"}\n```\nmore text"
        result = _extract_json_from_text(text)
        assert result == {"job_title": "Engineer"}

    def test_extracts_raw_json(self):
        """_extract_json_from_text handles raw JSON with trailing text."""
        text = '{"job_title": "Engineer", "required_skills": ["go"]}\nSome reasoning...'
        result = _extract_json_from_text(text)
        assert result["job_title"] == "Engineer"
        assert result["required_skills"] == ["go"]

    def test_returns_none_for_no_json(self):
        """Returns None when no JSON is found."""
        result = _extract_json_from_text("No JSON here at all")
        assert result is None
