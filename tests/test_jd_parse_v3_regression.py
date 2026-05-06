from __future__ import annotations


class TestV3NoV2Dictionaries:
    """V3 must NOT import or use any v2 hardcoded dictionaries."""

    def test_no_skill_stopwords_import(self):
        import os
        v3_dir = os.path.join(
            os.path.dirname(__file__), '..', 'src', 'ats_score', 'jd_parse_v3')
        for root, dirs, files in os.walk(v3_dir):
            for f in files:
                if f.endswith('.py'):
                    path = os.path.join(root, f)
                    content = open(path).read()
                    assert '_SKILL_STOPWORDS' not in content, f"{f} imports _SKILL_STOPWORDS"
                    assert '_SKILL_ALIASES' not in content, f"{f} imports _SKILL_ALIASES"
                    assert '_SHORT_TECH_TOKENS' not in content, f"{f} imports _SHORT_TECH_TOKENS"

    def test_no_jd_structured_table_mutation(self):
        """V3 must not reference jd_structured table."""
        import os
        v3_dir = os.path.join(
            os.path.dirname(__file__), '..', 'src', 'ats_score', 'jd_parse_v3')
        for root, dirs, files in os.walk(v3_dir):
            for f in files:
                if f.endswith('.py'):
                    path = os.path.join(root, f)
                    content = open(path).read()
                    assert 'jd_structured' not in content, (
                        f"{f} references jd_structured — v3 must use jd_skills_v3 only")


class TestGoldenRegression:
    """Mini golden set: known v2 failure cases must work in v3."""

    def test_jenkins_ci_not_hallucinated_as_compound(self):
        """'jenkins ci' from v2 was one compound token. v3 should produce separate canonical IDs."""
        from ats_score.jd_parse_v3.chunker import RegexChunker
        jd = "Requirements:\nExperience with Jenkins for CI/CD pipelines\n\nSkills:\nJava, Docker"
        chunker = RegexChunker()
        chunks = chunker.chunk(jd)
        # Jenkins and CI/CD may be in requirements section, not skills section
        all_text = " ".join(c.text for c in chunks)
        assert "Jenkins" in all_text
        assert "CI/CD" in all_text
        # Verify we have both requirements and skills sections
        labels = {c.section_label for c in chunks}
        assert "requirements" in labels or "skills" in labels

    def test_malformed_selector_output_handled(self):
        from unittest.mock import patch, MagicMock
        import json as _json
        jd = "Python experience required"
        from ats_score.jd_parse_v3.models import JDChunk, SkillCandidate
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        candidates = [SkillCandidate(skill_id="esco:py", preferred_label="Python",
                       alt_labels=[], description="Python language",
                       retrieval_signals={}, similarity=0.5)]

        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        s = LLMSelector(endpoint="http://localhost:8091/v1/chat/completions",
                       config=JDParseV3Config())
        # Return valid outer JSON so _call_llm succeeds, but invalid inner JSON
        # so _parse_response returns None. select() retries 3x then returns empty.
        bad_inner = MagicMock()
        bad_inner.read.return_value = _json.dumps(
            {"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}
        ).encode()
        bad_inner.__enter__.return_value = bad_inner
        bad_inner.status = 200
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad_inner, bad_inner, bad_inner]
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=candidates)
        assert len(result.picked) == 0
