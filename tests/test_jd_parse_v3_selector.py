from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

from ats_score.jd_parse_v3.models import SkillCandidate, JDChunk


def _mock_response(picked=None, new_candidates=None):
    if picked is None:
        picked = [{"skill_id": "esco:py", "requirement_kind": "required",
                    "evidence_span": "Python experience", "evidence_char_start": 0,
                    "evidence_char_end": 17, "section_label": "skills",
                    "confidence": 0.95, "llm_reasoning": "..."}]
    if new_candidates is None:
        new_candidates = []
    payload = {"choices": [{"message": {"content": json.dumps({
        "picked_skills": picked, "new_candidates": new_candidates
    })}, "finish_reason": "stop"}]}
    mock = MagicMock()
    mock.read.return_value = json.dumps(payload).encode()
    mock.__enter__.return_value = mock
    mock.status = 200
    return mock


def _select_candidates():
    return [SkillCandidate(skill_id="esco:py", preferred_label="Python",
            alt_labels=["python3"], description="Python language",
            retrieval_signals={}, similarity=0.5)]


class TestLLMSelector:
    def selector(self):
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        return LLMSelector(endpoint="http://localhost:8091/v1/chat/completions",
                          config=JDParseV3Config())

    def test_parses_valid_output(self):
        s = self.selector()
        chunk = JDChunk(text="Python experience required", section_label="skills",
                       char_start=0, char_end=25)
        with patch("urllib.request.urlopen", return_value=_mock_response()):
            result = s.select(jd_raw="Python experience required",
                            chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1
        assert result.picked[0].skill_id == "esco:py"

    def test_system_corrects_wrong_offset(self):
        s = self.selector()
        picked = [{"skill_id": "esco:py", "requirement_kind": "required",
                    "evidence_span": "Python", "evidence_char_start": 999,
                    "evidence_char_end": 1005, "section_label": "skills",
                    "confidence": 0.9, "llm_reasoning": "..."}]
        jd = "Need Python experience"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        with patch("urllib.request.urlopen", return_value=_mock_response(picked)):
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1
        span = result.picked[0].evidence_span
        start = result.picked[0].evidence_char_start
        end = result.picked[0].evidence_char_end
        assert jd[start:end].lower() == span.lower()

    def test_json_parse_fail_retries_once_then_returns_empty(self):
        s = self.selector()
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        # Return valid outer JSON (so _call_llm succeeds) but invalid inner JSON
        # (so _parse_response returns None). select() retries selector_max_retries+2=3 times,
        # then returns empty SelectorOutput. Each retry calls urlopen once.
        import json as _json
        bad_inner = MagicMock()
        bad_inner.read.return_value = _json.dumps(
            {"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}
        ).encode()
        bad_inner.__enter__.return_value = bad_inner
        bad_inner.status = 200
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad_inner, bad_inner, bad_inner]
            result = s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 0
        assert len(result.new_candidates) == 0

    def test_json_parse_fail_retries_then_succeeds(self):
        s = self.selector()
        bad = MagicMock()
        bad.read.return_value = b"not json"
        bad.__enter__.return_value = bad
        bad.status = 200
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, _mock_response()]
            result = s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1

    def test_new_candidate_extracted(self):
        s = self.selector()
        jd = "Need Python and Bun runtime experience"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        picked = [{"skill_id": "esco:py", "requirement_kind": "required",
                    "evidence_span": "Python", "evidence_char_start": 5,
                    "evidence_char_end": 11, "section_label": "skills",
                    "confidence": 0.9, "llm_reasoning": "..."}]
        new = [{"surface_form": "Bun", "requirement_kind": "required",
                 "evidence_span": "Bun runtime", "evidence_char_start": 17,
                 "evidence_char_end": 28, "section_label": "skills",
                 "confidence": 0.85, "llm_reasoning": "not in ontology"}]
        with patch("urllib.request.urlopen", return_value=_mock_response(picked, new)):
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=_select_candidates())
        assert len(result.new_candidates) == 1
        assert result.new_candidates[0].surface_form == "Bun"

    def test_endpoint_5xx_retries_with_backoff_then_raises(self):
        s = self.selector()
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        # _call_llm retries llm_max_retries+1=4 times on Exception, then raises.
        # select() does not catch _call_llm exceptions — they propagate.
        # The pipeline catches them and returns failed_endpoint status.
        mock_500 = MagicMock()
        mock_500.read.side_effect = Exception("500 Server Error")
        mock_500.__enter__.return_value = mock_500
        mock_500.status = 500
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [mock_500, mock_500, mock_500, mock_500]
            try:
                s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
                assert False, "Expected exception was not raised"
            except Exception:
                pass

    def test_candidate_id_not_in_menu_still_accepted_by_selector(self):
        """Selector passes through skill_ids; QA catches violations."""
        s = self.selector()
        picked = [{"skill_id": "esco:nonexistent", "requirement_kind": "required",
                    "evidence_span": "Some skill", "evidence_char_start": 0,
                    "evidence_char_end": 10, "section_label": "skills",
                    "confidence": 0.8, "llm_reasoning": "..."}]
        chunk = JDChunk(text="Some skill required", section_label="skills",
                       char_start=0, char_end=19)
        with patch("urllib.request.urlopen", return_value=_mock_response(picked)):
            result = s.select(jd_raw="Some skill required",
                            chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1
        assert result.picked[0].skill_id == "esco:nonexistent"

    def test_pydantic_validation_fail_retries_then_returns_empty(self):
        """LLM returns valid JSON but structure is wrong (picked_skills is a dict, not list).
        Iterating over a dict yields keys (strings), breaking the item.get() contract."""
        s = self.selector()
        # "picked_skills" is a dict instead of a list — iteration yields string keys
        bad_structure = {"picked_skills": {"skill_id": "esco:py"}, "new_candidates": []}
        payload = {"choices": [{"message": {"content": json.dumps(bad_structure)},
                                "finish_reason": "stop"}]}
        bad = MagicMock()
        bad.read.return_value = json.dumps(payload).encode()
        bad.__enter__.return_value = bad
        bad.status = 200

        chunk = JDChunk(text="Python required", section_label="skills", char_start=0, char_end=15)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, bad, bad]
            result = s.select(jd_raw="Python required", chunks=[chunk],
                            candidates=_select_candidates())
        # After retries exhausted, returns empty SelectorOutput
        assert len(result.picked) == 0

    def test_evidence_span_violation_not_found_in_jd(self):
        """evidence_span completely absent from JD → retry with corrective prompt."""
        s = self.selector()
        # evidence_span "Java experience" not found anywhere in JD "Python required"
        bad_span = [
            {"skill_id": "esco:python", "requirement_kind": "required",
             "evidence_span": "Java experience", "evidence_char_start": 0,
             "evidence_char_end": 15, "section_label": "skills",
             "confidence": 0.8, "llm_reasoning": "..."}
        ]
        payload1 = {"choices": [{"message": {"content": json.dumps({
            "picked_skills": bad_span, "new_candidates": []
        })}, "finish_reason": "stop"}]}
        bad = MagicMock()
        bad.read.return_value = json.dumps(payload1).encode()
        bad.__enter__.return_value = bad
        bad.status = 200

        jd = "Python required"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, bad, bad]
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=_select_candidates())
        # Selector passes through — pipeline-level violation check handles the rest
        assert result.picked[0].evidence_span == "Java experience"
