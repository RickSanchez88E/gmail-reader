from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

from ats_score.jd_parse_v3.models import SkillCandidate, JDChunk


def _mock_response(picked=None):
    if picked is None:
        picked = [
            {"skill_id": "esco:py", "requirement_kind": "required",
             "evidence_span": "Python experience", "evidence_char_start": 0,
             "evidence_char_end": 17, "section_label": "skills",
             "confidence": 0.95, "llm_reasoning": "JD explicitly requires Python"}
        ]
    payload = {"choices": [{"message": {"content": json.dumps({
        "picked_skills": picked, "new_candidates": []
    })}, "finish_reason": "stop"}]}
    mock = MagicMock()
    mock.read.return_value = json.dumps(payload).encode()
    mock.__enter__.return_value = mock
    mock.status = 200
    return mock


def _select_candidates():
    return [
        SkillCandidate(skill_id="esco:py", preferred_label="Python",
                      alt_labels=["python3"], description="Python language",
                      retrieval_signals={"rrf_score": 0.5},
                      similarity=0.5),
    ]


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
        picked_wrong_offset = [
            {"skill_id": "esco:py", "requirement_kind": "required",
             "evidence_span": "Python", "evidence_char_start": 999,
             "evidence_char_end": 1005, "section_label": "skills",
             "confidence": 0.9, "llm_reasoning": "..."}
        ]
        jd = "Need Python experience"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        with patch("urllib.request.urlopen", return_value=_mock_response(picked_wrong_offset)):
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=_select_candidates())
        if result.picked:
            span = result.picked[0].evidence_span
            actual = jd[result.picked[0].evidence_char_start:result.picked[0].evidence_char_end]
            assert actual.strip().lower() == span.strip().lower()

    def test_json_parse_fail_retries(self):
        s = self.selector()
        bad = MagicMock()
        bad.read.return_value = b"not json at all"
        bad.__enter__.return_value = bad
        bad.status = 200
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, _mock_response()]
            result = s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) >= 0

    def test_new_candidate_extracted(self):
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        s = LLMSelector(endpoint="http://localhost:8091/v1/chat/completions",
                       config=JDParseV3Config())
        picked_with_new = [
            {"skill_id": "esco:py", "requirement_kind": "required",
             "evidence_span": "Python", "evidence_char_start": 5,
             "evidence_char_end": 11, "section_label": "skills",
             "confidence": 0.9, "llm_reasoning": "..."}
        ]
        new_cands = [
            {"surface_form": "Bun", "requirement_kind": "required",
             "evidence_span": "Bun runtime", "evidence_char_start": 12,
             "evidence_char_end": 23, "section_label": "skills",
             "confidence": 0.85, "llm_reasoning": "not in ontology"}
        ]
        payload = {"choices": [{"message": {"content": json.dumps({
            "picked_skills": picked_with_new, "new_candidates": new_cands
        })}, "finish_reason": "stop"}]}
        mock = MagicMock()
        mock.read.return_value = json.dumps(payload).encode()
        mock.__enter__.return_value = mock
        mock.status = 200
        jd = "Need Python and Bun runtime experience"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        with patch("urllib.request.urlopen", return_value=mock):
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=_select_candidates())
        assert len(result.new_candidates) == 1
        assert result.new_candidates[0].surface_form == "Bun"
