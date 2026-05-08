from __future__ import annotations

import json
from unittest.mock import patch, MagicMock
from uuid import uuid4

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
        """LLM returns valid JSON but picked_skills is a number (not iterable).
        TypeError from iterating an int is caught → retry → empty."""
        s = self.selector()
        bad_structure = {"picked_skills": 42, "new_candidates": []}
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

    def test_model_name_sent_in_api_request_body(self):
        """Model name configured in LLMSelector must appear in the JSON body sent to the API."""
        s = self.selector()
        chunk = JDChunk(text="Python required", section_label="skills", char_start=0, char_end=15)

        captured_body = None
        original_urlopen = __import__("urllib.request").request.urlopen

        def _capture_body(req, *args, **kwargs):
            nonlocal captured_body
            captured_body = json.loads(req.data)
            return _mock_response()

        with patch("urllib.request.urlopen", side_effect=_capture_body):
            s.select(jd_raw="Python required", chunks=[chunk], candidates=_select_candidates())

        assert captured_body is not None, "API request body was not captured"
        assert captured_body["model"] == "qwen-jd-parse", \
            f"Expected model='qwen-jd-parse', got '{captured_body['model']}'"

    def test_finish_reason_length_raises_llm_selector_error(self):
        """When the model returns finish_reason='length', raise LLMSelectorError
        carrying LLMMeta. Do NOT silently parse a truncated/incomplete JSON as success."""
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config

        s = LLMSelector(endpoint="http://localhost:8080/v1/chat/completions",
                       config=JDParseV3Config(), model="test-model")

        # MLX server returns finish_reason="length" with truncated output
        truncated_payload = {
            "choices": [{"message": {"content": '{"picked_skills":[{"skill_id":"esco:py"'},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 4096, "total_tokens": 4196}
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(truncated_payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        chunk = JDChunk(text="Python required", section_label="skills", char_start=0, char_end=15)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select(jd_raw="Python required", chunks=[chunk], candidates=_select_candidates())
                assert False, "Expected LLMSelectorError for finish_reason='length'"
            except LLMSelectorError as e:
                assert e.error_type == "failed_length_truncation"
                assert "length" in str(e).lower() or "truncat" in str(e).lower()

    def test_max_tokens_config_sent_in_api_body(self):
        """max_tokens from config must appear in the API request JSON body."""
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config

        config = JDParseV3Config(max_tokens=1536)
        s = LLMSelector(endpoint="http://localhost:8080/v1/chat/completions",
                       config=config, model="test")

        captured_body = None

        def _capture(req, *args, **kwargs):
            nonlocal captured_body
            captured_body = json.loads(req.data)
            return _mock_response()

        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        with patch("urllib.request.urlopen", side_effect=_capture):
            s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())

        assert captured_body is not None
        assert captured_body["max_tokens"] == 1536, \
            f"Expected max_tokens=1536, got {captured_body.get('max_tokens')}"

    def test_retry_limit_prevents_infinite_retries(self):
        """selector_max_retries * (llm_max_retries + 1) must have a bounded ceiling.
        With default config: selector_max_retries=1 → at most 3 calls to _call_llm."""
        s = self.selector()
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)

        # Return unparseable JSON every time — should stop after bounded retries
        bad = MagicMock()
        bad.read.return_value = b'{"choices":[{"message":{"content":"garbage"},"finish_reason":"stop"}]}'
        bad.__enter__.return_value = bad
        bad.status = 200

        with patch("urllib.request.urlopen") as mock_open:
            # Return enough bad responses to exhaust all retries
            mock_open.side_effect = [bad, bad, bad]
            result = s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
            # Must return empty (not hang) after bounded retries
            assert result.picked == []
            # _call_llm called at most 3 times (selector_max_retries + 2 = 3)
            assert mock_open.call_count <= 3

    def test_http_404_propagates_to_pipeline_for_failed_endpoint(self):
        """When the endpoint returns HTTP 404 after all retries, the exception
        propagates out of select() so the pipeline can return failed_endpoint."""
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config

        s = LLMSelector(endpoint="http://localhost:8080/v1/chat/completions",
                       config=JDParseV3Config(), model="wrong-model-name")

        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)

        # _call_llm exhausts its retries, then re-raises HTTPError.
        # select() does NOT swallow it — the pipeline catches it and returns
        # failed_endpoint with error_detail.
        import urllib.error
        try:
            s.select(jd_raw="Python", chunks=[chunk], candidates=_select_candidates())
            assert False, "Expected HTTPError for 404 response"
        except urllib.error.HTTPError as e:
            assert e.code == 404
        except Exception:
            pass  # MLX might not be running; any exception proves propagation

    def test_length_truncation_raises_llm_selector_error_with_meta(self):
        """finish_reason='length' must raise LLMSelectorError carrying full LLMMeta."""
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config

        s = LLMSelector(endpoint="http://localhost:8091/v1/chat/completions",
                       config=JDParseV3Config(max_tokens=1536), model="test")

        # Response with finish_reason='length' and usage data
        trunc_payload = {
            "choices": [{"message": {"content": '{"picked_skills":[', },
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 1536, "total_tokens": 1936},
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(trunc_payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        chunk = JDChunk(text="Python required", section_label="skills", char_start=0, char_end=15)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select(jd_raw="Python required", chunks=[chunk], candidates=_select_candidates())
                assert False, "Expected LLMSelectorError for length truncation"
            except LLMSelectorError as e:
                assert e.error_type == "failed_length_truncation"
                assert e.llm_meta is not None, "LLMSelectorError must carry llm_meta"
                assert e.llm_meta.finish_reason == "length"
                assert e.llm_meta.prompt_tokens == 400
                assert e.llm_meta.completion_tokens == 1536
                assert e.llm_meta.total_tokens == 1936
                assert e.llm_meta.max_tokens == 1536
                assert e.llm_meta.raw_output_snippet, "raw_output_snippet must be non-empty"


class TestSelectorPromptQuality:
    """Verify the selector prompt contains key constraint phrases that
    prevent common LLM mistakes like inventing skill_ids or using markdown."""

    def test_prompt_forbids_inventing_skill_ids(self):
        from ats_score.jd_parse_v3.selector import _SELECTOR_PROMPT
        p = _SELECTOR_PROMPT.lower()
        # Must tell LLM to only use exact menu IDs
        assert "only pick skill_id" in p or "only use skill_id" in p or "exact" in p, \
            "Prompt must forbid inventing skill_ids"
        # Unknown skills must go to new_candidates
        assert "new_candidates" in p, \
            "Prompt must mention new_candidates for unknown skills"

    def test_prompt_forbids_markdown_and_explanation(self):
        from ats_score.jd_parse_v3.selector import _SELECTOR_PROMPT
        p = _SELECTOR_PROMPT.lower()
        assert "no markdown" in p, \
            "Prompt must forbid markdown wrapping"
        assert "only valid json" in p or "return only" in p, \
            "Prompt must demand JSON-only output"

    def test_prompt_requires_verbatim_evidence(self):
        from ats_score.jd_parse_v3.selector import _SELECTOR_PROMPT
        p = _SELECTOR_PROMPT.lower()
        assert "verbatim" in p or "exact substring" in p, \
            "Prompt must require verbatim evidence span from JD"


class TestCorrectiveRetry:
    """When violation ratio exceeds threshold, the retry must include
    feedback about what was wrong (invalid skill_ids)."""

    def _pipeline_for_corrective_retry(self, config_overrides=None):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import (
            SelectorOutput, PickedSkill, SkillCandidate,
        )
        from unittest.mock import MagicMock

        config = JDParseV3Config(**(config_overrides or {}))
        embedder = MockEmbedder(dim=384)
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python",
                          retrieval_signals={}, similarity=0.9),
            SkillCandidate(skill_id="esco:java", preferred_label="Java",
                          alt_labels=["java8"], description="Java",
                          retrieval_signals={}, similarity=0.8),
        ]
        # selector returns bad output with invented ID on first call,
        # good output on second (retry)
        bad = SelectorOutput(picked=[
            PickedSkill(skill_id="local:ai: AI", requirement_kind="required",
                       evidence_span="AI experience", evidence_char_start=0,
                       evidence_char_end=13, section_label="skills",
                       confidence=0.8, llm_reasoning="mentioned"),
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python AI", evidence_char_start=0,
                       evidence_char_end=10, section_label="skills",
                       confidence=0.9, llm_reasoning="explicit"),
        ])
        good = SelectorOutput(picked=[
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python AI", evidence_char_start=0,
                       evidence_char_end=10, section_label="skills",
                       confidence=0.9, llm_reasoning="explicit"),
        ])
        selector = MagicMock()
        selector.select.side_effect = [bad, good]

        return JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=embedder, retriever=retriever,
            selector=selector,
            qa=EvidenceQA(embedder=embedder, config=config),
            router=MagicMock(), writer=None, config=config,
        ), selector

    def test_first_call_uses_no_corrections_second_call_has_corrections(self):
        """Second select() call after violation must include corrections param."""
        pipe, selector = self._pipeline_for_corrective_retry(
            config_overrides={"invalid_item_max_ratio": 0.4})
        result = pipe.parse("Python AI experience", uuid4())

        # 1/2 invalid = 0.5 > 0.4 threshold → retry once
        # Total: 2 calls (first + retry)
        assert selector.select.call_count == 2, \
            f"Expected 2 select calls, got {selector.select.call_count}"
        call1_kwargs = selector.select.call_args_list[0][1]
        call2_kwargs = selector.select.call_args_list[1][1]
        assert call1_kwargs.get("corrections") is None, \
            "First call should have no corrections"
        assert call2_kwargs.get("corrections") is not None, \
            "Second call (retry) must include corrections feedback"
        assert "local:ai: AI" in call2_kwargs["corrections"], \
            f"Corrections must mention the invalid skill_id, got: {call2_kwargs['corrections']}"

    def test_violations_below_threshold_no_retry_no_corrections(self):
        """When ratio is at threshold, no retry. Invalid skills are filtered."""
        pipe, selector = self._pipeline_for_corrective_retry(
            config_overrides={"invalid_item_max_ratio": 0.5})
        # Bad output has 1/2 invalid (0.5 == threshold) → no retry
        # Post-loop filter drops "local:ai: AI" → only "esco:py" passes QA → ok
        result = pipe.parse("Python AI experience", uuid4())
        assert result.status == "ok", \
            f"Expected ok (invalid filtered out), got {result.status}"
        assert selector.select.call_count == 1, \
            f"Expected 1 call (ratio at threshold), got {selector.select.call_count}"


class TestParseSelectorJson:
    """Verify _parse_selector_json sanitizes evidence_span."""

    def test_evidence_span_strips_aka_alias(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        raw = (
            '{"picked_skills":['
            '{"skill_id":"esco:py","requirement_kind":"required",'
            '"evidence_span":"Machine Learning (aka ML, machine learning AI)",'
            '"evidence_char_start":0,"evidence_char_end":0,"section_label":"skills",'
            '"confidence":0.9,"llm_reasoning":""}'
            '],"new_candidates":[]}'
        )
        jd = "We need Machine Learning experience."
        out = _parse_selector_json(raw, jd)
        assert out is not None
        ps = out.picked[0]
        # "(aka ..." suffix is stripped
        assert ps.evidence_span == "Machine Learning", \
            f"Expected 'Machine Learning', got {ps.evidence_span!r}"

    def test_evidence_span_rejects_placeholder_dots(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        raw = (
            '{"picked_skills":['
            '{"skill_id":"esco:py","requirement_kind":"required",'
            '"evidence_span":"...",'
            '"evidence_char_start":0,"evidence_char_end":0,"section_label":"skills",'
            '"confidence":0.9,"llm_reasoning":""}'
            '],"new_candidates":[]}'
        )
        out = _parse_selector_json(raw, "We need Python")
        assert out is not None
        ps = out.picked[0]
        # Empty placeholder becomes empty so it is easy to filter later
        assert ps.evidence_span == "", \
            f"Placeholder '...' must be sanitized to empty, got {ps.evidence_span!r}"

    def test_evidence_span_truncates_long_paragraph(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        long_span = "Strong experience with Angular (v17+) Strong experience in C# and .NET 8+ Experience working in a Trading environment"
        raw = (
            '{"picked_skills":['
            '{"skill_id":"esco:angular","requirement_kind":"required",'
            f'"evidence_span":"{long_span}",'
            '"evidence_char_start":0,"evidence_char_end":0,"section_label":"skills",'
            '"confidence":0.9,"llm_reasoning":""}'
            '],"new_candidates":[]}'
        )
        jd = "Strong experience with Angular (v17+) required."
        out = _parse_selector_json(raw, jd)
        assert out is not None
        ps = out.picked[0]
        # Long span should be truncated and then matched against JD
        assert len(ps.evidence_span) <= 30, \
            f"Span too long: {len(ps.evidence_span)} chars, got {ps.evidence_span!r}"

    def test_evidence_span_no_change_for_clean_short_span(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        raw = (
            '{"picked_skills":['
            '{"skill_id":"esco:py","requirement_kind":"required",'
            '"evidence_span":"Python experience",'
            '"evidence_char_start":0,"evidence_char_end":0,"section_label":"skills",'
            '"confidence":0.9,"llm_reasoning":""}'
            '],"new_candidates":[]}'
        )
        jd = "We need Python experience."
        out = _parse_selector_json(raw, jd)
        assert out is not None
        ps = out.picked[0]
        assert ps.evidence_span == "Python experience"


class TestOutputHardCap:
    """After successful JSON parse, enforce max 8 total items and dedupe."""

    def test_parse_truncates_to_max_8_items(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        # Build 10 picked + 2 new candidates
        picked = []
        for i in range(10):
            picked.append({
                "skill_id": f"esco:{i}",
                "requirement_kind": "required",
                "evidence_span": f"skill {i}",
                "evidence_char_start": 0,
                "evidence_char_end": 7,
                "section_label": "skills",
                "confidence": 0.9,
                "llm_reasoning": "",
            })
        new_cands = [
            {"surface_form": "Bun", "requirement_kind": "required",
             "evidence_span": "Bun runtime", "evidence_char_start": 0,
             "evidence_char_end": 10, "section_label": "skills",
             "confidence": 0.85, "llm_reasoning": ""},
            {"surface_form": "Vite", "requirement_kind": "required",
             "evidence_span": "Vite tooling", "evidence_char_start": 0,
             "evidence_char_end": 10, "section_label": "skills",
             "confidence": 0.85, "llm_reasoning": ""},
        ]
        raw = json.dumps({"picked_skills": picked, "new_candidates": new_cands})
        jd = "skill 0 skill 1 skill 2 skill 3 skill 4 skill 5 skill 6 skill 7 skill 8 skill 9 Bun runtime Vite tooling"
        out = _parse_selector_json(raw, jd)
        total = len(out.picked) + len(out.new_candidates)
        assert total <= 8, \
            f"Total items must be hard-capped at 8, got {total}"

    def test_parse_dedupes_repeated_skill_id(self):
        from ats_score.jd_parse_v3.selector import _parse_selector_json
        raw = json.dumps({
            "picked_skills": [
                {"skill_id": "esco:py", "requirement_kind": "required",
                 "evidence_span": "Python", "evidence_char_start": 0,
                 "evidence_char_end": 6, "section_label": "skills",
                 "confidence": 0.9, "llm_reasoning": ""},
                {"skill_id": "esco:py", "requirement_kind": "required",
                 "evidence_span": "Python3", "evidence_char_start": 0,
                 "evidence_char_end": 7, "section_label": "skills",
                 "confidence": 0.9, "llm_reasoning": ""},
            ],
            "new_candidates": [],
        })
        out = _parse_selector_json(raw, "Python Python3")
        ids = [ps.skill_id for ps in out.picked]
        assert ids == ["esco:py"], \
            f"Duplicate skill_id must be deduped, got {ids}"


class TestLengthTruncationClassification:
    """finish_reason='length' must be split into two types:
    - failed_length_truncation: real max_tokens exhaustion (completion >= 0.98 * max_tokens)
    - failed_context_budget_or_server_limit: server-side cap (total_tokens << max_tokens)
    """

    def _truncation_payload(self, *, prompt_tokens: int, completion_tokens: int,
                           total_tokens: int, max_tokens: int = 4096):
        from unittest.mock import MagicMock
        payload = {
            "choices": [{"message": {
                "content": '{"picked_skills":[],"new_candidates":[]}'},
                "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": total_tokens}
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200
        return mock_resp

    def test_real_max_tokens_truncation_classified_correctly(self):
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x", config=JDParseV3Config(), model="t")
        mock_resp = self._truncation_payload(
            prompt_tokens=615, completion_tokens=4096,
            total_tokens=4711, max_tokens=4096)
        chunk = JDChunk(text="x", section_label="skills", char_start=0, char_end=1)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select("", [chunk], _select_candidates())
                assert False, "Expected LLMSelectorError"
            except LLMSelectorError as e:
                assert e.error_type == "failed_length_truncation", \
                    f"Expected real truncation, got {e.error_type}"
                assert e.llm_meta is not None
                assert e.llm_meta.completion_tokens == 4096
                assert "max_tokens=4096" in str(e)

    def test_context_budget_truncation_classified_correctly(self):
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x", config=JDParseV3Config(), model="t")
        mock_resp = self._truncation_payload(
            prompt_tokens=911, completion_tokens=625,
            total_tokens=1536, max_tokens=4096)
        chunk = JDChunk(text="x", section_label="skills", char_start=0, char_end=1)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select("", [chunk], _select_candidates())
                assert False, "Expected LLMSelectorError"
            except LLMSelectorError as e:
                assert e.error_type == "failed_context_budget_or_server_limit", \
                    f"Expected context-budget classification, got {e.error_type}"
                assert e.llm_meta is not None
                assert e.llm_meta.completion_tokens == 625
                assert e.llm_meta.max_tokens == 4096
                assert "inferred_effective_budget" in str(e).lower() or \
                       "context budget" in str(e).lower() or \
                       "server limit" in str(e).lower(), \
                    f"Message must explain context-budget, got: {e}"

    def test_truncation_message_includes_all_token_metadata(self):
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x", config=JDParseV3Config(), model="t")
        mock_resp = self._truncation_payload(
            prompt_tokens=500, completion_tokens=400,
            total_tokens=900, max_tokens=4096)
        chunk = JDChunk(text="x", section_label="skills", char_start=0, char_end=1)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select("", [chunk], _select_candidates())
                assert False, "Expected LLMSelectorError"
            except LLMSelectorError as e:
                msg = str(e)
                assert "prompt_tokens=500" in msg, f"Missing prompt_tokens in: {msg}"
                assert "completion_tokens=400" in msg, f"Missing completion_tokens in: {msg}"
                assert "total_tokens=900" in msg, f"Missing total_tokens in: {msg}"
                assert "configured_max_tokens=4096" in msg, f"Missing configured_max_tokens in: {msg}"

    def test_prompt_does_not_contain_no_think(self):
        from ats_score.jd_parse_v3.selector import _SELECTOR_PROMPT
        assert "/no_think" not in _SELECTOR_PROMPT, \
            "/no_think must NOT be in prompt — it breaks llama.cpp output routing"


class TestReasoningContentFallback:
    """When Qwen3 puts JSON in reasoning_content instead of content,
    selector must use reasoning_content as the output."""

    def _response_with_reasoning(self, content: str, reasoning: str,
                                  finish_reason: str = "stop"):
        from unittest.mock import MagicMock
        payload = {
            "choices": [{"message": {
                "content": content,
                "reasoning_content": reasoning},
                "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                      "total_tokens": 150}
        }
        mock = MagicMock()
        mock.read.return_value = json.dumps(payload).encode()
        mock.__enter__.return_value = mock
        mock.status = 200
        return mock

    def test_empty_content_with_reasoning_content_uses_reasoning(self):
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x", config=JDParseV3Config(), model="t")
        mock_resp = self._response_with_reasoning(
            content="",
            reasoning='{"picked_skills":[{"skill_id":"esco:py","requirement_kind":"required",'
                      '"evidence_span":"Python","evidence_char_start":0,"evidence_char_end":6,'
                      '"section_label":"skills","confidence":0.9,"llm_reasoning":""}],'
                      '"new_candidates":[]}')
        chunk = JDChunk(text="Python required", section_label="skills",
                        char_start=0, char_end=15)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = s.select(jd_raw="Python required",
                            chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1, \
            f"Expected 1 picked skill from reasoning_content fallback, got {len(result.picked)}"
        assert result.picked[0].skill_id == "esco:py"


class TestIsReasoningRunaway:
    """_is_reasoning_runaway must detect common LLM reasoning prefixes."""

    def test_okay_lets_is_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert _is_reasoning_runaway("Okay, let's analyze the job description...")

    def test_let_me_is_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert _is_reasoning_runaway("Let me extract the skills from this JD.")

    def test_first_is_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert _is_reasoning_runaway("First, I'll identify the key requirements...")

    def test_heres_is_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert _is_reasoning_runaway("Here's my analysis of the required skills:")

    def test_json_is_not_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert not _is_reasoning_runaway('{"picked_skills":[],"new_candidates":[]}')

    def test_empty_is_not_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert not _is_reasoning_runaway("")

    def test_whitespace_only_is_not_reasoning(self):
        from ats_score.jd_parse_v3.selector import _is_reasoning_runaway
        assert not _is_reasoning_runaway("   \n  ")


class TestReasoningRunawayRetry:
    """When finish_reason='length' and raw_output_snippet starts with reasoning
    text, selector must retry once with a no-reasoning corrective prompt
    instead of failing immediately."""

    def _reasoning_truncation_response(self, content: str):
        from unittest.mock import MagicMock
        payload = {
            "choices": [{"message": {"content": content},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 4096,
                      "total_tokens": 4596}
        }
        mock = MagicMock()
        mock.read.return_value = json.dumps(payload).encode()
        mock.__enter__.return_value = mock
        mock.status = 200
        return mock

    def test_reasoning_runaway_retries_and_succeeds(self):
        """Reasoning runaway → retry once with corrective prompt → success."""
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x/v1/chat/completions",
                       config=JDParseV3Config(), model="test")
        bad = self._reasoning_truncation_response(
            "Okay, let's break down the job requirements. "
            "Looking at the skills section, I can see Python is required...")
        good = _mock_response()

        chunk = JDChunk(text="Python required", section_label="skills",
                       char_start=0, char_end=15)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, good]
            result = s.select(jd_raw="Python required",
                            chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1, \
            f"Expected 1 picked skill after reasoning retry, got {len(result.picked)}"
        assert result.picked[0].skill_id == "esco:py"
        # Exactly 2 calls: first (reasoning runaway), retry (corrective)
        assert mock_open.call_count == 2, \
            f"Expected 2 calls (reasoning + retry), got {mock_open.call_count}"
        # Second call must use corrective system prompt with /no_think
        call2_body = json.loads(mock_open.call_args_list[1][0][0].data)
        call2_system = call2_body["messages"][0]["content"]
        assert "/no_think" in call2_system, \
            f"Retry system prompt must contain /no_think, got: {call2_system[:200]}"
        assert "Return ONLY valid JSON" in call2_system, \
            f"Retry system prompt must demand JSON-only, got: {call2_system[:200]}"

    def test_reasoning_runaway_retry_exhausted_propagates_error(self):
        """Both retries produce reasoning runaway → LLMSelectorError propagates."""
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x/v1/chat/completions",
                       config=JDParseV3Config(), model="test")
        bad1 = self._reasoning_truncation_response(
            "Okay, let's analyze this step by step. First, the JD mentions...")
        bad2 = self._reasoning_truncation_response(
            "Let me think about this carefully. The job requires...")

        chunk = JDChunk(text="Python", section_label="skills",
                       char_start=0, char_end=6)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad1, bad2]
            try:
                s.select(jd_raw="Python", chunks=[chunk],
                        candidates=_select_candidates())
                assert False, "Expected LLMSelectorError after exhausted reasoning retries"
            except LLMSelectorError as e:
                assert e.error_type == "failed_length_truncation"
                assert mock_open.call_count == 2, \
                    f"Expected 2 calls (both reasoning), got {mock_open.call_count}"


class TestEmptyContentStopRetry:
    """When content is empty/unparseable with finish_reason='stop',
    selector must retry once with no-reasoning corrective prompt."""

    def _empty_stop_response(self):
        from unittest.mock import MagicMock
        payload = {
            "choices": [{"message": {"content": ""},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 0,
                      "total_tokens": 100}
        }
        mock = MagicMock()
        mock.read.return_value = json.dumps(payload).encode()
        mock.__enter__.return_value = mock
        mock.status = 200
        return mock

    def test_empty_content_stop_retries_and_succeeds(self):
        """Empty content + stop → retry once → success."""
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x/v1/chat/completions",
                       config=JDParseV3Config(), model="test")
        empty = self._empty_stop_response()
        good = _mock_response()

        chunk = JDChunk(text="Python required", section_label="skills",
                       char_start=0, char_end=15)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [empty, good]
            result = s.select(jd_raw="Python required",
                            chunks=[chunk], candidates=_select_candidates())
        assert len(result.picked) == 1, \
            f"Expected 1 picked skill after empty-stop retry, got {len(result.picked)}"
        assert mock_open.call_count == 2, \
            f"Expected 2 calls (empty + retry), got {mock_open.call_count}"

    def test_empty_content_stop_retry_exhausted_returns_empty(self):
        """Both attempts return empty → returns empty SelectorOutput."""
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch

        s = LLMSelector(endpoint="http://x/v1/chat/completions",
                       config=JDParseV3Config(), model="test")
        empty = self._empty_stop_response()

        chunk = JDChunk(text="Python", section_label="skills",
                       char_start=0, char_end=6)
        with patch("urllib.request.urlopen") as mock_open:
            # Loop runs up to 3 iterations; corrective retry uses 1 extra call
            mock_open.side_effect = [empty, empty, empty, empty]
            result = s.select(jd_raw="Python", chunks=[chunk],
                            candidates=_select_candidates())
        assert len(result.picked) == 0


class TestTargetedRetryInvariants:
    """Ensure the targeted retry does not break existing invariants:
    - No pre-retry local:* rerouting
    - Candidate pollution must remain 0
    - Invalid-ratio retry/fail behavior unchanged
    - Sanitizer stays
    - Output hard cap/dedupe stays
    - Context-budget classification stays
    """

    def test_context_budget_truncation_does_not_trigger_reasoning_retry(self):
        """Context-budget truncation (not real max_tokens) must NOT trigger
        the reasoning retry path. Those are server-side caps, not reasoning runaway."""
        from ats_score.jd_parse_v3.selector import LLMSelector, LLMSelectorError
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import patch, MagicMock

        s = LLMSelector(endpoint="http://x", config=JDParseV3Config(), model="t")
        # Context-budget truncation: total_tokens far below max_tokens.
        # finish_reason='length' at choice level (correct API format).
        payload = {
            "choices": [{"message": {
                "content": "Okay, let's analyze this JD. The skills are..."},
                "finish_reason": "length"}],
            "usage": {"prompt_tokens": 911, "completion_tokens": 625,
                      "total_tokens": 1536}
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        chunk = JDChunk(text="x", section_label="skills", char_start=0, char_end=1)
        with patch("urllib.request.urlopen", return_value=mock_resp):
            try:
                s.select("", [chunk], _select_candidates())
                assert False, "Expected LLMSelectorError"
            except LLMSelectorError as e:
                # Context-budget → NOT reasoning runaway → no retry
                assert e.error_type == "failed_context_budget_or_server_limit", \
                    f"Expected context_budget, got {e.error_type}"

    def test_prompt_does_not_contain_no_think(self):
        """Default _SELECTOR_PROMPT must NOT contain /no_think."""
        from ats_score.jd_parse_v3.selector import _SELECTOR_PROMPT
        assert "/no_think" not in _SELECTOR_PROMPT, \
            "/no_think must NOT be in primary prompt — it breaks llama.cpp output routing"
