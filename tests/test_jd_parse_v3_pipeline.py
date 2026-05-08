from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4


class TestJDParseV3Pipeline:
    def pipeline(self):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill

        config = JDParseV3Config()
        embedder = MockEmbedder(dim=384)

        retriever = MagicMock()
        retriever.retrieve.return_value = []

        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                                evidence_span="Python", evidence_char_start=5,
                                evidence_char_end=11, section_label="skills",
                                confidence=0.9, llm_reasoning="test")]
        )

        from ats_score.jd_parse_v3.qa import EvidenceQA
        qa = EvidenceQA(embedder=embedder, config=config)
        router = MagicMock()
        router.upsert_and_record.return_value = []

        return JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=embedder, retriever=retriever,
            selector=selector, qa=qa, router=router, writer=None,
            config=config)

    def test_ok_status_with_valid_skills(self):
        pipe = self.pipeline()
        result = pipe.parse(jd_raw="Python experience required", job_id=uuid4())
        assert result.status == "ok"
        assert "esco:py" in result.required_skill_ids

    def test_empty_jd_yields_status(self):
        pipe = self.pipeline()
        result = pipe.parse(jd_raw="Just some text", job_id=uuid4())
        assert result.status in ("ok", "ok_with_warnings", "partial", "failed_qa")

    def test_qa_report_has_expected_keys(self):
        pipe = self.pipeline()
        result = pipe.parse(jd_raw="Python experience required", job_id=uuid4())
        assert "accepted" in result.qa_report
        assert "dropped_picked" in result.qa_report
        assert "dropped_new_candidates" in result.qa_report
        assert "warnings" in result.qa_report
        assert "config_thresholds" in result.qa_report
        assert "stage_timings_ms" in result.qa_report
        assert "accepted_new_candidates" not in result.qa_report


class TestPipelineStatuses:
    """Test ALL 6 status values: ok, ok_with_warnings, partial, failed_qa, failed_schema, failed_endpoint."""

    def _pipe(self, selector_return=None, selector_side_effect=None):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import MagicMock

        config = JDParseV3Config()
        embedder = MockEmbedder(dim=384)
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        selector = MagicMock()
        if selector_return is not None:
            selector.select.return_value = selector_return
        if selector_side_effect is not None:
            selector.select.side_effect = selector_side_effect
        qa = EvidenceQA(embedder=embedder, config=config)
        router = MagicMock()
        router.upsert_and_record.return_value = []

        return JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=embedder, retriever=retriever,
            selector=selector, qa=qa, router=router, writer=None, config=config)

    def test_ok_status(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        pipe = self._pipe(selector_return=SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                      evidence_span="Python required", evidence_char_start=0,
                      evidence_char_end=14, section_label="skills",
                      confidence=0.9, llm_reasoning="")]))
        result = pipe.parse("Python required", uuid4())
        assert result.status == "ok"
        assert "esco:py" in result.required_skill_ids

    def test_ok_with_warnings_low_signal(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        pipe = self._pipe(selector_return=SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                      evidence_span="We use Python", evidence_char_start=0,
                      evidence_char_end=13, section_label="about",
                      confidence=0.6, llm_reasoning="")]))
        result = pipe.parse("We use Python", uuid4())
        assert result.status == "ok_with_warnings"

    def test_partial_one_dropped_one_passed(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        pipe = self._pipe(selector_return=SelectorOutput(
            picked=[
                PickedSkill(skill_id="esco:py", requirement_kind="required",
                          evidence_span="Python required", evidence_char_start=0,
                          evidence_char_end=14, section_label="skills",
                          confidence=0.9, llm_reasoning=""),
                PickedSkill(skill_id="esco:java", requirement_kind="required",
                          evidence_span="Java experience", evidence_char_start=0,
                          evidence_char_end=15, section_label="skills",
                          confidence=0.9, llm_reasoning=""),
            ]))
        result = pipe.parse("Python required", uuid4())
        assert result.status == "partial"
        assert "esco:py" in result.required_skill_ids
        assert "esco:java" not in result.required_skill_ids

    def test_failed_qa_zero_picked(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        pipe = self._pipe(selector_return=SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                      evidence_span="Bogus text not in JD", evidence_char_start=0,
                      evidence_char_end=20, section_label="skills",
                      confidence=0.5, llm_reasoning="")]))
        result = pipe.parse("Different content", uuid4())
        assert result.status == "failed_qa"
        assert result.required_skill_ids == []
        assert "dropped_picked" in result.qa_report

    def test_failed_endpoint_selector_raises(self):
        pipe = self._pipe(selector_side_effect=Exception("LLM timeout"))
        result = pipe.parse("Any JD text here", uuid4())
        assert result.status == "failed_endpoint"

    def test_failed_endpoint_on_retriever_error(self):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import MagicMock
        retriever = MagicMock()
        retriever.retrieve.side_effect = Exception("DB down")
        selector = MagicMock()
        qa = EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config())
        router = MagicMock()
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector, qa=qa, router=router,
            writer=None, config=JDParseV3Config())
        result = pipe.parse("JD text", uuid4())
        assert result.status == "failed_endpoint"

    def test_dropped_picked_never_in_top_level_arrays(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        pipe = self._pipe(selector_return=SelectorOutput(
            picked=[
                PickedSkill(skill_id="esco:py", requirement_kind="required",
                          evidence_span="Python", evidence_char_start=0,
                          evidence_char_end=6, section_label="skills",
                          confidence=0.9, llm_reasoning=""),
                PickedSkill(skill_id="esco:java", requirement_kind="required",
                          evidence_span="Bogus", evidence_char_start=999,
                          evidence_char_end=1004, section_label="skills",
                          confidence=0.5, llm_reasoning=""),
            ]))
        result = pipe.parse("Python", uuid4())
        assert "esco:java" not in result.required_skill_ids
        dropped_ids = [d["skill_id_attempted"] for d in result.qa_report.get("dropped_picked", [])]
        assert "esco:java" in dropped_ids

    def test_selector_drops_violations_without_retry_when_ratio_at_threshold(self):
        """Ratio ≤ threshold: drop invalid items, call selector only once."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill, SkillCandidate
        from unittest.mock import MagicMock

        config = JDParseV3Config(invalid_item_max_ratio=0.5)
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python",
                          retrieval_signals={}, similarity=0.9),
        ]
        # 2 picked: 1 valid, 1 invalid → ratio=0.5, exactly at threshold → no retry
        sel_out = SelectorOutput(picked=[
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python required", evidence_char_start=0,
                       evidence_char_end=14, section_label="skills",
                       confidence=0.9, llm_reasoning=""),
            PickedSkill(skill_id="esco:nonexistent", requirement_kind="required",
                       evidence_span="some text", evidence_char_start=0,
                       evidence_char_end=9, section_label="skills",
                       confidence=0.5, llm_reasoning=""),
        ])
        selector = MagicMock()
        selector.select.return_value = sel_out

        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=config),
            router=MagicMock(), writer=None, config=config)
        result = pipe.parse("Python required", uuid4())
        # Selector should be called exactly once (no retry)
        assert selector.select.call_count == 1
        # Invalid item filtered pre-QA, valid one passes → ok
        assert result.status == "ok"

    def test_selector_retries_when_invalid_ratio_exceeds_threshold(self):
        """Ratio > threshold: retry once. If retry succeeds, continue."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill, SkillCandidate
        from unittest.mock import MagicMock

        config = JDParseV3Config(invalid_item_max_ratio=0.5)
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python",
                          retrieval_signals={}, similarity=0.9),
            SkillCandidate(skill_id="esco:java", preferred_label="Java",
                          alt_labels=["java8"], description="Java",
                          retrieval_signals={}, similarity=0.8),
        ]
        bad = SelectorOutput(picked=[
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python and Java", evidence_char_start=0,
                       evidence_char_end=15, section_label="skills",
                       confidence=0.9, llm_reasoning=""),
            PickedSkill(skill_id="esco:nonexistent_1", requirement_kind="required",
                       evidence_span="text1", evidence_char_start=0,
                       evidence_char_end=5, section_label="skills",
                       confidence=0.5, llm_reasoning=""),
            PickedSkill(skill_id="esco:nonexistent_2", requirement_kind="required",
                       evidence_span="text2", evidence_char_start=0,
                       evidence_char_end=5, section_label="skills",
                       confidence=0.5, llm_reasoning=""),
        ])
        good = SelectorOutput(picked=[
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python and Java", evidence_char_start=0,
                       evidence_char_end=15, section_label="skills",
                       confidence=0.9, llm_reasoning=""),
            PickedSkill(skill_id="esco:java", requirement_kind="required",
                       evidence_span="Python and Java", evidence_char_start=0,
                       evidence_char_end=15, section_label="skills",
                       confidence=0.9, llm_reasoning=""),
        ])
        selector = MagicMock()
        selector.select.side_effect = [bad, good]  # first bad, retry good

        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=config),
            router=MagicMock(), writer=None, config=config)
        result = pipe.parse("Python and Java", uuid4())
        # Selector called twice (first + retry)
        assert selector.select.call_count == 2
        assert result.status in ("ok", "ok_with_warnings")

    def test_failed_schema_when_candidate_id_ratio_exceeds_threshold(self):
        """failed_schema when picked skills have candidate_id violations > threshold after retry."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill, SkillCandidate
        from unittest.mock import MagicMock

        config = JDParseV3Config()
        # retriever returns a known set of valid IDs
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python",
                          retrieval_signals={}, similarity=0.9),
        ]
        # selector returns 3 picked, 2 of which have IDs NOT in retriever menu
        bad_output = SelectorOutput(picked=[
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python required", evidence_char_start=0,
                       evidence_char_end=14, section_label="skills",
                       confidence=0.9, llm_reasoning=""),
            PickedSkill(skill_id="esco:nonexistent_1", requirement_kind="required",
                       evidence_span="some text", evidence_char_start=0,
                       evidence_char_end=9, section_label="skills",
                       confidence=0.5, llm_reasoning=""),
            PickedSkill(skill_id="esco:nonexistent_2", requirement_kind="required",
                       evidence_span="other text", evidence_char_start=0,
                       evidence_char_end=10, section_label="skills",
                       confidence=0.5, llm_reasoning=""),
        ])
        selector = MagicMock()
        selector.select.return_value = bad_output  # same bad output every time

        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=config),
            router=MagicMock(), writer=None, config=config)
        result = pipe.parse("Python required", uuid4())
        # 2/3 invalid (0.67 > 0.5) → retried once → still 2/3 → failed_schema
        assert result.status == "failed_schema"
        assert result.error_detail.get("error_type") == "failed_schema"
        assert "retries" in result.error_detail

    def test_fresh_candidate_not_in_required_candidate_ids(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill, NewCandidate
        from unittest.mock import MagicMock
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.models import ResolvedCandidate

        router = MagicMock()
        router.upsert_and_record.return_value = [
            ResolvedCandidate(candidate_id=uuid4(), is_newly_created=True,
                            matched_via="new", possible_duplicates=[])
        ]
        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[],
            new_candidates=[NewCandidate(
                surface_form="Bun", requirement_kind="required",
                evidence_span="Bun runtime", evidence_char_start=0,
                evidence_char_end=10, section_label="skills",
                confidence=0.85, llm_reasoning="new tool")]
        )
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=router, writer=None, config=JDParseV3Config())
        result = pipe.parse("Bun runtime experience", uuid4())
        # Fresh candidate must NOT be in required_candidate_ids
        assert result.required_candidate_ids == []

    def test_selector_http_404_returns_failed_endpoint(self):
        """When selector raises HTTPError (e.g. wrong model name → 404),
        pipeline must catch it and return failed_endpoint with error_detail."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock
        import urllib.error

        selector = MagicMock()
        selector.select.side_effect = urllib.error.HTTPError(
            "http://localhost:8080/v1/chat/completions", 404,
            "Not Found", {}, None)

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_http_error"
        assert result.error_detail.get("http_code") == 404

    def test_runtime_error_length_truncation_returns_failed_endpoint(self):
        """When selector raises RuntimeError (finish_reason='length'),
        pipeline must catch it and return failed_endpoint with error_detail."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock

        selector = MagicMock()
        selector.select.side_effect = RuntimeError(
            "LLM response truncated (finish_reason=length, max_tokens=4096). "
            "Prompt was 3500 chars."
        )

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_length_truncation"
        assert "length" in result.error_detail.get("exception_message", "").lower()

    def test_stop_with_malformed_json_is_failed_schema(self):
        """finish_reason='stop' + unparseable output → failed_schema, NOT failed_endpoint."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.models import SelectorOutput, LLMMeta
        from unittest.mock import MagicMock

        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[], new_candidates=[],
            llm_meta=LLMMeta(
                model="test-model", endpoint="http://localhost:8091",
                finish_reason="stop", prompt_tokens=100, completion_tokens=50,
                total_tokens=150, raw_output_snippet='{"picked_skills":[unparseable',
            ),
        )

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_schema", \
            f"Expected failed_schema for stop+malformed, got {result.status}"
        assert result.error_detail.get("error_type") == "failed_schema"
        assert "finish_reason" in result.error_detail.get("selector_meta", {})

    def test_http_error_has_precise_error_type(self):
        """HTTPError → error_type='failed_http_error', not just exception class name."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock
        import urllib.error

        selector = MagicMock()
        selector.select.side_effect = urllib.error.HTTPError(
            "http://localhost:8091/v1/chat/completions", 503,
            "Service Unavailable", {}, None)

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_http_error", \
            f"Expected failed_http_error, got {result.error_detail.get('error_type')}"
        assert result.error_detail.get("http_code") == 503, \
            f"Expected http_code=503, got {result.error_detail.get('http_code')}"

    def test_timeout_error_classified_as_failed_timeout(self):
        """TimeoutError (or socket.timeout) → error_type='failed_timeout'."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock

        # socket.timeout is OSError subclass, not TimeoutError
        import socket
        selector = MagicMock()
        selector.select.side_effect = socket.timeout("timed out")

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_timeout", \
            f"Expected failed_timeout, got {result.error_detail.get('error_type')}"

    def test_embedder_error_classified_as_failed_embedder(self):
        """Embedder failure during retrieval → error_type='failed_embedder'."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock

        retriever = MagicMock()
        retriever.retrieve.side_effect = RuntimeError("CUDA out of memory during embedding")

        selector = MagicMock()
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_embedder", \
            f"Expected failed_embedder, got {result.error_detail.get('error_type')}"

    def test_db_write_error_classified_as_failed_db_write(self):
        """DB/router failure → error_type='failed_db_write'."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        from unittest.mock import MagicMock

        router = MagicMock()
        router.upsert_and_record.side_effect = ConnectionError("Supabase connection refused")

        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                      evidence_span="Python required", evidence_char_start=0,
                      evidence_char_end=14, section_label="skills",
                      confidence=0.9)])
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=router, writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_db_write", \
            f"Expected failed_db_write, got {result.error_detail.get('error_type')}"

    def test_generic_exception_classified_as_pipeline_exception(self):
        """Unexpected generic exception → error_type='pipeline_exception'."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock

        chunker = MagicMock()
        chunker.chunk.side_effect = ValueError("Unexpected JD encoding")

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        selector = MagicMock()
        pipe = JDParseV3Pipeline(
            chunker=chunker, embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "pipeline_exception", \
            f"Expected pipeline_exception, got {result.error_detail.get('error_type')}"

    def test_error_detail_includes_stage_exception_class_and_message(self):
        """Every failed_endpoint error_detail must have stage, exception_class, exception_message."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from unittest.mock import MagicMock
        import urllib.error

        selector = MagicMock()
        selector.select.side_effect = urllib.error.HTTPError(
            "http://localhost:8091", 500, "Internal Error", {}, None)

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert "stage" in result.error_detail, \
            f"error_detail missing 'stage': {result.error_detail}"
        assert "exception_class" in result.error_detail, \
            f"error_detail missing 'exception_class': {result.error_detail}"
        assert "exception_message" in result.error_detail, \
            f"error_detail missing 'exception_message': {result.error_detail}"
        assert result.error_detail["stage"] == "select"
        assert "HTTPError" in result.error_detail["exception_class"]

    def test_error_detail_includes_finish_reason_when_selector_meta_available(self):
        """When selector_meta exists at time of error, error_detail must include
        finish_reason, prompt_tokens, completion_tokens from llm_meta."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill, LLMMeta
        from unittest.mock import MagicMock

        # selector succeeds but router fails → selector_meta is available
        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[PickedSkill(skill_id="esco:py", requirement_kind="required",
                      evidence_span="Python", evidence_char_start=0,
                      evidence_char_end=6, section_label="skills",
                      confidence=0.9)],
            llm_meta=LLMMeta(
                model="test", endpoint="http://localhost:8091",
                finish_reason="stop", prompt_tokens=200, completion_tokens=100,
                total_tokens=300,
            ),
        )

        router = MagicMock()
        router.upsert_and_record.side_effect = RuntimeError("Supabase write failed")

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=router, writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_db_write"
        assert result.error_detail.get("finish_reason") == "stop", \
            f"Expected finish_reason='stop' in error_detail, got {result.error_detail}"
        assert result.error_detail.get("prompt_tokens") == 200
        assert result.error_detail.get("completion_tokens") == 100
        assert result.error_detail.get("total_tokens") == 300

    def test_llm_selector_error_carries_llm_meta_to_error_detail(self):
        """LLMSelectorError with finish_reason='length' → error_detail has
        finish_reason='length', token counts, max_tokens, raw_output_snippet."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.selector import LLMSelectorError
        from ats_score.jd_parse_v3.models import LLMMeta
        from unittest.mock import MagicMock

        selector = MagicMock()
        selector.select.side_effect = LLMSelectorError(
            error_type="failed_length_truncation",
            message="LLM response truncated (finish_reason=length, max_tokens=1536). Prompt was 3500 chars.",
            llm_meta=LLMMeta(
                model="test-model", endpoint="http://localhost:8091",
                finish_reason="length", prompt_tokens=400,
                completion_tokens=1536, total_tokens=1936,
                max_tokens=1536,
                raw_output_snippet='{"picked_skills":[{"skill_id":"esco:py"',
            ),
        )

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_endpoint"
        assert result.error_detail.get("error_type") == "failed_length_truncation"
        assert result.error_detail.get("finish_reason") == "length"
        assert result.error_detail.get("prompt_tokens") == 400
        assert result.error_detail.get("completion_tokens") == 1536
        assert result.error_detail.get("total_tokens") == 1936
        assert result.error_detail.get("max_tokens") == 1536, \
            f"Expected max_tokens in error_detail, got {result.error_detail}"
        assert len(result.error_detail.get("raw_output_snippet", "")) > 0, \
            "raw_output_snippet must be non-empty for length truncation"

    def test_failed_schema_malformed_json_stores_raw_output_snippet(self):
        """failed_schema with malformed JSON → error_detail.selector_meta has
        non-empty raw_output_snippet."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.models import SelectorOutput, LLMMeta
        from unittest.mock import MagicMock

        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[], new_candidates=[],
            llm_meta=LLMMeta(
                model="test", endpoint="http://localhost:8091",
                finish_reason="stop", prompt_tokens=100, completion_tokens=50,
                total_tokens=150,
                raw_output_snippet='{"picked_skills":[unparseable garbage',
            ),
        )

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_schema"
        sel_meta = result.error_detail.get("selector_meta", {})
        assert sel_meta.get("raw_output_snippet"), \
            f"selector_meta.raw_output_snippet must be non-empty, got {sel_meta}"

    def test_failed_schema_empty_content_stores_diagnostic_reason(self):
        """failed_schema with empty content → error_detail has explicit diagnostic
        explaining why no raw_output_snippet is available."""
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.models import SelectorOutput, LLMMeta
        from unittest.mock import MagicMock

        selector = MagicMock()
        selector.select.return_value = SelectorOutput(
            picked=[], new_candidates=[],
            llm_meta=LLMMeta(
                model="test", endpoint="http://localhost:8091",
                finish_reason="stop", prompt_tokens=100, completion_tokens=0,
                total_tokens=100,
                raw_output_snippet="",  # empty content
            ),
        )

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        pipe = JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config()),
            router=MagicMock(), writer=None, config=JDParseV3Config())
        result = pipe.parse("Python required", uuid4())
        assert result.status == "failed_schema"
        sel_meta = result.error_detail.get("selector_meta", {})
        # Either raw_output_snippet is non-empty, or parse_error_detail explains why
        has_snippet = bool(sel_meta.get("raw_output_snippet"))
        has_diag = bool(sel_meta.get("parse_error_detail"))
        assert has_snippet or has_diag, \
            f"Must have raw_output_snippet or parse_error_detail, got {sel_meta}"


class TestNewCandidateSanitization:
    """Surface forms passed to candidate router must never carry fake
    'local:' prefixes or skill_id-style colons. These pollute the governance
    queue (jobs.skill_candidates) with rows like 'local:react: React'."""

    def _build_pipeline(self, selector_out, router):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.config import JDParseV3Config
        from unittest.mock import MagicMock

        config = JDParseV3Config()
        retriever = MagicMock()
        retriever.retrieve.return_value = []
        selector = MagicMock()
        selector.select.return_value = selector_out
        return JDParseV3Pipeline(
            chunker=RegexChunker(), embedder=MockEmbedder(dim=384),
            retriever=retriever, selector=selector,
            qa=EvidenceQA(embedder=MockEmbedder(dim=384), config=config),
            router=router, writer=None, config=config,
        )

    def test_local_prefix_surface_form_is_normalized_before_router(self):
        from ats_score.jd_parse_v3.models import SelectorOutput, NewCandidate
        from unittest.mock import MagicMock

        router = MagicMock()
        router.upsert_and_record.return_value = []
        sel = SelectorOutput(picked=[], new_candidates=[
            NewCandidate(surface_form="local:react: React",
                         requirement_kind="required",
                         evidence_span="React", evidence_char_start=0,
                         evidence_char_end=5, section_label="skills",
                         confidence=0.9, llm_reasoning=""),
        ])
        pipe = self._build_pipeline(sel, router)
        pipe.parse("React experience", uuid4())

        # Router was called; inspect what surface_forms were passed
        if router.upsert_and_record.called:
            args, kwargs = router.upsert_and_record.call_args
            new_cands = args[0] if args else kwargs.get("new_candidates", [])
            for nc in new_cands:
                assert not nc.surface_form.startswith("local:"), \
                    f"surface_form must not retain local: prefix, got {nc.surface_form!r}"
                assert ":" not in nc.surface_form, \
                    f"surface_form must not contain ':', got {nc.surface_form!r}"

    def test_local_only_surface_form_is_dropped(self):
        """surface_form == 'local:' alone has nothing real → drop, don't write."""
        from ats_score.jd_parse_v3.models import SelectorOutput, NewCandidate
        from unittest.mock import MagicMock

        router = MagicMock()
        router.upsert_and_record.return_value = []
        sel = SelectorOutput(picked=[], new_candidates=[
            NewCandidate(surface_form="local:",
                         requirement_kind="required",
                         evidence_span="x", evidence_char_start=0,
                         evidence_char_end=1, section_label="skills",
                         confidence=0.9, llm_reasoning=""),
        ])
        pipe = self._build_pipeline(sel, router)
        pipe.parse("x", uuid4())
        if router.upsert_and_record.called:
            args, kwargs = router.upsert_and_record.call_args
            new_cands = args[0] if args else kwargs.get("new_candidates", [])
            assert len(new_cands) == 0, \
                f"Empty/local-only surface_form must be dropped, got {new_cands}"
