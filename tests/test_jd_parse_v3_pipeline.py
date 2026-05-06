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
        # Invalid item dropped, but valid one passes QA → partial
        assert result.status == "partial"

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
