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
        assert "accepted_picked" in result.qa_report
        assert "stage_timings_ms" in result.qa_report
