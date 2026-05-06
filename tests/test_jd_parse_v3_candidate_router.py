from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4


class TestCandidateRouter:
    def router(self, mock_db=None):
        from ats_score.jd_parse_v3.candidate_router import CandidateRouter
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        return CandidateRouter(
            db_client=mock_db or MagicMock(),
            embedder=MockEmbedder(dim=384),
            config=JDParseV3Config())

    def test_new_candidate_creates_status_candidate(self):
        mock = MagicMock()
        mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = []
        mock.table.return_value.insert.return_value.execute.return_value = MagicMock()
        r = self.router(mock)
        from ats_score.jd_parse_v3.models import NewCandidate
        nc = NewCandidate(surface_form="Bun", requirement_kind="required",
                         evidence_span="Bun runtime", evidence_char_start=0,
                         evidence_char_end=10, section_label="skills",
                         confidence=0.9, llm_reasoning="")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].is_newly_created is True
        assert resolved[0].matched_via == "new"
        # Verify insert was called with status=candidate
        insert_call = mock.table.return_value.insert.call_args[0][0]
        assert insert_call["status"] == "candidate"

    def test_literal_match_reuses_existing(self):
        existing_id = uuid4()
        mock = MagicMock()
        mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = [
            {"candidate_id": str(existing_id)}
        ]
        r = self.router(mock)
        from ats_score.jd_parse_v3.models import NewCandidate
        nc = NewCandidate(surface_form="Bun", requirement_kind="required",
                         evidence_span="Bun", evidence_char_start=0,
                         evidence_char_end=3, section_label="skills",
                         confidence=0.9, llm_reasoning="")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].candidate_id == existing_id
        assert resolved[0].matched_via == "literal"
        assert resolved[0].is_newly_created is False
