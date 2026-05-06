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

    def test_semantic_dup_creates_new_with_possible_duplicates(self):
        """When literal match misses but embedding cosine >= threshold, create new
        candidate and record possible_duplicates — do NOT auto-merge."""
        from uuid import UUID
        existing_id = uuid4()

        # Controllable embedder: returns same vector for all inputs
        class _VecEmbedder:
            dim = 2
            def __init__(self, v):
                self._v = v
            def embed(self, texts):
                return [[self._v[0], self._v[1]] for _ in texts]

        embedder = _VecEmbedder([0.6, 0.8])

        mock = MagicMock()
        # Literal lookup returns empty
        lit_resp = MagicMock()
        lit_resp.data = []
        mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value = lit_resp

        # Semantic lookup: return existing candidate with embedding
        sem_resp = MagicMock()
        sem_resp.data = [{"candidate_id": str(existing_id), "embedding": [0.6, 0.8]}]
        mock.table.return_value.select.return_value.not_.is_.return_value.execute.return_value = sem_resp

        from ats_score.jd_parse_v3.candidate_router import CandidateRouter
        from ats_score.jd_parse_v3.config import JDParseV3Config
        router = CandidateRouter(db_client=mock, embedder=embedder,
                                config=JDParseV3Config(duplicate_cosine_threshold=0.92))

        from ats_score.jd_parse_v3.models import NewCandidate
        nc = NewCandidate(surface_form="bun.sh", requirement_kind="required",
                         evidence_span="bun.sh", evidence_char_start=0,
                         evidence_char_end=6, section_label="skills",
                         confidence=0.9, llm_reasoning="")
        resolved = router.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].is_newly_created is True
        assert resolved[0].matched_via == "embedding_possible_dup"
        assert len(resolved[0].possible_duplicates) > 0
        assert any(existing_id == UUID(d[0]) for d in resolved[0].possible_duplicates)


class TestCandidateRouterNormalization:
    """ICU normalization / surface-form edge cases for literal dedup."""

    def router(self, existing_id=None):
        from ats_score.jd_parse_v3.candidate_router import CandidateRouter
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        mock = MagicMock()
        if existing_id:
            mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = [
                {"candidate_id": str(existing_id)}
            ]
        else:
            mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = []
        # semantic lookup returns empty
        mock.table.return_value.select.return_value.not_.is_.return_value.execute.return_value.data = []
        return CandidateRouter(
            db_client=mock, embedder=MockEmbedder(dim=384),
            config=JDParseV3Config())

    def _new(self, surface_form):
        from ats_score.jd_parse_v3.models import NewCandidate
        return NewCandidate(surface_form=surface_form, requirement_kind="required",
                           evidence_span=surface_form, evidence_char_start=0,
                           evidence_char_end=len(surface_form), section_label="skills",
                           confidence=0.9, llm_reasoning="")

    def test_trailing_punctuation_normalized(self):
        """"React." should match existing candidate "react" via literal lookup."""
        existing = uuid4()
        r = self.router(existing_id=existing)
        nc = self._new("React.")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].candidate_id == existing

    def test_extra_whitespace_collapsed(self):
        """"  Bun   runtime  " should match "bun runtime"."""
        existing = uuid4()
        r = self.router(existing_id=existing)
        nc = self._new("  Bun   runtime  ")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].candidate_id == existing

    def test_mixed_case_normalized(self):
        """"KUBERNETES" should match "kubernetes"."""
        existing = uuid4()
        r = self.router(existing_id=existing)
        nc = self._new("KUBERNETES")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].candidate_id == existing

    def test_emoji_stripped_or_preserved_consistently(self):
        """Surface forms containing emoji are normalized consistently."""
        r = self.router(existing_id=None)  # no literal match → creates new
        nc = self._new("skill 🚀")
        resolved = r.upsert_and_record([nc], uuid4(), None)
        assert resolved[0].is_newly_created is True
        # Normalized form should be the same for subsequent lookups
        r2 = self.router(existing_id=resolved[0].candidate_id)
        resolved2 = r2.upsert_and_record([self._new("skill 🚀")], uuid4(), None)
        assert resolved2[0].candidate_id == resolved[0].candidate_id
