from __future__ import annotations

from ats_score.jd_parse_v3.models import PickedSkill, NewCandidate


class _OntologyRow:
    def __init__(self, preferred_label, alt_labels, description, embedding=None):
        self.preferred_label = preferred_label
        self.alt_labels = alt_labels
        self.description = description
        self.embedding = embedding


class TestEvidenceQA:
    def qa(self):
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        return EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config())

    def _ontology(self):
        return {
            "esco:py": _OntologyRow("Python", ["python3", "py"], "Python language"),
            "esco:docker": _OntologyRow("Docker", ["containerization", "docker engine"],
                                        "Docker container platform"),
        }

    def test_altlabel_match_passes(self):
        jd = "We need Python programming experience"
        picked = [PickedSkill(skill_id="esco:py", requirement_kind="required",
                              evidence_span="Python programming experience",
                              evidence_char_start=8, evidence_char_end=37,
                              section_label="skills", confidence=0.95, llm_reasoning="")]
        result = self.qa().verify(jd, picked, [], self._ontology())
        assert len(result.accepted_picked) == 1
        assert result.accepted_picked[0].qa_status == "passed_altlabel"

    def test_drop_reason_is_exact(self):
        jd = "We need coding skills"
        picked = [PickedSkill(skill_id="esco:py", requirement_kind="required",
                              evidence_span="Python programming",
                              evidence_char_start=0, evidence_char_end=19,
                              section_label="skills", confidence=0.8, llm_reasoning="")]
        result = self.qa().verify(jd, picked, [], self._ontology())
        assert len(result.dropped_picked) == 1
        assert result.dropped_picked[0].drop_reason == "failed_span_fabricated"

    def test_failed_evidence_irrelevant(self):
        """Span is in JD but unrelated to the claimed skill_id."""
        jd = "We need Docker containers for deployment"
        picked = [PickedSkill(skill_id="esco:py", requirement_kind="required",
                              evidence_span="Docker containers",
                              evidence_char_start=8, evidence_char_end=25,
                              section_label="skills", confidence=0.8, llm_reasoning="")]
        result = self.qa().verify(jd, picked, [], self._ontology())
        assert len(result.dropped_picked) == 1
        assert result.dropped_picked[0].drop_reason == "failed_evidence_irrelevant"

    def test_new_candidate_valid_span_passes(self):
        jd = "We need Bun runtime experience"
        nc = [NewCandidate(surface_form="Bun", requirement_kind="required",
                          evidence_span="Bun runtime", evidence_char_start=8,
                          evidence_char_end=19, section_label="skills",
                          confidence=0.85, llm_reasoning="")]
        result = self.qa().verify(jd, [], nc, {})
        assert len(result.accepted_new_candidates) == 1

    def test_new_candidate_bad_span_dropped(self):
        jd = "We need fast tools"
        nc = [NewCandidate(surface_form="Bun", requirement_kind="required",
                          evidence_span="Bun runtime", evidence_char_start=0,
                          evidence_char_end=11, section_label="skills",
                          confidence=0.7, llm_reasoning="")]
        result = self.qa().verify(jd, [], nc, {})
        assert len(result.dropped_new_candidates) == 1
        assert result.dropped_new_candidates[0].drop_reason == "failed_span_fabricated"

    def test_low_signal_section_emits_warning(self):
        jd = "About Us: We use Python extensively"
        picked = [PickedSkill(skill_id="esco:py", requirement_kind="required",
                              evidence_span="We use Python extensively",
                              evidence_char_start=10, evidence_char_end=34,
                              section_label="about", confidence=0.6, llm_reasoning="")]
        result = self.qa().verify(jd, picked, [], self._ontology())
        assert result.accepted_picked[0].qa_warnings
        assert any("low_signal_section" in w for w in result.accepted_picked[0].qa_warnings)

    def test_fuzzy_offset_recovery(self):
        """Span verification succeeds via fuzzy find even when char_offset is wrong."""
        jd = "  Python  experience  "
        picked = [PickedSkill(skill_id="esco:py", requirement_kind="required",
                              evidence_span="Python experience",
                              evidence_char_start=2, evidence_char_end=20,
                              section_label="skills", confidence=0.9, llm_reasoning="")]
        result = self.qa().verify(jd, picked, [], self._ontology())
        assert len(result.accepted_picked) == 1
        assert result.accepted_picked[0].qa_status == "passed_altlabel"
