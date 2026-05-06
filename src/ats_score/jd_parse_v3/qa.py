from __future__ import annotations

import math
import re
from typing import Protocol

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import (
    PickedSkill, NewCandidate, QAResult, Evidence,
    DroppedPicked, DroppedNewCandidate, QAVerificationOutput,
)


class QA(Protocol):
    def verify(self, jd_raw: str, picked: list[PickedSkill],
               new_candidates: list[NewCandidate],
               ontology: dict) -> QAVerificationOutput: ...


class EvidenceQA:
    def __init__(self, embedder, config: JDParseV3Config):
        self._embedder = embedder
        self._config = config

    def verify(self, jd_raw: str, picked: list[PickedSkill],
               new_candidates: list[NewCandidate],
               ontology: dict) -> QAVerificationOutput:

        accepted_picked: list[QAResult] = []
        dropped_picked: list[DroppedPicked] = []

        for ps in picked:
            result = self._verify_one_picked(jd_raw, ps, ontology)
            if result.qa_status.startswith("passed"):
                accepted_picked.append(result)
            else:
                dropped_picked.append(DroppedPicked(
                    skill_id_attempted=ps.skill_id,
                    drop_reason=result.qa_status,  # type: ignore[arg-type]
                    evidence_span_attempted=ps.evidence_span,
                    llm_reasoning=ps.llm_reasoning,
                ))

        accepted_new: list[NewCandidate] = []
        dropped_new: list[DroppedNewCandidate] = []

        for nc in new_candidates:
            valid, reason = self._verify_span(jd_raw, nc.evidence_span,
                                              nc.evidence_char_start, nc.evidence_char_end)
            if valid:
                accepted_new.append(nc)
            else:
                dropped_new.append(DroppedNewCandidate(
                    surface_form_attempted=nc.surface_form,
                    drop_reason="failed_span_fabricated",
                    evidence_span_attempted=nc.evidence_span,
                    llm_reasoning=nc.llm_reasoning,
                ))

        return QAVerificationOutput(
            accepted_picked=accepted_picked, dropped_picked=dropped_picked,
            accepted_new_candidates=accepted_new, dropped_new_candidates=dropped_new,
        )

    def _verify_one_picked(self, jd_raw: str, ps: PickedSkill,
                           ontology: dict) -> QAResult:
        warnings: list[str] = []
        row = ontology.get(ps.skill_id)

        valid, _reason = self._verify_span(jd_raw, ps.evidence_span,
                                          ps.evidence_char_start, ps.evidence_char_end)
        if not valid:
            return QAResult(skill_id=ps.skill_id, qa_status="failed_span_fabricated", qa_warnings=[])

        if ps.section_label in self._config.low_signal_sections:
            warnings.append(f"low_signal_section:{ps.section_label}")

        if row is None:
            return QAResult(skill_id=ps.skill_id, qa_status="passed_altlabel",
                           evidence=[], qa_warnings=warnings)

        # altLabel check
        window_start = max(0, ps.evidence_char_start - self._config.altlabel_window_chars)
        window_end = min(len(jd_raw), ps.evidence_char_end + self._config.altlabel_window_chars)
        window_lower = jd_raw[window_start:window_end].lower()

        alt_labels = getattr(row, "alt_labels", []) or []
        all_labels = [getattr(row, "preferred_label", "")] + list(alt_labels)
        for label in all_labels:
            if label.lower() in window_lower:
                return QAResult(
                    skill_id=ps.skill_id, qa_status="passed_altlabel",
                    evidence=[Evidence(matched_text=label, match_method="altlabel",
                                       char_start=ps.evidence_char_start,
                                       char_end=ps.evidence_char_end)],
                    qa_warnings=warnings)

        # embedding fallback
        try:
            row_emb = getattr(row, "embedding", None)
            if row_emb is not None:
                evidence_emb = self._embedder.embed([ps.evidence_span])[0]
                sim = _cosine(evidence_emb, row_emb)
                if sim >= self._config.evidence_irrelevant_embedding_min:
                    return QAResult(
                        skill_id=ps.skill_id, qa_status="passed_embedding",
                        evidence=[Evidence(matched_text=ps.evidence_span[:100],
                                           match_method="embedding",
                                           char_start=ps.evidence_char_start,
                                           char_end=ps.evidence_char_end,
                                           similarity=sim)],
                        qa_warnings=warnings)
        except Exception:
            pass

        return QAResult(skill_id=ps.skill_id,
                       qa_status="failed_evidence_irrelevant", qa_warnings=warnings)

    def _verify_span(self, jd_raw: str, span: str,
                     char_start: int, char_end: int):
        if 0 <= char_start < char_end <= len(jd_raw):
            actual = jd_raw[char_start:char_end]
            if _normalize(actual) == _normalize(span):
                return True, ""
        pos = _normalize(jd_raw).find(_normalize(span))
        if pos >= 0:
            return True, ""
        return False, "failed_span_fabricated"


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
