from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


VALID_STATUSES = frozenset({
    "ok", "ok_with_warnings", "partial",
    "failed_qa", "failed_schema", "failed_endpoint",
})


class JDSkillsV3(BaseModel):
    id: UUID
    job_id: UUID
    attempt_count: int = 1
    last_attempted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    required_skill_ids: list[str] = Field(default_factory=list)
    preferred_skill_ids: list[str] = Field(default_factory=list)
    required_candidate_ids: list[UUID] = Field(default_factory=list)
    preferred_candidate_ids: list[UUID] = Field(default_factory=list)
    min_years_experience: int | None = None
    education_level: str | None = None
    jd_hash: str
    qa_report: dict = Field(default_factory=dict)
    status: str = "ok"
    error_detail: dict = Field(default_factory=dict)
    ontology_version: str = ""
    selector_model: str = ""
    embedder_model: str = ""
    qa_config_version: str = ""
    selector_config_version: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class JDChunk(BaseModel):
    text: str
    section_label: Literal["skills", "requirements", "qualifications",
                           "responsibilities", "about", "unknown"]
    char_start: int
    char_end: int


class SkillCandidate(BaseModel):
    skill_id: str
    preferred_label: str
    alt_labels: list[str]
    description: str
    retrieval_signals: dict = Field(default_factory=dict)
    similarity: float = 0.0


class Evidence(BaseModel):
    matched_text: str
    match_method: Literal["altlabel", "embedding"]
    char_start: int
    char_end: int
    similarity: float | None = None


class PickedSkill(BaseModel):
    skill_id: str
    requirement_kind: Literal["required", "preferred"]
    evidence_span: str
    evidence_char_start: int
    evidence_char_end: int
    section_label: str
    confidence: float
    llm_reasoning: str = ""


class NewCandidate(BaseModel):
    surface_form: str
    requirement_kind: Literal["required", "preferred"]
    evidence_span: str
    evidence_char_start: int
    evidence_char_end: int
    section_label: str
    confidence: float
    llm_reasoning: str = ""


class LLMMeta(BaseModel):
    model: str = ""
    endpoint: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    prompt_chars: int = 0
    candidate_count: int = 0
    retry_count: int = 0
    max_tokens: int = 4096
    raw_output_snippet: str = ""


class SelectorOutput(BaseModel):
    picked: list[PickedSkill] = Field(default_factory=list)
    new_candidates: list[NewCandidate] = Field(default_factory=list)
    llm_meta: LLMMeta | None = None


class QAResult(BaseModel):
    skill_id: str
    qa_status: Literal["passed_altlabel", "passed_embedding",
                       "failed_span_fabricated", "failed_evidence_irrelevant"]
    evidence: list[Evidence] = Field(default_factory=list)
    qa_warnings: list[str] = Field(default_factory=list)


class DroppedPicked(BaseModel):
    skill_id_attempted: str
    drop_reason: Literal["candidate_id_violation", "evidence_span_violation",
                         "failed_evidence_irrelevant", "failed_span_fabricated"]
    evidence_span_attempted: str = ""
    llm_reasoning: str = ""


class DroppedNewCandidate(BaseModel):
    surface_form_attempted: str
    drop_reason: Literal["evidence_span_violation", "failed_span_fabricated"]
    evidence_span_attempted: str = ""
    llm_reasoning: str = ""


class QAVerificationOutput(BaseModel):
    accepted_picked: list[QAResult] = Field(default_factory=list)
    dropped_picked: list[DroppedPicked] = Field(default_factory=list)
    accepted_new_candidates: list[NewCandidate] = Field(default_factory=list)
    dropped_new_candidates: list[DroppedNewCandidate] = Field(default_factory=list)


class ResolvedCandidate(BaseModel):
    candidate_id: UUID
    is_newly_created: bool
    matched_via: Literal["literal", "embedding_possible_dup", "new"]
    possible_duplicates: list[tuple[str, float]] = Field(default_factory=list)
