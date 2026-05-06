from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class ResumeRecord(BaseModel):
    id: UUID
    resume_hash: str
    raw_text: str
    parsed_json: dict = Field(default_factory=dict)
    job_titles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    source_format: str = "text"
    label: str = ""
    created_at: datetime


class ScoreRecord(BaseModel):
    id: UUID
    job_id: UUID
    resume_id: UUID
    platform: str
    final_score: float
    layer_scores: dict = Field(default_factory=dict)
    risk_flags: list[dict] = Field(default_factory=list)
    matched_evidence: list[dict] = Field(default_factory=list)
    missing_evidence: list[dict] = Field(default_factory=list)
    scorer_version: str
    model_versions: dict = Field(default_factory=dict)
    config: dict = Field(default_factory=dict)
    config_hash: str
    jd_structured_id: UUID | None = None
    scorer_input_source: str = "jd_structured"
    created_at: datetime
