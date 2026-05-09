from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Resume(BaseModel):
    raw_text: str
    job_titles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    source: str = ""


class JobDescription(BaseModel):
    raw_text: str
    job_title: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class LayerScore(BaseModel):
    score: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class AtsScore(BaseModel):
    keyword: LayerScore = Field(default_factory=LayerScore)
    semantic: LayerScore = Field(default_factory=LayerScore)
    jobtitle: LayerScore = Field(default_factory=LayerScore)
    final_score: float = 0.0
    risk_flags: list[str] = Field(default_factory=list)


class Platform(str, Enum):
    TALEO_LEGACY = "taleo_legacy"
    WORKDAY_SEMANTIC = "workday_semantic"
    GREENHOUSE_SCORECARD = "greenhouse_scorecard"
    QUICK_PROXY = "quick_proxy"


@dataclasses.dataclass
class ScorerConfig:
    scorer_version: str             # e.g. "1.0.0"
    weights: dict[str, float]       # layer weights — platform-specific
    thresholds: dict[str, float]    # "min_keyword_coverage": 0.65, etc.
    risk_rules: dict[str, bool]     # "keyword_gap": True, etc.
    risk_severity_map: dict[str, str]  # "keyword_gap": "high", etc.
    model_versions: dict[str, str]  # {"bge": "bge-base-en-v1.5", ...}


class RiskFlag(BaseModel):
    code: str        # "keyword_gap", "keyword_stuffing", "title_mismatch",
                     # "missing_critical_skills", "experience_gap",
                     # "education_mismatch", "insufficient_data"
    severity: Literal["low", "medium", "high"]
    detail: str = ""


class MatchedEvidence(BaseModel):
    category: str       # "skill" | "experience" | "title" | "education" | "project"
    jd_term: str
    resume_term: str
    match_type: str     # "exact" | "normalized" | "semantic" | "section"
    confidence: float = 1.0


class MissingEvidence(BaseModel):
    category: str       # "required_skill" | "preferred_skill" | "experience" | "education"
    jd_term: str
    severity: Literal["low", "medium", "high"] = "medium"
    section: str | None = None  # "skills" | "experience" | ...


class PlatformScore(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)  # needed for ScorerConfig dataclass

    platform: Platform
    final_score: float                    # [0, 100]
    layers: dict[str, LayerScore]         # uses existing LayerScore
    risk_flags: list[RiskFlag]
    matched_evidence: list[MatchedEvidence]
    missing_evidence: list[MissingEvidence]
    config: ScorerConfig
