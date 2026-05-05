# ATS Market Simulator — Design Spec

Date: 2026-05-04
Status: draft

## Overview

Extend the `ats-score` Python library with a **multi-platform ATS simulator** that scores the same (resume, job description) pair under different real-world ATS platform profiles. The existing `AtsScorer` (generic three-layer scorer) is preserved unchanged.

**Goal**: Simulate how Taleo, Workday, and Greenhouse would score a resume in production, so job seekers and recruiters can understand platform-specific scoring differences.

## Pre-requisites

Before implementation planning, the following must be read/verified:

| Source | What to check |
|--------|--------------|
| `src/ats_score/scorer.py` | `AtsScorer` public API — must not break |
| `src/ats_score/layers/keyword.py` | `KeywordLayer.score()`, `score_batch()` signatures |
| `src/ats_score/layers/semantic.py` | `SemanticLayer` encoder swap pattern |
| `src/ats_score/layers/jobtitle.py` | `JobTitleLayer` input types |
| `src/ats_score/schemas.py` | Existing `Resume`, `JobDescription`, `LayerScore` |
| `src/ats_score/extract.py` | Existing `extract_text()`, `extract_job_titles()` |
| `jobs.jobs` table (Supabase) | Confirm `id` UUID, `job_description`, `job_title` columns exist |

**New code to add to `extract.py`**: A function that extracts required/preferred keywords from JD text deterministically (regex + term frequency). Currently `extract.py` only handles PDF/DOCX parsing and job title extraction. This will be added as part of implementation.

### RiskFlag Return Types

Most detectors return `RiskFlag | None` (single flag). `detect_missing_critical_skills` returns `list[RiskFlag]` because one "missing critical skills" event produces multiple flags — one per missing required skill, each with its own `severity`. Callers MUST unpack with `extend()` or equivalent:

```python
result = detect_missing_critical_skills(missing, config)
if result:
    flags.extend(result)  # list[RiskFlag], not a single flag
```

## 1. Package Structure

```
ats_score/
  __init__.py
  schemas.py              # scoring domain schemas (enhanced)
  scorer.py               # existing AtsScorer — kept, not modified
  extract.py              # existing extractors — kept
  layers/
    keyword.py            # existing BM25S layer
    semantic.py           # existing BGE layer
    jobtitle.py           # existing JobBERT-v3 layer
    section.py            # NEW: Greenhouse section split
    risk.py               # NEW: shared risk flag detectors
  platforms/
    __init__.py
    base.py               # PlatformScorer ABC
    registry.py           # get_platform_scorer(), list_platforms()
    taleo.py              # TaleoScorer
    workday.py            # WorkdayScorer
    greenhouse.py         # GreenhouseScorer
  storage/
    __init__.py
    client.py             # AtsStorage — Supabase read/write
    models.py             # ResumeRecord, ScoreRecord
```

Principles:
- `schemas.py`: scoring domain only (`Platform`, `PlatformScore`, `Evidence`, `RiskFlag`, `ScorerConfig`)
- `storage/models.py`: DB records only (`ResumeRecord`, `ScoreRecord`)
- `layers/`: shared scoring utilities usable by any platform scorer
- `platforms/`: one file per platform scorer; each owns its layer composition, weights, thresholds, risk rules, evidence formatting
- Existing `AtsScorer` public API is **not** broken

## 2. PlatformScorer ABC (`platforms/base.py`)

```python
class PlatformScorer(ABC):
    config: ScorerConfig   # class attribute, not abstract property

    @property
    @abstractmethod
    def platform(self) -> Platform:
        ...

    @abstractmethod
    def score(self, resume: Resume, jd: JobDescription) -> PlatformScore:
        ...

    def score_batch(
        self,
        resumes: list[Resume],
        jd: JobDescription,
    ) -> list[PlatformScore]:
        return [self.score(resume, jd) for resume in resumes]
```

`score_batch` has a default implementation; Workday/Greenhouse may override later for batched embedding optimization.

```python
@dataclass
class ScorerConfig:
    scorer_version: str             # "1.0.0"
    weights: dict[str, float]       # layer weights — platform-specific
    thresholds: dict[str, float]    # "min_keyword_coverage": 0.65, ...
    risk_rules: dict[str, bool]     # "keyword_gap": True, "keyword_stuffing": False, ...
    risk_severity_map: dict[str, str]  # "keyword_gap": "high", ...
    model_versions: dict[str, str]  # {"bge": "bge-base-en-v1.5", "jobbert": "v3", ...}
```

`config` is stored in `PlatformScore` for audit and written to `ats_scores.config` for reproducibility.

### weighted_average_available helper

```python
def weighted_average_available(
    layers: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Only fuse available layers. Renormalize weights.
    Returns 0.0 if no layers have data; scorer MUST add risk_flag
    "insufficient_data" in that case."""
    active = {k: v for k, v in weights.items() if k in layers}
    total_w = sum(active.values())
    if total_w == 0:
        return 0.0
    return sum(layers[k] * active[k] for k in active) / total_w
```

## 3. Platform Enum & Score Schemas (`schemas.py`)

```python
class Platform(str, Enum):
    TALEO_LEGACY = "taleo_legacy"
    WORKDAY_SEMANTIC = "workday_semantic"
    GREENHOUSE_SCORECARD = "greenhouse_scorecard"

class RiskFlag(BaseModel):
    code: str                          # "keyword_gap", "keyword_stuffing", "title_mismatch",
                                       # "missing_critical_skills", "experience_gap",
                                       # "education_mismatch", "insufficient_data", ...
    severity: Literal["low", "medium", "high"]
    detail: str = ""

class MatchedEvidence(BaseModel):
    """Why the resume scored — used for explanation."""
    category: str              # "skill" | "experience" | "title" | "education" | "project"
    jd_term: str
    resume_term: str
    match_type: str            # "exact" | "normalized" | "semantic" | "section"
    confidence: float = 1.0

class MissingEvidence(BaseModel):
    """What is missing — used to guide resume optimization."""
    category: str              # "required_skill" | "preferred_skill" | "experience" | "education"
    jd_term: str
    severity: Literal["low", "medium", "high"] = "medium"
    section: str | None = None # "skills" | "experience" | ... — Greenhouse per-section grouping

class PlatformScore(BaseModel):
    platform: Platform
    final_score: float                    # [0, 100]
    layers: dict[str, LayerScore]         # "keyword" | "semantic" | "section_skills" | "jobtitle" | ...
    risk_flags: list[RiskFlag]
    matched_evidence: list[MatchedEvidence]
    missing_evidence: list[MissingEvidence]
    config: ScorerConfig
```

Existing `Resume`, `JobDescription`, and `LayerScore` are reused unchanged.

## 4. Three Scorer Algorithms

### 4.1 TaleoScorer — Deterministic Keyword Gate

**Simulates**: Oracle Taleo / legacy ATS platforms

**Layers**: keyword only. No semantic expansion, no synonym handling, no job title matching.

```
score(resume, jd):
  1. required_keywords, preferred_keywords ← extract from jd.required_skills (fallback: deterministic extractor from extract.py)
     NO LLM extraction inside the scorer.
  2. resume_chunks ← split resume into bullet/sentence chunks
  3. bm25_chunk_score ← BM25 on chunks vs JD as query, max chunk score
  4. required_coverage = matched_required / total_required
  5. preferred_coverage = matched_preferred / total_preferred
  6. final_score = 0.70 * required_coverage + 0.20 * preferred_coverage + 0.10 * bm25_chunk_score
     → scale to [0, 100]
  7. Risk (explicit per-detector calls, not generic loop):
     - detect_keyword_gap(...) with config.thresholds
     - section_coverage handled inline (simple presence check, not a shared detector)
  8. Evidence: exact matched/missing JD term pairs, tagged "required_skill" or "preferred_skill"
```

Key design decisions:
- BM25 is NOT run on a single-document index — resume is chunked for meaningful IDF
- `keyword_coverage` uses only required/preferred keywords, not all tokens ("we", "the", etc.)
- Thresholds (`min_required_coverage`, `high_risk_coverage`) live in `config.thresholds`, not hardcoded

### 4.2 WorkdayScorer — Skills Taxonomy + Semantic

**Simulates**: Workday HCM / modern semantic ATS

**Layers**: skills normalization + semantic + job title

```
score(resume, jd):
  1. skills ← extract from jd.required_skills (deterministic fallback if empty)
  2. normalize skills: lowercase, stemming, abbreviation expansion (static lookup table in WorkdayScorer, e.g. "NLP" → "natural language processing")
  3. skills_score ← jaccard_weighted(normalized_resume_skills, normalized_jd_skills)
  4. semantic_score ← BGE cosine(resume, jd) → [0, 1]
  5. title_score ← JobBERT-v3 best cosine(resume_titles, jd_title)
  6. weighted_fusion ← weighted_average_available(layers, weights)
     weights: skills=0.25, semantic=0.50, title=0.25
  7. Risk (explicit calls):
     - detect_keyword_stuffing(...) → risk_flag only, does NOT subtract from score unless extreme
     - detect_title_mismatch(...)
     - detect_missing_critical_skills(...)
  8. Evidence: normalized skill matches, job title alignment
```

### 4.3 GreenhouseScorer — Section-Level Scorecard

**Simulates**: Greenhouse Recruiting / structured scorecard ATS

**Layers**: per-section keyword + semantic + job title

```
score(resume, jd):
  1. SectionLayer.split(resume) → {summary, skills, experience, projects, education}
  2. SectionLayer.split(jd) → corresponding requirement sections
  3. Per-section BM25 scores:
     - section_skills:      BM25S(resume_skills_section,  jd_skills_requirements)     * 0.20
     - section_experience:  BM25S(resume_experience_section, jd_experience_requirements) * 0.25
     - section_projects:    BM25S(resume_projects_section, jd_projects_requirements)   * 0.15
     - section_education:   BM25S(resume_education_section, jd_education_requirements) * 0.05
  4. semantic_score ← BGE cosine(full_resume, full_jd) → * 0.25
  5. title_score ← JobBERT-v3 → * 0.10
  6. weighted_fusion ← weighted_average_available(layers, weights)
  7. Risk:
     - detect_keyword_gap(...), detect_keyword_stuffing(...)
     - detect_experience_gap(...), detect_education_mismatch(...)
     - detect_title_mismatch(...), detect_missing_critical_skills(...)
     - section_coverage: flag sections not found on resume
  8. Evidence: grouped by section, matched and missing per section
```

### Platform Comparison

| | Taleo | Workday | Greenhouse |
|---|---|---|---|
| Layer count | 1 | 3 | 5 |
| Synonym handling | None | Skill normalization | Section context |
| Semantic layer | None | BGE 768d | BGE 768d |
| Section parsing | None | None | Regex header-based |
| Anti-stuffing | BM25 saturation | Repetition density | Repetition density |
| Score range | [0, 100] | [0, 100] | [0, 100] |

## 5. layers/risk.py — Shared Risk Detectors

Pure functions, no side effects. Each scorer explicitly calls the subset it supports.

```python
def detect_keyword_gap(
    matched_required: int, total_required: int,
    matched_preferred: int, total_preferred: int,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Taleo / Greenhouse: JD required keyword coverage below threshold."""

def detect_keyword_stuffing(
    resume_text: str, jd_text: str,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Workday / Greenhouse: unnatural term repetition density."""

def detect_title_mismatch(
    title_score: float, config: ScorerConfig,
) -> RiskFlag | None:
    """Workday / Greenhouse: job title similarity too low."""

def detect_missing_critical_skills(
    missing: list[MissingEvidence], config: ScorerConfig,
) -> list[RiskFlag]:
    """Workday / Greenhouse: JD required skills absent from resume."""

def detect_experience_gap(
    jd_years: int | None, resume_years: int | None,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Greenhouse: experience years shortfall."""

def detect_education_mismatch(
    jd_degree_level: str | None, resume_degree_level: str | None,
    config: ScorerConfig,
) -> RiskFlag | None:
    """Greenhouse: degree/certification mismatch."""
```

Scorers enable detectors explicitly via `config.risk_rules` and call them directly. No generic dynamic dispatcher in MVP.

```python
# Inside TaleoScorer.score():
flags: list[RiskFlag] = []
if self.config.risk_rules.get("keyword_gap", False):
    flag = detect_keyword_gap(matched_required, total_required, ...)
    if flag:
        flags.append(flag)
```

### 5.1 KeywordLayer Extensions for Chunked/Section Modes

The existing `KeywordLayer` works on full document pairs (resume_text, jd_text). It does NOT support chunked input (Taleo) or section-scoped input (Greenhouse). A lightweight `ChunkedKeywordScorer` wrapper will be added to `layers/keyword.py` that exposes:

```python
def score_chunks(chunks: list[str], query_text: str) -> float
def score_sections(sections: dict[str, str], query_sections: dict[str, str]) -> dict[str, float]
```

This avoids modifying the existing `KeywordLayer` API while serving both Taleo (chunk mode) and Greenhouse (section mode).

## 6. layers/section.py — Regex Section Split

Greenhouse only in MVP. No LLM section parsing.

```python
class SectionLayer:
    """Detect named sections by header regex, slice text from header to next header."""

    SECTION_PATTERNS = {
        "summary":    r"(?im)^\s*(professional\s+summary|profile|objective)\s*:?\s*$",
        "skills":     r"(?im)^\s*(skills|technical\s+skills|core\s+competenc(?:y|ies))\s*:?\s*$",
        "experience": r"(?im)^\s*(work\s+experience|professional\s+experience|employment|experience)\s*:?\s*$",
        "projects":   r"(?im)^\s*(projects|portfolio|open\s+source)\s*:?\s*$",
        "education":  r"(?im)^\s*(education|academic|certification|certifications)\s*:?\s*$",
    }

    def split(self, text: str) -> dict[str, str]:
        """
        Detect known section headers with multiline regex.
        Slice each section from its header to the next detected header.
        Return only non-empty sections.
        """
        ...

    def detect_sections(self, text: str) -> list[str]:
        """Return ordered list of section names found."""
        ...
```

Uses `(?im)^...$` anchors to avoid matching "skills" in body text.

## 7. Registry (`platforms/registry.py`)

```python
_REGISTRY: dict[Platform, type[PlatformScorer]] = {}

def register(platform: Platform, scorer_cls: type[PlatformScorer]) -> None: ...
def get_platform_scorer(platform: Platform, **overrides) -> PlatformScorer: ...
def list_platforms() -> list[Platform]: ...
```

Scorers self-register at import time in their `__init__.py` or module body.

### config_hash Specification

`config_hash` is computed as:

```python
import hashlib, json

def compute_config_hash(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
```

Key design: sorted keys, no whitespace, SHA-256 truncated to 16 hex chars. This MUST be a module-level utility shared between scorer and storage layers — not duplicated.

`ScorerConfig` is a dataclass; convert to dict via `dataclasses.asdict(config)` before feeding to `compute_config_hash`.

## 8. Storage (`storage/`)

### 8.1 Supabase Tables (schema: `jobs`)

**Pre-existing table `jobs.jobs`** (referenced by FK, not modified):

```sql
-- Already exists:
CREATE TABLE jobs.jobs (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    source TEXT,
    job_title TEXT,
    company_name TEXT,
    location TEXT,
    job_description TEXT,
    apply_url TEXT,
    external_url TEXT,
    raw_record JSONB,
    first_seen_at TIMESTAMPTZ DEFAULT now(),
    last_seen_at TIMESTAMPTZ DEFAULT now(),
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);
-- 332 rows as of 2026-05-04
```

Key columns used by the simulator: `id` (FK target), `job_title`, `job_description`.

**New tables:**

```sql
CREATE TABLE jobs.ats_resumes (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    resume_hash TEXT UNIQUE NOT NULL,
    raw_text TEXT NOT NULL,
    parsed_json JSONB DEFAULT '{}'::jsonb,
    job_titles TEXT[] DEFAULT '{}'::text[],
    skills TEXT[] DEFAULT '{}'::text[],
    source_format TEXT DEFAULT 'text',
    label TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE jobs.ats_scores (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES jobs.jobs(id) ON DELETE CASCADE,
    resume_id UUID NOT NULL REFERENCES jobs.ats_resumes(id) ON DELETE CASCADE,

    platform TEXT NOT NULL CHECK (
      platform IN (
        'taleo_legacy',
        'workday_semantic',
        'greenhouse_scorecard'
      )
    ),

    final_score NUMERIC(5,2) NOT NULL CHECK (
      final_score >= 0 AND final_score <= 100
    ),

    layer_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
    risk_flags JSONB NOT NULL DEFAULT '[]'::jsonb,
    matched_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    missing_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,

    scorer_version TEXT NOT NULL,
    model_versions JSONB NOT NULL DEFAULT '{}'::jsonb,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    config_hash TEXT NOT NULL,

    created_at TIMESTAMPTZ DEFAULT now(),

    UNIQUE (job_id, resume_id, platform, scorer_version, config_hash)
);

CREATE INDEX idx_ats_scores_job_latest
ON jobs.ats_scores (job_id, created_at DESC);

CREATE INDEX idx_ats_scores_resume_latest
ON jobs.ats_scores (resume_id, created_at DESC);

CREATE INDEX idx_ats_scores_platform
ON jobs.ats_scores (platform);
```

### 8.2 Pydantic Models (`storage/models.py`)

```python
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
    created_at: datetime
```

### 8.3 AtsStorage Methods (`storage/client.py`)

```python
class AtsStorage:
    def __init__(self, supabase_client): ...

    # Resume — hash-based dedupe
    def upsert_resume(self, resume: ResumeRecord) -> ResumeRecord: ...

    # Score — idempotent under (job_id, resume_id, platform, scorer_version, config_hash)
    # Returns existing row if duplicate, inserts otherwise. Does NOT overwrite.
    def upsert_score_result(self, score: ScoreRecord) -> ScoreRecord: ...

    def get_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]: ...
    def get_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]: ...
    def get_latest_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]: ...
    def get_latest_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]: ...
```

`upsert_score_result` is idempotent: same (job_id, resume_id, platform, scorer_version, config_hash) returns the existing row without modification. Different scorer_version or config_hash inserts a new row, preserving audit history.

## 9. End-to-End Flow

```
CLI / script / API
  ├── 1. fetch job from jobs.jobs (by id)
  ├── 2. construct JobDescription from job.job_description + job.job_title
  ├── 3. upsert_resume(resume_hash, raw_text, ...) → resume_id
  ├── 4. for platform in [taleo_legacy, workday_semantic, greenhouse_scorecard]:
  │       scorer = get_platform_scorer(platform)
  │       result = scorer.score(resume, jd)               # → PlatformScore
  │       upsert_score_result(job_id, resume_id, result)  # idempotent write
  └── 5. return {platform: score} for all three platforms
```

## 10. Non-Goals (MVP)

- No LLM calls inside any scorer (scorers are deterministic, reproducible, low-cost)
- No full Pipeline architecture (not needed for three structurally different platforms)
- No config-driven single-scorer approach (platform differences are structural, not parametric)
- No real-time API/web UI (library first; CLI wrapper acceptable)
- No stored embedding vectors in `ats_scores` (storage is audit-lite, not full trace)
- No ConFit-v2 (model weights unavailable; BGE is the open fallback)
- No `score_batch` optimization for Workday/Greenhouse (use naive loop; override later)

## 11. Test Plan

| Layer | What to test |
|-------|-------------|
| `layers/risk.py` | Each detector: normal case, edge case (empty input, extreme values), threshold boundary |
| `layers/section.py` | Section detection on real resume formats, boundary slicing, empty sections |
| `TaleoScorer` | Required/preferred coverage math, chunk BM25, 0 keywords edge case, evidence output |
| `WorkdayScorer` | Skill normalization, available-layer fusion, stuffing risk (not score penalty), missing title fallback |
| `GreenhouseScorer` | Per-section scoring, missing sections (renormalize), education mismatch, experience gap |
| `registry.py` | get_platform_scorer for all three platforms, list_platforms, unknown platform raises |
| `AtsStorage` | upsert_resume dedupe, upsert_score_result idempotent under UNIQUE constraint, get_latest_* queries |
| Integration | Full flow: resume + JD → three PlatformScores → stored in Supabase → retrieved via get_latest |

Existing 38 tests for `AtsScorer`, `KeywordLayer`, `SemanticLayer`, `JobTitleLayer`, and `extract.py` must continue to pass.
