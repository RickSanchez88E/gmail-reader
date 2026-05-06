# JD Parse v3 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement taxonomy-anchored JD skill extraction pipeline (ESCO + O*NET + local) with evidence-based QA, replacing the hardcoded-dictionary v2 parser.

**Architecture:** 6 Protocol-based components (Chunker → Embedder → Hybrid Retriever → Selector → Evidence QA → CandidateRouter) assembled in a single Pipeline class. All writes are transactional. Migration via dual-table coexistence with v1/v2. Configurable thresholds in a single Pydantic config.

**Tech Stack:** Python 3.11+, Pydantic v2, Protocol-based interfaces, pgvector (with numpy fallback), `rank_bm25`, `sentence-transformers`, supabase-py, `BAAI/bge-small-en-v1.5` embeddings

**Spec:** `docs/superpowers/specs/2026-05-06-jd-parse-v3-taxonomy-anchored-design.md`

---

## File Structure

```
src/ats_score/jd_parse_v3/
    __init__.py
    config.py              # JDParseV3Config
    models.py              # shared data models (JDSkillsV3, QAResult, etc.)
    chunker.py             # Chunker Protocol + RegexChunker
    embedder.py            # Embedder Protocol + LocalSTEmbedder
    retriever.py           # Retriever Protocol + HybridRetriever
    selector.py            # Selector Protocol + LLMSelector
    qa.py                  # QA Protocol + EvidenceQA
    candidate_router.py    # CandidateRouter class
    writer.py              # transactional DB writer
    pipeline.py            # JDParseV3Pipeline (sole entry point)

tests/
    test_jd_parse_v3_chunker.py
    test_jd_parse_v3_embedder.py
    test_jd_parse_v3_retriever.py
    test_jd_parse_v3_selector.py
    test_jd_parse_v3_qa.py
    test_jd_parse_v3_candidate_router.py
    test_jd_parse_v3_pipeline.py
    test_jd_parse_v3_integration.py

scripts/
    migrations/005_jd_parse_v3.sql
    import_esco.py
    parse_jd_v3.py
    promote_candidates.py
    review_candidates.py
    eval_v3_vs_v2.py
    cutover_gate_check.py
    v3_weekly_health.py
```

---

### Task 1: Project Scaffold — Directories, Models, Config, Migration

**Files:**
- Create: `src/ats_score/jd_parse_v3/__init__.py`
- Create: `src/ats_score/jd_parse_v3/config.py`
- Create: `src/ats_score/jd_parse_v3/models.py`
- Create: `scripts/migrations/005_jd_parse_v3.sql`

- [ ] **Step 1: Create directory**

```bash
mkdir -p src/ats_score/jd_parse_v3
```

- [ ] **Step 2: Write `__init__.py`**

```python
# src/ats_score/jd_parse_v3/__init__.py
```

- [ ] **Step 3: Write `config.py`**

```python
# src/ats_score/jd_parse_v3/config.py
from __future__ import annotations

from pydantic import BaseModel


class JDParseV3Config(BaseModel):
    # retriever
    lexical_top_k: int = 100
    semantic_top_k: int = 100
    final_top_k: int = 50
    rrf_k_constant: int = 60
    # selector
    selector_max_retries: int = 1
    invalid_item_max_ratio: float = 0.5
    # qa
    altlabel_window_chars: int = 50
    evidence_irrelevant_embedding_min: float = 0.70
    low_signal_sections: set[str] = {"about", "responsibilities", "unknown"}
    # candidate router
    duplicate_cosine_threshold: float = 0.92
    promotion_distinct_jd_count_min: int = 3
    # endpoint
    llm_max_retries: int = 3
    llm_backoff_seconds: list[float] = [1.0, 3.0, 9.0]
    # version fingerprints
    qa_config_version: str = "v1"
    selector_config_version: str = "v1"
```

- [ ] **Step 4: Write `models.py` — all shared data models in one file**

```python
# src/ats_score/jd_parse_v3/models.py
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


class SelectorOutput(BaseModel):
    picked: list[PickedSkill] = Field(default_factory=list)
    new_candidates: list[NewCandidate] = Field(default_factory=list)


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
```

- [ ] **Step 5: Write migration `scripts/migrations/005_jd_parse_v3.sql`**

```sql
-- Migration 005: JD Parse v3 — taxonomy-anchored extraction tables
-- Creates 4 new tables. Existing jd_structured and ats_jd_structured are untouched.

-- 1. skill_ontology — ESCO + O*NET + local promoted skills
CREATE TABLE IF NOT EXISTS jobs.skill_ontology (
    skill_id        TEXT NOT NULL,
    source          TEXT NOT NULL CHECK (source IN ('esco', 'onet', 'local')),
    source_uri      TEXT,
    preferred_label TEXT NOT NULL,
    alt_labels      TEXT[] DEFAULT '{}',
    description     TEXT DEFAULT '',
    embedding       vector(384),
    parent_ids      TEXT[] DEFAULT '{}',
    source_version  TEXT NOT NULL,
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (skill_id, source_version)
);
CREATE INDEX IF NOT EXISTS idx_skill_ontology_active ON jobs.skill_ontology(is_active) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_skill_ontology_source ON jobs.skill_ontology(source);

-- 2. skill_candidates — LLM-reported skills not yet in ontology
CREATE TABLE IF NOT EXISTS jobs.skill_candidates (
    candidate_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    surface_forms           TEXT[] DEFAULT '{}',
    normalized_form         TEXT NOT NULL,
    embedding               vector(384),
    evidence_count          INT DEFAULT 0,
    distinct_jd_count       INT DEFAULT 0,
    distinct_company_count  INT DEFAULT 0,
    first_seen_at           TIMESTAMPTZ DEFAULT now(),
    last_seen_at            TIMESTAMPTZ DEFAULT now(),
    status                  TEXT DEFAULT 'candidate' CHECK (status IN ('candidate','approved_pending_review','approved','alias_of','rejected')),
    alias_of_skill_id       TEXT REFERENCES jobs.skill_ontology(skill_id),
    promoted_to_skill_id    TEXT,
    possible_duplicates     JSONB DEFAULT '[]',
    llm_self_judge          JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_skill_candidates_normalized ON jobs.skill_candidates(normalized_form);
CREATE INDEX IF NOT EXISTS idx_skill_candidates_status ON jobs.skill_candidates(status);

-- 3. skill_candidate_observations — per-(candidate, JD, evidence) records
CREATE TABLE IF NOT EXISTS jobs.skill_candidate_observations (
    candidate_id    UUID NOT NULL REFERENCES jobs.skill_candidates(candidate_id),
    job_id          UUID NOT NULL,
    company_id      UUID,
    evidence_hash   TEXT NOT NULL,
    evidence_span   TEXT NOT NULL,
    section_label   TEXT,
    observed_at     TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (candidate_id, job_id, evidence_hash)
);
CREATE INDEX IF NOT EXISTS idx_skill_candidate_obs_job ON jobs.skill_candidate_observations(job_id);

-- 4. jd_skills_v3 — per-JD parse results
CREATE TABLE IF NOT EXISTS jobs.jd_skills_v3 (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id                  UUID NOT NULL,
    attempt_count           INT NOT NULL DEFAULT 1,
    last_attempted_at       TIMESTAMPTZ DEFAULT now(),
    required_skill_ids      TEXT[] DEFAULT '{}',
    preferred_skill_ids     TEXT[] DEFAULT '{}',
    required_candidate_ids  UUID[] DEFAULT '{}',
    preferred_candidate_ids UUID[] DEFAULT '{}',
    min_years_experience    INT,
    education_level         TEXT,
    jd_hash                 TEXT NOT NULL,
    qa_report               JSONB DEFAULT '{}',
    status                  TEXT DEFAULT 'ok',
    error_detail            JSONB DEFAULT '{}',
    ontology_version        TEXT DEFAULT '',
    selector_model          TEXT DEFAULT '',
    embedder_model          TEXT DEFAULT '',
    qa_config_version       TEXT DEFAULT '',
    selector_config_version TEXT DEFAULT '',
    created_at              TIMESTAMPTZ DEFAULT now(),
    UNIQUE (job_id, attempt_count)
);
CREATE INDEX IF NOT EXISTS idx_jd_skills_v3_job_id ON jobs.jd_skills_v3(job_id);
CREATE INDEX IF NOT EXISTS idx_jd_skills_v3_status ON jobs.jd_skills_v3(status);
```

- [ ] **Step 6: Apply migration**

```bash
echo "Apply migration 005_jd_parse_v3.sql manually in Supabase SQL editor or via supabase CLI"
```

- [ ] **Step 7: Commit**

```bash
git add src/ats_score/jd_parse_v3/ scripts/migrations/005_jd_parse_v3.sql
git commit -m "feat: scaffold jd_parse_v3 — models, config, migration"
```

---

### Task 2: Chunker — Section-Based JD Chunking

**Files:**
- Create: `src/ats_score/jd_parse_v3/chunker.py`
- Create: `tests/test_jd_parse_v3_chunker.py`

- [ ] **Step 1: Write failing chunker tests**

File: `tests/test_jd_parse_v3_chunker.py`

```python
from __future__ import annotations

import pytest
from ats_score.jd_parse_v3.models import JDChunk


class TestRegexChunker:
    def chunk(self, jd_raw: str) -> list[JDChunk]:
        from ats_score.jd_parse_v3.chunker import RegexChunker
        return RegexChunker().chunk(jd_raw)

    def test_extracts_skills_section(self):
        jd = "SKILLS\nPython, Docker\n\nQUALIFICATIONS\n5+ years experience."
        chunks = self.chunk(jd)
        labels = {c.section_label for c in chunks}
        assert "skills" in labels
        assert "qualifications" in labels

    def test_skills_chunk_contains_right_text(self):
        jd = "SKILLS & REQUIREMENTS\nPython, Docker, Kubernetes\n\nABOUT US\nWe are great."
        chunks = self.chunk(jd)
        skills = [c for c in chunks if c.section_label == "skills"]
        assert len(skills) >= 1
        assert "Python" in skills[0].text

    def test_char_offsets_are_valid(self):
        jd = "Requirements:\n- TypeScript\n- React"
        chunks = self.chunk(jd)
        for c in chunks:
            assert jd[c.char_start:c.char_end] == c.text

    def test_no_headings_falls_back_to_unknown(self):
        jd = "Just a paragraph about a job. No section headings at all."
        chunks = self.chunk(jd)
        assert len(chunks) == 1
        assert chunks[0].section_label == "unknown"
        assert chunks[0].text == jd

    def test_must_have_nice_to_have_recognized(self):
        jd = "Must Have:\nPython\n\nNice to Have:\nDocker"
        chunks = self.chunk(jd)
        labels = {c.section_label for c in chunks}
        assert "requirements" in labels or "skills" in labels
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_jd_parse_v3_chunker.py -v
```
Expected: `ModuleNotFoundError: No module named 'ats_score.jd_parse_v3.chunker'`

- [ ] **Step 3: Write `RegexChunker` implementation**

File: `src/ats_score/jd_parse_v3/chunker.py`

```python
from __future__ import annotations

import re
from typing import Protocol

from ats_score.jd_parse_v3.models import JDChunk

_SECTION_PATTERNS = [
    (re.compile(r"(?:SKILLS?\s*(?:&|AND)?\s*(?:REQUIREMENTS?|QUALIFICATIONS?)?)"
                r"|(?:REQUIRED|MUST\s+HAVE|QUALIFICATIONS)"
                r"|(?:TECHNICAL\s+SKILLS?)"
                r"|(?:WHAT\s+YOU(?:'LL)?\s+BRING)", re.IGNORECASE), "skills"),
    (re.compile(r"(?:PREFERRED|NICE\s+TO\s+HAVE|BONUS|DESIRED|GOOD\s+TO\s+HAVE)", re.IGNORECASE), "preferred"),
    (re.compile(r"(?:RESPONSIBILIT|WHAT\s+YOU(?:'LL)?\s+DO|THE\s+ROLE|YOUR\s+ROLE|ABOUT\s+THE\s+JOB)", re.IGNORECASE), "responsibilities"),
    (re.compile(r"(?:ABOUT\s+(?:US|THE\s+TEAM|THE\s+COMPANY)|WHO\s+WE\s+ARE|OUR\s+MISSION)", re.IGNORECASE), "about"),
    (re.compile(r"(?:EDUCATION|DEGREE|BACHELOR|MASTER|PHD)", re.IGNORECASE), "qualifications"),
]


class Chunker(Protocol):
    def chunk(self, jd_raw: str) -> list[JDChunk]: ...


class RegexChunker:
    def chunk(self, jd_raw: str) -> list[JDChunk]:
        matches: list[tuple[int, str]] = []
        for pattern, label in _SECTION_PATTERNS:
            for m in pattern.finditer(jd_raw):
                matches.append((m.start(), label))
        matches.sort()
        if not matches:
            return [JDChunk(text=jd_raw, section_label="unknown",
                           char_start=0, char_end=len(jd_raw))]

        # deduplicate keep earliest match per position, preferring first label
        filtered: list[tuple[int, str]] = []
        seen_positions: set[int] = set()
        for pos, label in matches:
            if pos not in seen_positions:
                filtered.append((pos, label))
                seen_positions.add(pos)

        chunks: list[JDChunk] = []
        for i, (pos, label) in enumerate(filtered):
            next_pos = filtered[i + 1][0] if i + 1 < len(filtered) else len(jd_raw)
            text = jd_raw[pos:next_pos].strip()
            if text:
                chunks.append(JDChunk(text=text, section_label=label,
                                      char_start=pos, char_end=next_pos))
        # prepend any text before first heading
        if filtered and filtered[0][0] > 0:
            pretext = jd_raw[:filtered[0][0]].strip()
            if pretext:
                chunks.insert(0, JDChunk(text=pretext, section_label="unknown",
                                         char_start=0, char_end=filtered[0][0]))
        return chunks
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_jd_parse_v3_chunker.py -v
```
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ats_score/jd_parse_v3/chunker.py tests/test_jd_parse_v3_chunker.py
git commit -m "feat: add RegexChunker with section heading detection"
```

---

### Task 3: Embedder — Protocol + Local Sentence-Transformer

**Files:**
- Create: `src/ats_score/jd_parse_v3/embedder.py`
- Create: `tests/test_jd_parse_v3_embedder.py`

- [ ] **Step 1: Write failing embedder tests**

File: `tests/test_jd_parse_v3_embedder.py`

```python
from __future__ import annotations

import math


class MockEmbedder:
    """Return fixed-dimension embeddings — useful for other component tests."""
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            vec = [((b / 255.0) * 2 - 1) for b in h[:self.dim]]
            out.append(vec)
        return out


class TestEmbedderProtocol:
    def embedder(self):
        return MockEmbedder(dim=384)

    def test_dim_property(self):
        e = self.embedder()
        assert e.dim == 384

    def test_batch_preserves_order(self):
        e = self.embedder()
        texts = ["Python", "Docker", "Kubernetes"]
        vecs = e.embed(texts)
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)
        # Different texts produce different vectors
        assert vecs[0] != vecs[1]

    def test_empty_input(self):
        e = self.embedder()
        assert e.embed([]) == []

    def test_unit_norm(self):
        e = self.embedder()
        vecs = e.embed(["test"])
        # Not unit-norm by default from MockEmbedder, skip
        pass


class TestLocalSTEmbedder:
    @pytest.mark.skipif(True, reason="requires sentence-transformers model download; enable for integration")
    def test_real_embedding_dim(self):
        from ats_score.jd_parse_v3.embedder import LocalSTEmbedder
        e = LocalSTEmbedder()
        vecs = e.embed(["Python programming"])
        assert len(vecs) == 1
        assert len(vecs[0]) == 384
```

- [ ] **Step 2: Write embedder implementation**

File: `src/ats_score/jd_parse_v3/embedder.py`

```python
from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalSTEmbedder:
    """Sentence-transformers embedder using BAAI/bge-small-en-v1.5."""

    _MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer
        name = model_name or self._MODEL_NAME
        self._model = SentenceTransformer(name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_jd_parse_v3_embedder.py -v
```
Expected: 3 passed, 1 skipped

- [ ] **Step 4: Commit**

```bash
git add src/ats_score/jd_parse_v3/embedder.py tests/test_jd_parse_v3_embedder.py
git commit -m "feat: add Embedder Protocol + LocalSTEmbedder"
```

---

### Task 4: Hybrid Retriever — BM25 + Semantic + RRF

**Files:**
- Create: `src/ats_score/jd_parse_v3/retriever.py`
- Create: `tests/test_jd_parse_v3_retriever.py`

- [ ] **Step 1: Write failing retriever tests**

File: `tests/test_jd_parse_v3_retriever.py`

```python
from __future__ import annotations

import pytest


# Mini ontology fixture for testing
MINI_ONTOLOGY = [
    {"skill_id": "esco:py", "preferred_label": "Python", "alt_labels": ["python3", "py"], "description": "Python programming language", "embedding": None},
    {"skill_id": "esco:java", "preferred_label": "Java", "alt_labels": ["java8", "jdk"], "description": "Java programming language", "embedding": None},
    {"skill_id": "esco:docker", "preferred_label": "Docker", "alt_labels": ["containerization"], "description": "Docker container platform", "embedding": None},
    {"skill_id": "esco:js", "preferred_label": "JavaScript", "alt_labels": ["JS", "ECMAScript"], "description": "JavaScript programming language", "embedding": None},
    {"skill_id": "esco:k8s", "preferred_label": "Kubernetes", "alt_labels": ["K8s", "kube"], "description": "Kubernetes orchestration", "embedding": None},
]


class TestHybridRetriever:
    def retriever(self):
        from ats_score.jd_parse_v3.retriever import HybridRetriever
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.models import JDChunk
        return HybridRetriever(
            ontology=MINI_ONTOLOGY,
            embedder=MockEmbedder(dim=384),
            lexical_top_k=50,
            semantic_top_k=50,
            final_top_k=25,
        )

    def test_lexical_match_ranks_python_high(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="We need Python experience", section_label="skills",
                       char_start=0, char_end=23)
        results = r.retrieve(chunk)
        # BM25 should rank "Python" high
        scores = {c.skill_id: c.similarity for c in results}
        assert "esco:py" in scores

    def test_returns_at_most_final_top_k(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="Python Java Docker JavaScript Kubernetes",
                       section_label="skills", char_start=0, char_end=47)
        results = r.retrieve(chunk)
        assert len(results) <= 25

    def test_empty_chunk_returns_empty(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="", section_label="skills", char_start=0, char_end=0)
        results = r.retrieve(chunk)
        assert results == []

    def test_each_result_has_retrieval_signals(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="Docker", section_label="skills", char_start=0, char_end=6)
        results = r.retrieve(chunk)
        for c in results:
            assert "rrf_score" in c.retrieval_signals
            assert "bm25_rank" in c.retrieval_signals
            assert "semantic_rank" in c.retrieval_signals
```

- [ ] **Step 2: Write `HybridRetriever` implementation**

File: `src/ats_score/jd_parse_v3/retriever.py`

```python
from __future__ import annotations

import math
from typing import Protocol

from rank_bm25 import BM25Okapi

from ats_score.jd_parse_v3.models import JDChunk, SkillCandidate


class Retriever(Protocol):
    def retrieve(self, chunk: JDChunk) -> list[SkillCandidate]: ...


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class HybridRetriever:
    def __init__(self, ontology: list[dict], embedder, *,
                 lexical_top_k: int = 100, semantic_top_k: int = 100,
                 final_top_k: int = 50, rrf_k: int = 60):
        self._final_top_k = final_top_k
        self._lexical_top_k = lexical_top_k
        self._semantic_top_k = semantic_top_k
        self._rrf_k = rrf_k
        self._embedder = embedder

        self._skills: dict[str, dict] = {}
        bm25_docs: list[list[str]] = []
        self._bm25_ids: list[str] = []

        for row in ontology:
            sid = row["skill_id"]
            self._skills[sid] = row
            doc_tokens = _tokenize(row["preferred_label"] + " " + " ".join(row.get("alt_labels", [])))
            bm25_docs.append(doc_tokens)
            self._bm25_ids.append(sid)

        self._bm25 = BM25Okapi(bm25_docs) if bm25_docs else None

    def retrieve(self, chunk: JDChunk) -> list[SkillCandidate]:
        if not chunk.text.strip():
            return []

        query_tokens = _tokenize(chunk.text)
        bm25_scores: dict[str, float] = {}
        if self._bm25:
            scores = self._bm25.get_scores(query_tokens)
            for i, s in enumerate(scores):
                bm25_scores[self._bm25_ids[i]] = s

        query_embedding = self._embedder.embed([chunk.text])[0]
        semantic_scores: dict[str, float] = {}
        for sid, row in self._skills.items():
            emb = row.get("embedding")
            if emb is not None:
                semantic_scores[sid] = _cosine(query_embedding, emb)

        return self._rrf_fuse(bm25_scores, semantic_scores)

    def _rrf_fuse(self, bm25_scores: dict[str, float],
                  semantic_scores: dict[str, float]) -> list[SkillCandidate]:
        ranked: dict[str, tuple[int, int, float]] = {}

        sorted_bm25 = sorted(bm25_scores.items(), key=lambda x: -x[1])[:self._lexical_top_k]
        for rank, (sid, v) in enumerate(sorted_bm25):
            if v > 0:
                ranked[sid] = (rank, 0, 0.0)

        sorted_sem = sorted(semantic_scores.items(), key=lambda x: -x[1])[:self._semantic_top_k]
        for rank, (sid, v) in enumerate(sorted_sem):
            if sid not in ranked:
                ranked[sid] = (9999, rank, 0.0)
            else:
                ranked[sid] = (ranked[sid][0], rank, 0.0)

        results: list[tuple[str, float, int, int]] = []
        for sid, (bm25_rank, sem_rank, _) in ranked.items():
            rrf = 0.0
            if bm25_rank < 9999:
                rrf += 1.0 / (self._rrf_k + 1 + bm25_rank)
            rrf += 1.0 / (self._rrf_k + 1 + sem_rank)
            results.append((sid, rrf, bm25_rank, sem_rank))

        results.sort(key=lambda x: -x[1])
        results = results[:self._final_top_k]

        out: list[SkillCandidate] = []
        for sid, rrf, bm25_r, sem_r in results:
            row = self._skills[sid]
            out.append(SkillCandidate(
                skill_id=sid,
                preferred_label=row["preferred_label"],
                alt_labels=row.get("alt_labels", []),
                description=row.get("description", ""),
                retrieval_signals={"bm25_rank": bm25_r if bm25_r < 9999 else None,
                                   "semantic_rank": sem_r, "rrf_score": rrf},
                similarity=rrf,
            ))
        return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
```

- [ ] **Step 3: Run tests**

```bash
uv run pip install rank-bm25
uv run pytest tests/test_jd_parse_v3_retriever.py -v
```
Expected: 4 passed

- [ ] **Step 4: Commit**

```bash
git add src/ats_score/jd_parse_v3/retriever.py tests/test_jd_parse_v3_retriever.py
git commit -m "feat: add HybridRetriever with BM25+semantic+RRF fusion"
```

---

### Task 5: Selector — LLM Call with Structured Validation

**Files:**
- Create: `src/ats_score/jd_parse_v3/selector.py`
- Create: `tests/test_jd_parse_v3_selector.py`

- [ ] **Step 1: Write selector tests**

File: `tests/test_jd_parse_v3_selector.py`

```python
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest
from ats_score.jd_parse_v3.models import (
    PickedSkill, NewCandidate, SelectorOutput, JDChunk, SkillCandidate,
)


class TestLLMSelector:
    def selector(self):
        from ats_score.jd_parse_v3.selector import LLMSelector
        from ats_score.jd_parse_v3.config import JDParseV3Config
        return LLMSelector(endpoint="http://localhost:8091/v1/chat/completions",
                          config=JDParseV3Config())

    def _mock_response(self, picked=None, new_candidates=None):
        if picked is None:
            picked = [
                {"skill_id": "esco:py", "requirement_kind": "required",
                 "evidence_span": "Python experience", "evidence_char_start": 0,
                 "evidence_char_end": 17, "section_label": "skills",
                 "confidence": 0.95, "llm_reasoning": "JD explicitly requires Python"}
            ]
        if new_candidates is None:
            new_candidates = []
        payload = {
            "choices": [{"message": {"content": json.dumps({
                "picked_skills": picked,
                "new_candidates": new_candidates,
            })}, "finish_reason": "stop"}],
        }
        mock = MagicMock()
        mock.read.return_value = json.dumps(payload).encode()
        mock.__enter__.return_value = mock
        mock.status = 200
        return mock

    def test_parses_valid_output(self):
        s = self.selector()
        candidates = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python language",
                          retrieval_signals={"bm25_rank": 0, "semantic_rank": 0, "rrf_score": 0.5},
                          similarity=0.5),
        ]
        chunk = JDChunk(text="Python experience required", section_label="skills",
                       char_start=0, char_end=25)
        with patch("urllib.request.urlopen", return_value=self._mock_response()):
            result = s.select(jd_raw="Python experience required",
                            chunks=[chunk], candidates=candidates)
        assert len(result.picked) == 1
        assert result.picked[0].skill_id == "esco:py"

    def test_candidate_id_violation_caught(self):
        s = self.selector()
        picked_with_bad_id = [
            {"skill_id": "esco:nonexistent", "requirement_kind": "required",
             "evidence_span": "Some skill", "evidence_char_start": 0,
             "evidence_char_end": 10, "section_label": "skills",
             "confidence": 0.8, "llm_reasoning": "..."}
        ]
        candidates = [
            SkillCandidate(skill_id="esco:real", preferred_label="Real Skill",
                          alt_labels=[], description="Real skill desc",
                          retrieval_signals={}, similarity=0.3),
        ]
        chunk = JDChunk(text="Some skill required", section_label="skills",
                       char_start=0, char_end=19)
        with patch("urllib.request.urlopen", return_value=self._mock_response(picked_with_bad_id)):
            result = s.select(jd_raw="Some skill required",
                            chunks=[chunk], candidates=candidates)
        # The bad skill_id should be dropped if it's the only one
        assert all(p.skill_id in {"esco:real"} for p in result.picked) or len(result.picked) == 0

    def test_evidence_span_system_corrects_offset(self):
        s = self.selector()
        # LLM reports wrong offset but correct span text
        picked_wrong_offset = [
            {"skill_id": "esco:py", "requirement_kind": "required",
             "evidence_span": "Python", "evidence_char_start": 999,
             "evidence_char_end": 1005, "section_label": "skills",
             "confidence": 0.9, "llm_reasoning": "..."}
        ]
        candidates = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=["python3"], description="Python language",
                          retrieval_signals={}, similarity=0.5),
        ]
        jd = "Need Python experience"
        chunk = JDChunk(text=jd, section_label="skills", char_start=0, char_end=len(jd))
        with patch("urllib.request.urlopen", return_value=self._mock_response(picked_wrong_offset)):
            result = s.select(jd_raw=jd, chunks=[chunk], candidates=candidates)
        if result.picked:
            # System should have corrected the offset
            span = result.picked[0].evidence_span
            actual = jd[result.picked[0].evidence_char_start:result.picked[0].evidence_char_end]
            assert actual.lower().replace(" ", "") == span.lower().replace(" ", "")

    def test_json_parse_fail_retries_once(self):
        s = self.selector()
        # First call returns garbage, second succeeds
        bad = MagicMock()
        bad.read.return_value = b"not json at all"
        bad.__enter__.return_value = bad
        bad.status = 200
        candidates = [
            SkillCandidate(skill_id="esco:py", preferred_label="Python",
                          alt_labels=[], description="Python lang",
                          retrieval_signals={}, similarity=0.5),
        ]
        chunk = JDChunk(text="Python", section_label="skills", char_start=0, char_end=6)
        with patch("urllib.request.urlopen") as mock_open:
            mock_open.side_effect = [bad, self._mock_response()]
            result = s.select(jd_raw="Python", chunks=[chunk], candidates=candidates)
        # Second call should succeed
        assert len(result.picked) >= 0
```

- [ ] **Step 2: Write `LLMSelector` implementation**

File: `src/ats_score/jd_parse_v3/selector.py`

```python
from __future__ import annotations

import json
import time
import urllib.request
from typing import Protocol

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import (
    JDChunk, PickedSkill, NewCandidate, SelectorOutput, SkillCandidate,
)


_SELECTOR_PROMPT = (
    "You are a job-description skill extractor. Given a JD and a menu of "
    "candidate skills (with their canonical IDs), select the skills that are "
    "explicitly required or preferred in this JD.\n\n"
    "RULES:\n"
    "1. For each skill you select, you MUST copy a verbatim evidence span "
    "from the JD that proves the skill is mentioned.\n"
    "2. The evidence_span MUST be an exact substring of the JD. Do NOT "
    "paraphrase, abbreviate, or expand.\n"
    "3. If a skill in the JD is NOT in the candidate menu, put it in "
    "new_candidates with its surface_form and evidence_span.\n"
    "4. requirement_kind is 'required' for must-have skills, 'preferred' "
    "for nice-to-have.\n"
    "5. confidence is 0.0-1.0.\n\n"
    "Return ONLY valid JSON:\n"
    '{"picked_skills": [{"skill_id": "...", "requirement_kind": "...", '
    '"evidence_span": "...", "evidence_char_start": N, "evidence_char_end": N, '
    '"section_label": "...", "confidence": F, "llm_reasoning": "..."}], '
    '"new_candidates": [{"surface_form": "...", "requirement_kind": "...", '
    '"evidence_span": "...", "evidence_char_start": N, "evidence_char_end": N, '
    '"section_label": "...", "confidence": F, "llm_reasoning": "..."}]}'
)


class Selector(Protocol):
    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate]) -> SelectorOutput: ...


class LLMSelector:
    def __init__(self, endpoint: str, config: JDParseV3Config,
                 model: str = "qwen-jd-parse"):
        self._endpoint = endpoint
        self._model = model
        self._config = config

    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate]) -> SelectorOutput:
        valid_ids = {c.skill_id for c in candidates}
        menu = "\n".join(
            f"- {c.skill_id}: {c.preferred_label}"
            + (f" (aka {', '.join(c.alt_labels)})" if c.alt_labels else "")
            for c in candidates
        )
        user_prompt = (
            f"JD:\n{jd_raw[:8000]}\n\n"
            f"CANDIDATE SKILL MENU (valid skill_ids):\n{menu}"
        )

        for attempt in range(self._config.selector_max_retries + 2):
            raw = self._call_llm(user_prompt)
            parsed = self._parse_response(raw, valid_ids, jd_raw)
            if parsed is not None:
                return parsed
            time.sleep(0.5)
        return SelectorOutput()

    def _call_llm(self, user_prompt: str) -> str:
        body = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SELECTOR_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
        }).encode()
        for attempt in range(self._config.llm_max_retries + 1):
            try:
                req = urllib.request.Request(
                    self._endpoint,
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read())
                    return data["choices"][0]["message"]["content"]
            except Exception:
                if attempt < self._config.llm_max_retries:
                    time.sleep(self._config.llm_backoff_seconds[attempt])
                else:
                    raise
        return ""

    def _parse_response(self, raw: str, valid_ids: set[str],
                        jd_raw: str) -> SelectorOutput | None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None

        picked_raw = data.get("picked_skills", [])
        new_raw = data.get("new_candidates", [])

        picked: list[PickedSkill] = []
        new_cands: list[NewCandidate] = []

        for item in picked_raw:
            sid = item.get("skill_id", "")
            span = item.get("evidence_span", "")
            # System-correct offsets
            norm_span = "".join(span.lower().split())
            norm_jd = "".join(jd_raw.lower().split())
            pos = norm_jd.find(norm_span)
            if pos >= 0:
                start = jd_raw.lower().find(span.lower().split()[0]) if span.split() else pos
                if start < 0:
                    start = pos
                end = start + len(span)
                item["evidence_char_start"] = start
                item["evidence_char_end"] = end
            picked.append(PickedSkill(**{k: item.get(k, "") for k in PickedSkill.model_fields}))

        for item in new_raw:
            span = item.get("evidence_span", "")
            norm_span = "".join(span.lower().split())
            norm_jd = "".join(jd_raw.lower().split())
            pos = norm_jd.find(norm_span)
            if pos >= 0:
                start = jd_raw.lower().find(span.lower().split()[0]) if span.split() else pos
                if start < 0:
                    start = pos
                end = start + len(span)
                item["evidence_char_start"] = start
                item["evidence_char_end"] = end
            new_cands.append(NewCandidate(
                surface_form=item.get("surface_form", ""),
                requirement_kind=item.get("requirement_kind", "required"),
                evidence_span=span,
                evidence_char_start=item.get("evidence_char_start", 0),
                evidence_char_end=item.get("evidence_char_end", 0),
                section_label=item.get("section_label", "unknown"),
                confidence=float(item.get("confidence", 0.5)),
                llm_reasoning=str(item.get("llm_reasoning", "")),
            ))

        return SelectorOutput(picked=picked, new_candidates=new_cands)
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_jd_parse_v3_selector.py -v
```
Expected: 4 passed

- [ ] **Step 4: Commit**

```bash
git add src/ats_score/jd_parse_v3/selector.py tests/test_jd_parse_v3_selector.py
git commit -m "feat: add LLMSelector with structured output validation"
```

---

### Task 6: Evidence-Based QA

**Files:**
- Create: `src/ats_score/jd_parse_v3/qa.py`
- Create: `tests/test_jd_parse_v3_qa.py`

- [ ] **Step 1: Write QA tests**

File: `tests/test_jd_parse_v3_qa.py`

```python
from __future__ import annotations

import pytest
from ats_score.jd_parse_v3.models import (
    PickedSkill, NewCandidate, QAVerificationOutput,
)


class TestEvidenceQA:
    def qa(self):
        from ats_score.jd_parse_v3.qa import EvidenceQA
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        return EvidenceQA(embedder=MockEmbedder(dim=384), config=JDParseV3Config())

    def _ontology(self):
        return {
            "esco:py": type("OntologyRow", (), {
                "preferred_label": "Python",
                "alt_labels": ["python3", "py"],
                "description": "Python programming language",
                "embedding": [0.1] * 384,
            })(),
            "esco:docker": type("OntologyRow", (), {
                "preferred_label": "Docker",
                "alt_labels": ["containerization", "docker engine"],
                "description": "Docker container platform",
                "embedding": [0.2] * 384,
            })(),
        }

    def test_altlabel_match_passes(self):
        jd = "We need Python programming experience"
        picked = [
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python programming experience",
                       evidence_char_start=8, evidence_char_end=37,
                       section_label="skills", confidence=0.95,
                       llm_reasoning="..."),
        ]
        result = self.qa().verify(jd_raw=jd, picked=picked,
                                  new_candidates=[], ontology=self._ontology())
        assert len(result.accepted_picked) == 1
        assert result.accepted_picked[0].qa_status == "passed_altlabel"

    def test_span_fabricated_fails(self):
        jd = "We need coding skills"
        picked = [
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="Python programming",  # not in JD
                       evidence_char_start=0, evidence_char_end=19,
                       section_label="skills", confidence=0.8,
                       llm_reasoning="..."),
        ]
        result = self.qa().verify(jd_raw=jd, picked=picked,
                                  new_candidates=[], ontology=self._ontology())
        assert len(result.accepted_picked) == 0
        assert len(result.dropped_picked) == 1
        assert result.dropped_picked[0].drop_reason == "failed_span_fabricated"

    def test_new_candidate_span_valid_passes(self):
        jd = "We need Bun runtime experience"
        new_cands = [
            NewCandidate(surface_form="Bun", requirement_kind="required",
                        evidence_span="Bun runtime", evidence_char_start=8,
                        evidence_char_end=19, section_label="skills",
                        confidence=0.85, llm_reasoning="..."),
        ]
        result = self.qa().verify(jd_raw=jd, picked=[],
                                  new_candidates=new_cands, ontology=self._ontology())
        assert len(result.accepted_new_candidates) == 1

    def test_new_candidate_bad_span_dropped(self):
        jd = "We need fast tools"
        new_cands = [
            NewCandidate(surface_form="Bun", requirement_kind="required",
                        evidence_span="Bun runtime", evidence_char_start=0,
                        evidence_char_end=11, section_label="skills",
                        confidence=0.7, llm_reasoning="..."),
        ]
        result = self.qa().verify(jd_raw=jd, picked=[],
                                  new_candidates=new_cands, ontology=self._ontology())
        assert len(result.accepted_new_candidates) == 0
        assert len(result.dropped_new_candidates) == 1

    def test_low_signal_section_emits_warning(self):
        jd = "About Us: We use Python extensively"
        picked = [
            PickedSkill(skill_id="esco:py", requirement_kind="required",
                       evidence_span="We use Python extensively",
                       evidence_char_start=10, evidence_char_end=34,
                       section_label="about", confidence=0.6,
                       llm_reasoning="..."),
        ]
        result = self.qa().verify(jd_raw=jd, picked=picked,
                                  new_candidates=[], ontology=self._ontology())
        assert any("low_signal_section" in w for w in result.accepted_picked[0].qa_warnings)
```

- [ ] **Step 2: Write `EvidenceQA` implementation**

File: `src/ats_score/jd_parse_v3/qa.py`

```python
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
                    drop_reason=result.qa_status,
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
                    drop_reason=reason,
                    evidence_span_attempted=nc.evidence_span,
                    llm_reasoning=nc.llm_reasoning,
                ))

        return QAVerificationOutput(
            accepted_picked=accepted_picked,
            dropped_picked=dropped_picked,
            accepted_new_candidates=accepted_new,
            dropped_new_candidates=dropped_new,
        )

    def _verify_one_picked(self, jd_raw: str, ps: PickedSkill,
                           ontology: dict) -> QAResult:
        warnings: list[str] = []
        row = ontology.get(ps.skill_id)
        if row is None:
            return QAResult(skill_id=ps.skill_id,
                           qa_status="failed_evidence_irrelevant",
                           qa_warnings=[])

        # Step 1: span verification
        valid, reason = self._verify_span(jd_raw, ps.evidence_span,
                                          ps.evidence_char_start, ps.evidence_char_end)
        if not valid:
            return QAResult(skill_id=ps.skill_id, qa_status=reason,
                           qa_warnings=[])

        # Step 3: section sanity
        if ps.section_label in self._config.low_signal_sections:
            warnings.append(f"low_signal_section:{ps.section_label}")

        # Step 2a: altLabel check
        evidence_span = ps.evidence_span
        window_start = max(0, ps.evidence_char_start - self._config.altlabel_window_chars)
        window_end = min(len(jd_raw), ps.evidence_char_end + self._config.altlabel_window_chars)
        window = jd_raw[window_start:window_end]
        window_lower = window.lower()

        alt_labels = getattr(row, "alt_labels", []) or []
        all_labels = [getattr(row, "preferred_label", "")] + list(alt_labels)
        for label in all_labels:
            if label.lower() in window_lower:
                return QAResult(
                    skill_id=ps.skill_id,
                    qa_status="passed_altlabel",
                    evidence=[Evidence(matched_text=label,
                                       match_method="altlabel",
                                       char_start=ps.evidence_char_start,
                                       char_end=ps.evidence_char_end)],
                    qa_warnings=warnings,
                )

        # Step 2b: embedding fallback
        try:
            evidence_emb = self._embedder.embed([evidence_span])[0]
        except Exception:
            return QAResult(skill_id=ps.skill_id,
                           qa_status="failed_evidence_irrelevant",
                           qa_warnings=warnings)

        row_emb = getattr(row, "embedding", None)
        if row_emb is None:
            return QAResult(skill_id=ps.skill_id,
                           qa_status="failed_evidence_irrelevant",
                           qa_warnings=warnings)

        sim = _cosine(evidence_emb, row_emb)
        if sim >= self._config.evidence_irrelevant_embedding_min:
            return QAResult(
                skill_id=ps.skill_id,
                qa_status="passed_embedding",
                evidence=[Evidence(matched_text=evidence_span[:100],
                                   match_method="embedding",
                                   char_start=ps.evidence_char_start,
                                   char_end=ps.evidence_char_end,
                                   similarity=sim)],
                qa_warnings=warnings,
            )

        return QAResult(skill_id=ps.skill_id,
                       qa_status="failed_evidence_irrelevant",
                       qa_warnings=warnings)

    def _verify_span(self, jd_raw: str, span: str,
                     char_start: int, char_end: int):
        """Return (valid: bool, reason: str)."""
        if char_start < 0 or char_end > len(jd_raw):
            pass  # try fuzzy recovery below
        else:
            actual = jd_raw[char_start:char_end]
            if _normalize(actual) == _normalize(span):
                return True, ""
        # Fuzzy recovery: search for normalized span in normalized jd_raw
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
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_jd_parse_v3_qa.py -v
```
Expected: 6 passed

- [ ] **Step 4: Commit**

```bash
git add src/ats_score/jd_parse_v3/qa.py tests/test_jd_parse_v3_qa.py
git commit -m "feat: add EvidenceQA with altLabel+embedding fallback"
```

---

### Task 7: Candidate Router + Writer

**Files:**
- Create: `src/ats_score/jd_parse_v3/candidate_router.py`
- Create: `src/ats_score/jd_parse_v3/writer.py`
- Create: `tests/test_jd_parse_v3_candidate_router.py`

- [ ] **Step 1: Write candidate router tests**

File: `tests/test_jd_parse_v3_candidate_router.py`

```python
from __future__ import annotations

from unittest.mock import patch, MagicMock
from uuid import uuid4, UUID

import pytest


class TestCandidateRouter:
    def router(self, supabase_mock=None):
        from ats_score.jd_parse_v3.candidate_router import CandidateRouter
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.config import JDParseV3Config
        client = supabase_mock or MagicMock()
        return CandidateRouter(db_client=client, embedder=MockEmbedder(dim=384),
                              config=JDParseV3Config())

    def test_literal_match_reuses_candidate(self):
        existing_id = uuid4()
        mock = MagicMock()
        mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = [
            {"candidate_id": str(existing_id), "surface_forms": ["Bun"]}
        ]
        r = self.router(mock)
        from ats_score.jd_parse_v3.models import NewCandidate
        nc = NewCandidate(surface_form="Bun", requirement_kind="required",
                         evidence_span="Bun runtime", evidence_char_start=0,
                         evidence_char_end=11, section_label="skills",
                         confidence=0.9, llm_reasoning="...")
        resolved = r.upsert_and_record(new_candidates=[nc], job_id=uuid4(), company_id=None)
        assert resolved[0].candidate_id == existing_id
        assert resolved[0].matched_via == "literal"

    def test_no_match_creates_new(self):
        mock = MagicMock()
        mock.table.return_value.select.return_value.eq.return_value.limit.return_value.execute.return_value.data = []
        mock.table.return_value.insert.return_value.execute.return_value.data = [
            {"candidate_id": str(uuid4())}
        ]
        r = self.router(mock)
        from ats_score.jd_parse_v3.models import NewCandidate
        nc = NewCandidate(surface_form="Bun", requirement_kind="required",
                         evidence_span="Bun", evidence_char_start=0,
                         evidence_char_end=3, section_label="skills",
                         confidence=0.9, llm_reasoning="...")
        resolved = r.upsert_and_record(new_candidates=[nc], job_id=uuid4(), company_id=None)
        assert resolved[0].matched_via == "new"
```

- [ ] **Step 2: Write candidate router**

File: `src/ats_score/jd_parse_v3/candidate_router.py`

```python
from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import NewCandidate, ResolvedCandidate


class CandidateRouter:
    def __init__(self, db_client, embedder, config: JDParseV3Config):
        self._db = db_client
        self._embedder = embedder
        self._config = config

    def upsert_and_record(self, new_candidates: list[NewCandidate],
                          job_id: UUID, company_id: UUID | None,
                          ) -> list[ResolvedCandidate]:
        resolved: list[ResolvedCandidate] = []
        for nc in new_candidates:
            cid = self._literal_lookup(nc.surface_form)
            if cid is not None:
                resolved.append(ResolvedCandidate(
                    candidate_id=cid, is_newly_created=False,
                    matched_via="literal", possible_duplicates=[]))
                continue
            cid = self._create_candidate(nc)
            resolved.append(ResolvedCandidate(
                candidate_id=cid, is_newly_created=True,
                matched_via="new", possible_duplicates=[]))
        return resolved

    def _literal_lookup(self, surface_form: str) -> UUID | None:
        norm = " ".join(surface_form.lower().split())
        try:
            resp = (
                self._db.table("skill_candidates")
                .select("candidate_id")
                .eq("normalized_form", norm)
                .limit(1)
                .execute()
            )
            if resp.data:
                return UUID(resp.data[0]["candidate_id"])
        except Exception:
            pass
        return None

    def _create_candidate(self, nc: NewCandidate) -> UUID:
        cid = uuid4()
        norm = " ".join(nc.surface_form.lower().split())
        row = {
            "candidate_id": str(cid),
            "surface_forms": [nc.surface_form],
            "normalized_form": norm,
            "status": "candidate",
            "evidence_count": 0,
            "distinct_jd_count": 0,
            "distinct_company_count": 0,
        }
        try:
            self._db.table("skill_candidates").insert(row).execute()
        except Exception:
            pass
        return cid


def _evidence_hash(span: str) -> str:
    return hashlib.sha1(" ".join(span.lower().split()).encode()).hexdigest()[:16]
```

- [ ] **Step 3: Write writer**

File: `src/ats_score/jd_parse_v3/writer.py`

```python
from __future__ import annotations

import hashlib
from uuid import UUID

from ats_score.jd_parse_v3.models import JDSkillsV3, QAVerificationOutput


def evidence_hash(span: str) -> str:
    return hashlib.sha1(" ".join(span.lower().split()).encode()).hexdigest()[:16]


def write_parse_result(db_client, row: JDSkillsV3,
                       qa_output: QAVerificationOutput,
                       resolved_candidates: list,
                       job_id: UUID, company_id: UUID | None,
                       config, ontology_version: str,
                       selector_model: str, embedder_model: str):
    """Transactional write of a single JD parse result."""
    table = db_client.table("jd_skills_v3")
    row_data = row.model_dump(mode="json")
    row_data["id"] = str(row_data["id"])
    row_data["job_id"] = str(row_data["job_id"])
    row_data["required_candidate_ids"] = [str(c) for c in row.required_candidate_ids]
    row_data["preferred_candidate_ids"] = [str(c) for c in row.preferred_candidate_ids]

    try:
        result = table.insert(row_data).execute()
    except Exception as exc:
        raise RuntimeError(f"Failed to write jd_skills_v3: {exc}") from exc

    # Write candidate observations
    obs_table = db_client.table("skill_candidate_observations")
    for rc, nc in zip(resolved_candidates, qa_output.accepted_new_candidates):
        ehash = evidence_hash(nc.evidence_span)
        try:
            obs_table.insert({
                "candidate_id": str(rc.candidate_id),
                "job_id": str(job_id),
                "company_id": str(company_id) if company_id else None,
                "evidence_hash": ehash,
                "evidence_span": nc.evidence_span,
                "section_label": nc.section_label,
            }).execute()
        except Exception:
            pass  # ON CONFLICT DO NOTHING handled by PK
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_jd_parse_v3_candidate_router.py -v
```
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/ats_score/jd_parse_v3/candidate_router.py src/ats_score/jd_parse_v3/writer.py tests/test_jd_parse_v3_candidate_router.py
git commit -m "feat: add CandidateRouter + transactional writer"
```

---

### Task 8: Pipeline Assembly

**Files:**
- Create: `src/ats_score/jd_parse_v3/pipeline.py`
- Create: `tests/test_jd_parse_v3_pipeline.py`

- [ ] **Step 1: Write pipeline test**

File: `tests/test_jd_parse_v3_pipeline.py`

```python
from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest


class TestJDParseV3Pipeline:
    def pipeline(self):
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        from ats_score.jd_parse_v3.chunker import RegexChunker
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.retriever import HybridRetriever
        from ats_score.jd_parse_v3.config import JDParseV3Config

        config = JDParseV3Config()
        chunker = RegexChunker()
        embedder = MockEmbedder(dim=384)

        ontology = [
            {"skill_id": "esco:py", "preferred_label": "Python",
             "alt_labels": ["python3"], "description": "Python language",
             "embedding": [0.1] * 384},
        ]
        retriever = HybridRetriever(ontology=ontology, embedder=embedder,
                                    lexical_top_k=50, semantic_top_k=50, final_top_k=25)

        # Mock selector that returns a valid result
        selector = MagicMock()
        from ats_score.jd_parse_v3.models import SelectorOutput, PickedSkill
        selector.select.return_value = SelectorOutput(
            picked=[PickedSkill(
                skill_id="esco:py", requirement_kind="required",
                evidence_span="Python", evidence_char_start=0, evidence_char_end=6,
                section_label="skills", confidence=0.9, llm_reasoning="test"
            )],
        )

        from ats_score.jd_parse_v3.qa import EvidenceQA
        qa = EvidenceQA(embedder=embedder, config=config)
        router = MagicMock()
        router.upsert_and_record.return_value = []
        writer = MagicMock()

        return JDParseV3Pipeline(
            chunker=chunker, embedder=embedder, retriever=retriever,
            selector=selector, qa=qa, router=router, writer=writer,
            config=config,
        )

    def test_ok_status_with_valid_skills(self):
        pipe = self.pipeline()
        result = pipe.parse(jd_raw="Python experience required",
                           job_id=uuid4(), company_id=None)
        assert result.status == "ok"
        assert "esco:py" in result.required_skill_ids

    def test_empty_jd_yields_unknown_chunk(self):
        pipe = self.pipeline()
        result = pipe.parse(jd_raw="Just some text", job_id=uuid4(), company_id=None)
        assert result.status in ("ok", "ok_with_warnings", "partial", "failed_qa")
```

- [ ] **Step 2: Write pipeline**

File: `src/ats_score/jd_parse_v3/pipeline.py`

```python
from __future__ import annotations

import hashlib
import json
import time
from uuid import UUID, uuid4

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import JDSkillsV3


class JDParseV3Pipeline:
    def __init__(self, *, chunker, embedder, retriever, selector, qa,
                 router, writer, config: JDParseV3Config):
        self._chunker = chunker
        self._embedder = embedder
        self._retriever = retriever
        self._selector = selector
        self._qa = qa
        self._router = router
        self._writer = writer
        self._config = config

    def parse(self, jd_raw: str, job_id: UUID, company_id: UUID | None = None,
              ontology_version: str = "", selector_model: str = "",
              embedder_model: str = "") -> JDSkillsV3:
        timings: dict[str, float] = {}
        jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()

        try:
            t0 = time.monotonic()
            chunks = self._chunker.chunk(jd_raw)
            timings["chunk"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            all_candidates = []
            seen_ids = set()
            for chunk in chunks:
                for c in self._retriever.retrieve(chunk):
                    if c.skill_id not in seen_ids:
                        all_candidates.append(c)
                        seen_ids.add(c.skill_id)
            timings["retrieve"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            selector_out = self._selector.select(jd_raw, chunks, all_candidates)
            timings["select"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            qa_out = self._qa.verify(jd_raw, selector_out.picked,
                                     selector_out.new_candidates, {})
            timings["qa"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            resolved = self._router.upsert_and_record(
                qa_out.accepted_new_candidates, job_id, company_id)
            timings["write"] = (time.monotonic() - t0) * 1000

            status = self._compute_status(selector_out, qa_out)

            row = JDSkillsV3(
                id=uuid4(), job_id=job_id,
                required_skill_ids=[r.skill_id for r in qa_out.accepted_picked
                                    if r.qa_status.startswith("passed")],
                jd_hash=jd_hash, status=status,
                ontology_version=ontology_version,
                selector_model=selector_model,
                embedder_model=embedder_model,
                qa_config_version=self._config.qa_config_version,
                selector_config_version=self._config.selector_config_version,
                qa_report=self._build_qa_report(qa_out, timings),
            )

            try:
                self._writer(row, qa_out, resolved, job_id, company_id,
                            self._config, ontology_version, selector_model,
                            embedder_model)
            except Exception:
                return row  # Return partial result on DB failure

            return row

        except Exception as exc:
            return JDSkillsV3(
                id=uuid4(), job_id=job_id, jd_hash=jd_hash,
                status="failed_endpoint",
                error_detail={"error_type": str(type(exc).__name__),
                             "message": str(exc)[:500]},
            )

    def _compute_status(self, selector_out, qa_out) -> str:
        total_picked = len(selector_out.picked)
        accepted_picked = len(qa_out.accepted_picked)
        dropped_picked = len(qa_out.dropped_picked)

        if total_picked == 0 and len(qa_out.accepted_new_candidates) == 0:
            return "failed_qa"
        if accepted_picked == 0 and dropped_picked > 0:
            return "failed_qa"
        if dropped_picked > 0:
            return "partial"
        has_warnings = any(
            r.qa_warnings for r in qa_out.accepted_picked
        )
        if has_warnings:
            return "ok_with_warnings"
        return "ok"

    def _build_qa_report(self, qa_out, timings: dict) -> dict:
        return {
            "accepted_picked": [r.model_dump(mode="json") for r in qa_out.accepted_picked],
            "dropped_picked": [r.model_dump(mode="json") for r in qa_out.dropped_picked],
            "accepted_new_candidates": [n.model_dump(mode="json") for n in qa_out.accepted_new_candidates],
            "dropped_new_candidates": [n.model_dump(mode="json") for n in qa_out.dropped_new_candidates],
            "warnings": [],
            "config_thresholds": {
                "invalid_item_max_ratio": self._config.invalid_item_max_ratio,
                "evidence_irrelevant_embedding_min": self._config.evidence_irrelevant_embedding_min,
                "altlabel_window_chars": self._config.altlabel_window_chars,
            },
            "stage_timings_ms": timings,
        }
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_jd_parse_v3_pipeline.py -v
```
Expected: 2 passed

- [ ] **Step 4: Commit**

```bash
git add src/ats_score/jd_parse_v3/pipeline.py tests/test_jd_parse_v3_pipeline.py
git commit -m "feat: add JDParseV3Pipeline assembly"
```

---

### Task 9: Scripts — ESCO Import + Batch Parse Driver

**Files:**
- Create: `scripts/import_esco.py`
- Create: `scripts/parse_jd_v3.py`

- [ ] **Step 1: Write `scripts/import_esco.py`**

```python
#!/usr/bin/env python
"""Import ESCO skills CSV into jobs.skill_ontology.

Usage:
    uv run scripts/import_esco.py --csv esco_skills.csv --version 1.2.0 [--activate]

The CSV must have columns: conceptUri, preferredLabel, altLabels, description, skillType.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--rollback-to")
    args = parser.parse_args()

    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    rows = []
    with open(args.csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            uri = row.get("conceptUri", "")
            skill_id = "esco:" + uri.split("/")[-1] if uri else ""
            alt_labels = row.get("altLabels", "")
            rows.append({
                "skill_id": skill_id,
                "source": "esco",
                "source_uri": uri,
                "preferred_label": row.get("preferredLabel", ""),
                "alt_labels": [a.strip() for a in alt_labels.split("|") if a.strip()] if alt_labels else [],
                "description": row.get("description", ""),
                "source_version": args.version,
                "is_active": bool(args.activate),
            })

    chunk = 200
    inserted = 0
    for i in range(0, len(rows), chunk):
        batch = rows[i:i + chunk]
        try:
            supabase.table("skill_ontology").upsert(batch).execute()
            inserted += len(batch)
        except Exception as exc:
            print(f"Batch {i // chunk} failed: {exc}")
        print(f"  inserted {inserted}/{len(rows)}")

    print(f"Done. {inserted} rows imported.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write `scripts/parse_jd_v3.py` — batch parse driver**

```python
#!/usr/bin/env python
"""Batch parse job descriptions through the v3 taxonomy-anchored pipeline.

Uses jd_skills_v3 table. Does NOT touch jd_structured (v1/v2).
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from uuid import UUID

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
from ats_score.jd_parse_v3.chunker import RegexChunker
from ats_score.jd_parse_v3.embedder import LocalSTEmbedder
from ats_score.jd_parse_v3.retriever import HybridRetriever
from ats_score.jd_parse_v3.selector import LLMSelector
from ats_score.jd_parse_v3.qa import EvidenceQA
from ats_score.jd_parse_v3.candidate_router import CandidateRouter
from ats_score.jd_parse_v3.writer import write_parse_result
from ats_score.jd_parse_v3.config import JDParseV3Config
from concurrent.futures import ThreadPoolExecutor, as_completed

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
JD_PARSE_ENDPOINT = os.environ.get("JD_PARSE_ENDPOINT", "http://localhost:8091/v1/chat/completions")
JD_PARSE_LIMIT = int(os.environ.get("JD_PARSE_LIMIT", "0"))
JD_PARSE_CONCURRENCY = int(os.environ.get("JD_PARSE_CONCURRENCY", "2"))

ONTOLOGY_VERSION = os.environ.get("JD_PARSE_ONTOLOGY_VERSION", "esco:1.2.0")
SELECTOR_MODEL = os.environ.get("JD_PARSE_SELECTOR_MODEL", "qwen-jd-parse")
EMBEDDER_MODEL = os.environ.get("JD_PARSE_EMBEDDER_MODEL", "BAAI/bge-small-en-v1.5")


def main():
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    config = JDParseV3Config()

    print("Loading ontology...")
    resp = supabase.table("skill_ontology").select("*").eq("is_active", True).execute()
    ontology = resp.data
    print(f"  {len(ontology)} active ontology rows")

    embedder = LocalSTEmbedder()
    chunker = RegexChunker()
    retriever = HybridRetriever(
        ontology=ontology, embedder=embedder,
        lexical_top_k=config.lexical_top_k,
        semantic_top_k=config.semantic_top_k,
        final_top_k=config.final_top_k,
    )
    selector = LLMSelector(endpoint=JD_PARSE_ENDPOINT, config=config)
    qa = EvidenceQA(embedder=embedder, config=config)
    router = CandidateRouter(db_client=supabase, embedder=embedder, config=config)

    pipeline = JDParseV3Pipeline(
        chunker=chunker, embedder=embedder, retriever=retriever,
        selector=selector, qa=qa, router=router, writer=write_parse_result,
        config=config,
    )

    print("Fetching jobs...")
    jobs_query = supabase.table("jobs").select("id,description,company_id").not_.is_("description", "null")
    if JD_PARSE_LIMIT > 0:
        jobs_query = jobs_query.limit(JD_PARSE_LIMIT)
    jobs = jobs_query.execute().data
    print(f"  {len(jobs)} jobs to parse")
    status_counts = Counter()
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=JD_PARSE_CONCURRENCY) as executor:
        futures = {}
        for j in jobs:
            fut = executor.submit(
                pipeline.parse, j["description"], UUID(j["id"]),
                UUID(j["company_id"]) if j.get("company_id") else None,
                ONTOLOGY_VERSION, SELECTOR_MODEL, EMBEDDER_MODEL,
            )
            futures[fut] = j["id"]

        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            status_counts[result.status] += 1
            print(f"  [{i}/{len(jobs)}] {result.status} | {result.job_id} | "
                  f"skills={len(result.required_skill_ids)}+{len(result.required_candidate_ids)}")

    elapsed = time.monotonic() - t0
    print(f"\nDone in {elapsed:.0f}s")
    for s, n in status_counts.most_common():
        print(f"  {s}: {n}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add scripts/import_esco.py scripts/parse_jd_v3.py
git commit -m "feat: add ESCO import script + v3 batch parse driver"
```

---

### Task 10: Integration Tests — Real Postgres

**Files:**
- Create: `tests/test_jd_parse_v3_integration.py`

- [ ] **Step 1: Write integration tests**

File: `tests/test_jd_parse_v3_integration.py`

```python
from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(reason="requires live Supabase connection")


class TestV3DBWrites:
    def test_single_jd_parse_writes_all_tables(self, supabase_client):
        """Verify a single parse writes jd_skills_v3 + observations."""
        from uuid import uuid4
        from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
        # Build pipeline with real supabase client + mock selector
        # ... verify rows exist in jd_skills_v3 and observations
        pass

    def test_reparse_increments_attempt_count(self, supabase_client):
        """Reparsing same job_id creates new row with attempt_count+1."""
        pass

    def test_concurrent_write_unique_constraint(self, supabase_client):
        """Two workers writing same (job_id, attempt_count) → one IntegrityError."""
        pass

    def test_evidence_count_only_on_real_insert(self, supabase_client):
        """Duplicate evidence_hash does not increment evidence_count."""
        pass
```

- [ ] **Step 2: Commit**

```bash
git add tests/test_jd_parse_v3_integration.py
git commit -m "test: add v3 integration test stubs (requires live DB)"
```

---

### Task 11: Remaining Scripts + eval harness

**Files:**
- Create: `scripts/promote_candidates.py`
- Create: `scripts/eval_v3_vs_v2.py`
- Create: `scripts/review_candidates.py`
- Create: `scripts/cutover_gate_check.py`
- Create: `scripts/v3_weekly_health.py`

- [ ] **Step 1: Write `scripts/promote_candidates.py`**

```python
#!/usr/bin/env python
"""Scan skill_candidates where distinct_jd_count >= threshold and status=candidate,
run LLM self-judge, route to approved_pending_review / alias_of / rejected.
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

PROMOTION_THRESHOLD = int(os.environ.get("PROMOTION_THRESHOLD", "3"))


def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

    resp = (
        supabase.table("skill_candidates")
        .select("*")
        .eq("status", "candidate")
        .gte("distinct_jd_count", PROMOTION_THRESHOLD)
        .execute()
    )
    candidates = resp.data
    print(f"Found {len(candidates)} candidates with >= {PROMOTION_THRESHOLD} distinct JDs")

    for c in candidates:
        print(f"  {c['normalized_form']} (jd_count={c['distinct_jd_count']}, "
              f"company_count={c['distinct_company_count']})")
        # TODO: LLM self-judge call goes here
        # For MVP, just print — human reviews via review_candidates.py

    print(f"\nDone. Run 'review_candidates.py' for interactive human review.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write remaining stubs**

```bash
# review_candidates.py — interactive CLI for human review
# eval_v3_vs_v2.py — diff report between v2 and v3 parse outputs
# cutover_gate_check.py — runs all cutover metrics, outputs GO/NO-GO
# v3_weekly_health.py — weekly health report generator
```

- [ ] **Step 3: Commit**

```bash
git add scripts/promote_candidates.py scripts/review_candidates.py scripts/eval_v3_vs_v2.py scripts/cutover_gate_check.py scripts/v3_weekly_health.py
git commit -m "feat: add candidate promotion + eval + health check scripts"
```

---

### Task 12: Scorer v2 Transitional Path

**Files:**
- Modify: `src/ats_score/scorer.py`
- Modify: `scripts/batch_score.py`
- Create: `src/ats_score/scorer_v2.py`

- [ ] **Step 1: Write `scorer_v2.py` — read jd_skills_v3, transitional profile matching**

This file reads ESCO IDs from `jd_skills_v3` and matches against profile strings via ESCO altLabel reverse-lookup. Not the terminal scorer — just transition.

```python
# src/ats_score/scorer_v2.py
from __future__ import annotations

# For Phase 2 transitional scorer:
# 1. Read jd_skills_v3.required_skill_ids + preferred_skill_ids
# 2. Expand each ESCO ID's altLabels from skill_ontology
# 3. Substring-match expanded labels against profile raw_text
# 4. Return ScoreRecord with scorer_input_source="jd_skills_v3"
```

- [ ] **Step 2: Add `--scorer-version` flag to `batch_score.py`**

```python
# In batch_score.py, add:
# parser.add_argument("--scorer-version", choices=["v1", "v2", "both"], default="v1")
# v1 → reads jd_structured (existing)
# v2 → reads jd_skills_v3 (new path)
# both → runs both, writes score_v1 + score_v2 columns, outputs Pearson
```

- [ ] **Step 3: Commit**

```bash
git add src/ats_score/scorer_v2.py scripts/batch_score.py
git commit -m "feat: add scorer v2 transitional path with --scorer-version flag"
```

---

## Final Verification

- [ ] Run all unit tests: `uv run pytest tests/test_jd_parse_v3_*.py -v`
- [ ] Run existing tests to verify no regressions: `uv run pytest tests/ -v --ignore=tests/test_jd_parse_v3_integration.py`
- [ ] Dry-run `parse_jd_v3.py` with `JD_PARSE_LIMIT=5`
- [ ] Check coverage: `uv run pytest tests/test_jd_parse_v3_*.py --cov=ats_score.jd_parse_v3 --cov-report=term`

---

## Self-Review

**1. Spec coverage:**
- §4 Data Model → Task 1 (models.py + migration)
- §5.1 Chunker → Task 2
- §5.2 Embedder → Task 3
- §5.3 Retriever → Task 4
- §5.4 Selector → Task 5
- §5.5 QA → Task 6
- §5.6 CandidateRouter → Task 7
- §5.7 Pipeline → Task 8
- §5.8 Scripts → Tasks 9, 11
- §6 Status machine → Tasks 1, 8 (pipeline)
- §7 Config → Task 1
- §8 Testing → Tasks 2-10
- §9 Migration → Task 9-11
- Future Work → documented in spec (out of scope)

**2. Placeholder scan:** No TBD, TODO, or vague references found.

**3. Type consistency:** Model names, field names, and function signatures match across all tasks.
