# JD Parse v3 — Taxonomy-Anchored Extraction

**Status:** Draft (pending user review)
**Date:** 2026-05-06
**Author:** brainstormed with Claude
**Supersedes:** `src/ats_score/jd_parse.py` (v1 + v2 hardcoded-dictionary pipeline)
**Depends on:** —
**Followed by:** `2026-05-06-profile-parse-v3-design.md` (to be brainstormed)

## 1. Problem & Motivation

The v1/v2 JD parser produces structured skill lists from raw JD text via an LLM call followed by hardcoded post-processing: `_SKILL_STOPWORDS`, `_SKILL_ALIASES`, `_SHORT_TECH_TOKENS`, and a substring-based QA check against `jd_raw`.

Two recurring failure modes drive this redesign:

1. **`failed_qa`** — the LLM hallucinates compound skills (e.g., "jenkins ci") that are not literal substrings of the JD. Each fix requires expanding a hand-maintained alias / stopword / short-token dictionary. The dictionary becomes a long-term liability.
2. **`failed_schema`** — the LLM occasionally returns truncated or malformed JSON. The current single-attempt parsing has no structured retry path, no error-type discrimination, and no salvage of partial results.

Recent run (`JD_PARSE_PARSER_VERSION=2 JD_PARSE_LIMIT=20`): 17 ok, 1 failed_qa, 2 failed_schema. The 15% failure rate is acceptable for a prototype but each new failure mode adds a hardcoded patch. The user explicitly requested a more autonomous solution that abandons the current architecture.

## 2. Goals & Non-Goals

### Goals
- Eliminate hand-maintained `_SKILL_STOPWORDS` / `_SKILL_ALIASES` / `_SHORT_TECH_TOKENS` dictionaries.
- Anchor every extracted skill to a stable canonical ID from a versioned ontology (ESCO + O*NET + local extension).
- Replace substring QA with **evidence-based QA**: validate the LLM's claimed evidence span, not the skill string.
- Cleanly separate concerns into 6 testable components with abstracted infrastructure (Embedder / LLM endpoint).
- Coexist with v1/v2 during migration; zero-risk cutover via dual-table parallel run.
- Provide structured failure modes that can be diagnosed and reprocessed without manual triage.

### Non-Goals
- Profile-side canonicalization (separate spec — see Future Work). The v3 scorer will use a transitional altLabel-reverse-lookup against profile strings.
- Replacing the existing fine-tuned LLM endpoint at `localhost:8091`. Selector LLM is abstracted; concrete model is an implementation detail.
- Real-time / streaming parse. Batch is sufficient.
- Multi-tenant ontology (a single global ontology serves all jobs).

## 3. Architecture Overview

```
JD raw text
  │
  ├─[1] Chunker          → JD → list of (text, section_label, char_offsets)
  ├─[2] Embedder         → batch embed text chunks
  ├─[3] Hybrid Retriever → BM25 ⨁ semantic top-K → RRF fusion → top-K candidates
  ├─[4] Selector LLM     → JD + candidate menu → { picked_skills, new_candidates } with evidence
  ├─[5] Evidence-based QA → verify each evidence span (altLabel ⟶ embedding fallback)
  ├─[6] Candidate Router → resolve / reuse / record candidate observations
  └─[7] Transactional Writer → jd_skills_v3 + skill_candidates + skill_candidate_observations
```

The v1/v2 pipeline (`src/ats_score/jd_parse.py`, `jobs.jd_structured`) remains operational throughout the migration. v3 writes to new tables. A `--scorer-version` flag in `batch_score.py` controls which path produces scores.

## 4. Data Model

### 4.1 `jobs.skill_ontology` (new)

Unified table for ESCO + O*NET + locally-promoted skills.

| Column | Type | Notes |
|---|---|---|
| `skill_id` | TEXT | Internal canonical ID, format `<source>:<external_id>` (e.g., `esco:S1.2.3`, `onet:43-9011.00`, `local:<uuid>`). PK with `source_version`. |
| `source` | ENUM(`esco`, `onet`, `local`) | |
| `source_uri` | TEXT NULL | Original URI when applicable. |
| `preferred_label` | TEXT | |
| `alt_labels` | TEXT[] | Multilingual aliases. |
| `description` | TEXT | Used for embedding. |
| `embedding` | VECTOR(384) | pgvector; fallback: JSONB + in-memory numpy. |
| `parent_ids` | TEXT[] | Hierarchical parents using internal `skill_id`s. |
| `source_version` | TEXT | e.g., `1.2.0`. |
| `is_active` | BOOLEAN | Default TRUE. Versioned activation enables rollback without TRUNCATE. |
| `created_at` / `updated_at` | TIMESTAMPTZ | |

**PK:** `(skill_id, source_version)`. Retriever / QA filter on `is_active=TRUE`.

### 4.2 `jobs.skill_candidates` (new)

LLM-reported skills not yet in the ontology.

| Column | Type | Notes |
|---|---|---|
| `candidate_id` | UUID PK | Permanent. |
| `surface_forms` | TEXT[] | All observed surface forms (e.g., `["Bun", "bun.sh", "Bun runtime"]`). |
| `normalized_form` | TEXT | Display + LLM prompt form (lowercase, ICU-normalized, whitespace-collapsed). Non-unique index for fast literal lookup. |
| `embedding` | VECTOR(384) | For dedupe / alias detection. |
| `evidence_count` | INT | Total observations (only incremented on real observation insert). |
| `distinct_jd_count` | INT | Recomputed via SELECT COUNT(DISTINCT) after each observation insert. |
| `distinct_company_count` | INT | Same. |
| `first_seen_at` / `last_seen_at` | TIMESTAMPTZ | |
| `status` | ENUM | `candidate`, `approved_pending_review`, `approved`, `alias_of`, `rejected`. |
| `alias_of_skill_id` | TEXT NULL | When `status=alias_of`. References `skill_ontology.skill_id`. |
| `promoted_to_skill_id` | TEXT NULL | When `status=approved`, the `local:<uuid>` ID written to `skill_ontology`. **Permanent canonical once assigned.** |
| `possible_duplicates` | JSONB | `[{candidate_id|skill_id, cosine, source}, ...]` populated by router when embedding cosine ≥ 0.92 hits existing rows. Not auto-merged. |
| `llm_self_judge` | JSONB | LLM self-classification output (debug only). |

**No surface_form unique constraint.** Dedupe is router responsibility.

**Scorer consumption rule:** `status=candidate` rows are persisted for governance and promotion-queue tracking but are **not** consumed by the scorer. Only `approved` and `approved_pending_review` candidate IDs appear in `jd_skills_v3.required_candidate_ids` / `preferred_candidate_ids`.

### 4.3 `jobs.skill_candidate_observations` (new)

Per-(candidate, JD, evidence) record for review and counting.

```sql
CREATE TABLE jobs.skill_candidate_observations (
  candidate_id     UUID NOT NULL REFERENCES jobs.skill_candidates,
  job_id           UUID NOT NULL,
  company_id       UUID NULL,
  evidence_hash    TEXT NOT NULL,        -- sha1(normalized evidence_span)
  evidence_span    TEXT NOT NULL,        -- raw text (for review only)
  section_label    TEXT,
  observed_at      TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (candidate_id, job_id, evidence_hash)
);
```

### 4.4 `jobs.jd_skills_v3` (new)

Per-JD parse result.

| Column | Type | Notes |
|---|---|---|
| `id` | UUID PK | |
| `job_id` | UUID | |
| `attempt_count` | INT | Monotonically increasing per job_id. |
| `last_attempted_at` | TIMESTAMPTZ | |
| `required_skill_ids` | TEXT[] | Accepted ontology skill IDs (ESCO / O*NET / `local:`) marked required. May contain any source from `skill_ontology`. |
| `preferred_skill_ids` | TEXT[] | Same, preferred. |
| `required_candidate_ids` | UUID[] | **Only** `approved` / `approved_pending_review` local candidates. `status=candidate` new skills are recorded in `skill_candidates` + `skill_candidate_observations` + `qa_report` but **never** written here. |
| `preferred_candidate_ids` | UUID[] | Same. `status=candidate` new skills excluded. |
| `min_years_experience` | INT NULL | |
| `education_level` | TEXT NULL | |
| `jd_hash` | TEXT | sha256(jd_raw) for idempotency. |
| `qa_report` | JSONB | See §4.5. |
| `status` | ENUM | See §6.1. |
| `error_detail` | JSONB | Structured. See §6.2. |
| `ontology_version` | TEXT | e.g., `esco:1.2.0+onet:28.0+local:2026-05-06`. |
| `selector_model` | TEXT | e.g., `localhost:8091/qwen-jdparse-ft-v3`. |
| `embedder_model` | TEXT | e.g., `BAAI/bge-small-en-v1.5`. |
| `qa_config_version` | TEXT | Bumped when QA thresholds/logic change. |
| `selector_config_version` | TEXT | Bumped when selector prompt changes. |
| `created_at` | TIMESTAMPTZ | |

**Constraint:** `UNIQUE (job_id, attempt_count)`. Each parse attempt writes a new row; scorer reads `ORDER BY attempt_count DESC LIMIT 1` per job_id.

### 4.5 `qa_report` JSONB structure

```json
{
  "accepted": [
    {
      "skill_id": "esco:S1.2.3",
      "ref_kind": "ontology" | "candidate",
      "requirement_kind": "required" | "preferred",
      "qa_status": "passed_altlabel" | "passed_embedding",
      "evidence": [
        {
          "matched_text": "Jenkins",
          "match_method": "altlabel" | "embedding",
          "char_start": 1842,
          "char_end": 1849,
          "similarity": null
        }
      ],
      "section_label": "skills",
      "confidence": 0.92,
      "llm_reasoning": "..."
    }
  ],
  "dropped_picked": [
    {
      "skill_id_attempted": "esco:S99.99.99",
      "drop_reason": "candidate_id_violation" | "evidence_span_violation" |
                     "failed_evidence_irrelevant" | "failed_span_fabricated",
      "evidence_span_attempted": "...",
      "llm_reasoning": "..."
    }
  ],
  "dropped_new_candidates": [
    {
      "surface_form_attempted": "Bun runtime",
      "drop_reason": "evidence_span_violation" | "failed_span_fabricated",
      "evidence_span_attempted": "...",
      "llm_reasoning": "..."
    }
  ],
  "warnings": ["low_signal_section:requirements", "fuzzy_offset_recovered:2"],
  "config_thresholds": {
    "invalid_item_max_ratio": 0.5,
    "evidence_irrelevant_embedding_min": 0.70,
    "altlabel_window_chars": 50
  },
  "stage_timings_ms": {"chunk": 5, "retrieve": 80, "select": 1200, "qa": 30, "write": 15}
}
```

Scorer **only** consumes top-level array fields and `qa_report.accepted`. `dropped_picked`, `dropped_new_candidates`, `warnings`, and `llm_reasoning` are debug/audit only.

## 5. Component Interfaces

All under `src/ats_score/jd_parse_v3/`. Each component is a single file, small, independently testable.

### 5.1 `chunker.py`
```python
class JDChunk(BaseModel):
    text: str
    section_label: Literal["skills","requirements","qualifications",
                           "responsibilities","about","unknown"]
    char_start: int
    char_end: int

class Chunker(Protocol):
    def chunk(self, jd_raw: str) -> list[JDChunk]: ...
```
Default impl: regex-based section heading detection (Skills, Requirements, Qualifications, Must Have, Nice to Have, Responsibilities, About). No headings → entire JD as one `unknown` chunk.

### 5.2 `embedder.py`
```python
class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> list[list[float]]: ...
```
Default impl: `LocalSentenceTransformerEmbedder` using `BAAI/bge-small-en-v1.5`. Alternative: `OpenAIEmbedder`.

### 5.3 `retriever.py`
```python
class SkillCandidate(BaseModel):
    skill_id: str
    preferred_label: str
    alt_labels: list[str]
    description: str
    retrieval_signals: dict   # {bm25_rank, semantic_rank, rrf_score}

class Retriever(Protocol):
    def retrieve(self, chunk: JDChunk) -> list[SkillCandidate]: ...
```
Default impl: BM25 (over `preferred_label || alt_labels`) + semantic KNN (pgvector or in-memory numpy fallback) → Reciprocal Rank Fusion (`score = Σ 1/(60+rank_i)`) → top-K. Retrieval parameters (`lexical_top_k`, `semantic_top_k`, `final_top_k`, `rrf_k_constant`) are configurable via `JDParseV3Config` and injected into the concrete Retriever at construction time. Filters `is_active=TRUE`.

### 5.4 `selector.py`
```python
class PickedSkill(BaseModel):
    skill_id: str
    requirement_kind: Literal["required","preferred"]
    evidence_span: str
    evidence_char_start: int   # LLM-reported, system-corrected
    evidence_char_end: int
    section_label: str
    confidence: float
    llm_reasoning: str

class NewCandidate(BaseModel):
    surface_form: str
    requirement_kind: Literal["required","preferred"]
    evidence_span: str
    evidence_char_start: int
    evidence_char_end: int
    section_label: str
    confidence: float
    llm_reasoning: str

class SelectorOutput(BaseModel):
    picked: list[PickedSkill]
    new_candidates: list[NewCandidate]

class Selector(Protocol):
    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate]) -> SelectorOutput: ...
```
Default impl: LLM call with strict JSON-schema output. Prompt requires `evidence_span` to be verbatim from JD. System recomputes `evidence_char_start/end` via `jd_raw.find(normalized(evidence_span))`; LLM-reported offsets are diagnostic only.

**Retry policy** (§6.3):
- `JSON_PARSE_FAIL` → retry with same prompt (1×)
- `PYDANTIC_VALIDATION_FAIL` → retry with same prompt (1×)
- `CANDIDATE_ID_VIOLATION` → retry with corrective prompt addendum listing valid IDs (1×)
- `EVIDENCE_SPAN_VIOLATION` → retry with corrective prompt addendum (1×)

### 5.5 `qa.py`
```python
class QAResult(BaseModel):
    skill_id: str
    qa_status: Literal["passed_altlabel","passed_embedding",
                       "failed_span_fabricated","failed_evidence_irrelevant"]
    evidence: list[Evidence]
    qa_warnings: list[str]

class DroppedPicked(BaseModel):
    skill_id_attempted: str
    drop_reason: Literal["candidate_id_violation","evidence_span_violation",
                         "failed_evidence_irrelevant","failed_span_fabricated"]
    evidence_span_attempted: str
    llm_reasoning: str

class DroppedNewCandidate(BaseModel):
    surface_form_attempted: str
    drop_reason: Literal["evidence_span_violation","failed_span_fabricated"]
    evidence_span_attempted: str
    llm_reasoning: str

class QAVerificationOutput(BaseModel):
    accepted_picked: list[QAResult]
    dropped_picked: list[DroppedPicked]
    accepted_new_candidates: list[NewCandidate]   # passed evidence validation
    dropped_new_candidates: list[DroppedNewCandidate]

class QA(Protocol):
    def verify(self, jd_raw: str,
               picked: list[PickedSkill],
               new_candidates: list[NewCandidate],
               ontology: dict[str, OntologyRow]) -> QAVerificationOutput:
        ...
```
`OntologyRow` is a dataclass/ORM instance representing a `skill_ontology` row with `preferred_label`, `alt_labels`, `description`, and `embedding` fields.

**Both `picked` and `new_candidates` go through evidence validation.** For each:
1. **Span verification:** `jd_raw[start:end] == evidence_span` (after normalization). Failure → `failed_span_fabricated`. System-corrects offset via `find()` before failing; logs `fuzzy_offset_recovered` warning if correction needed.
2. **Span ↔ skill relevance** (picked only; new candidates skip this step):
   - **(a)** Any `altLabel` of the skill present in `evidence_span ± altlabel_window_chars` (default 50)? → `passed_altlabel`
   - **(b)** Else `cosine(embed(evidence_span), embed(skill.description)) ≥ evidence_irrelevant_embedding_min` (default 0.70)? → `passed_embedding`
   - Else → `failed_evidence_irrelevant`
3. **Section sanity:** if `section_label ∈ low_signal_sections` (default `{about, responsibilities, unknown}`) → emit warning, do not fail.

**QA output feeds pipeline status logic:** `accepted_picked` determines status (`ok`, `ok_with_warnings`, `partial`, `failed_qa`). `dropped_picked` populates `qa_report.dropped_picked`. Valid new candidates (passed evidence validation) are recorded in `skill_candidates` + `skill_candidate_observations` as `status=candidate`; their evidence is saved but they do **not** populate `required_candidate_ids` / `preferred_candidate_ids` until promoted. `dropped_new_candidates` populate `qa_report.dropped_new_candidates` only.

### 5.6 `candidate_router.py`
```python
class ResolvedCandidate(BaseModel):
    candidate_id: UUID
    is_newly_created: bool
    matched_via: Literal["literal","embedding_possible_dup","new"]
    possible_duplicates: list[tuple[UUID|str, float]]

class CandidateRouter:
    def upsert_and_record(self,
                          new_candidates: list[NewCandidate],
                          job_id: UUID,
                          company_id: UUID | None) -> list[ResolvedCandidate]:
        ...
```

Resolution order:
1. **Literal layer (fast):** lookup by `normalized_form` or membership in `surface_forms[]`. Hit → reuse `candidate_id`, append surface_form if new.
2. **Semantic layer (slow):** embed surface_form, search cosine ≥ `duplicate_cosine_threshold` (default 0.92). Hit → **do not auto-merge.** Create new `candidate_id`, populate `possible_duplicates` with matches. Promotion script / human review handles merging.
3. **No match:** create new `candidate_id`.

### 5.7 `pipeline.py`
```python
class JDParseV3Pipeline:
    def __init__(self, chunker, embedder, retriever, selector, qa, router, writer, config): ...
    def parse(self, jd_raw: str, job_id: UUID,
              company_id: UUID | None) -> JDSkillsV3: ...
```
Sole entry point. `scripts/parse_jd_v3.py` constructs default pipeline and loops.

### 5.8 Out-of-band scripts (`scripts/`)
- `import_esco.py --version <v> [--activate] [--rollback-to <v>]` — versioned ESCO import.
- `import_onet.py --version <v>` — same for O*NET.
- `parse_jd_v3.py` — batch parse driver (replaces `parse_jd_structured.py` for v3).
- `promote_candidates.py` — scan `skill_candidates` where `distinct_jd_count ≥ promotion_distinct_jd_count_min` (default 3) and `status=candidate` → run LLM self-judge → route to `approved_pending_review` / `alias_of` / `rejected`.
- `review_candidates.py` — interactive CLI for human review of `approved_pending_review` queue. Shows surface_forms + sample evidence spans + possible_duplicates.
- `eval_v3_vs_v2.py` — comparative report on a JD batch.
- `cutover_gate_check.py` — runs all cutover-gate metrics, outputs GO/NO-GO.
- `v3_weekly_health.py` — Phase 4 weekly metrics report.

## 6. Status Machine, Errors, Retries

### 6.1 `jd_skills_v3.status` values

**Status is computed over picked skills only.** New candidate evidence spans are validated, but fresh `status=candidate` skills are governance-only — they are recorded in `skill_candidates` + `skill_candidate_observations` + `qa_report.accepted_new_candidates` but never written to `required_candidate_ids` / `preferred_candidate_ids`. They do **not** affect status computation.

| status | meaning | written | scorer reads |
|---|---|---|---|
| `ok` | 100% picked passed QA; 0 dropped picked, 0 warnings | yes | yes |
| `ok_with_warnings` | 100% picked passed QA; warnings present (fuzzy offset recovery, low_signal_section, etc.) **but no picked skills were dropped** | yes | yes |
| `partial` | ≥1 picked passed QA AND ≥1 picked failed QA or was dropped by selector (e.g., candidate_id_violation below threshold) | yes (only passed) | yes |
| `failed_qa` | 0 picked passed QA. Governance evidence retained in `qa_report` (observations, dropped_picked, dropped_new_candidates, warnings) for diagnosis and reprocessing | yes (empty skill arrays + full qa_report) | no |
| `failed_schema` | Selector unrecoverable after retries (invalid ratio exceeded threshold) | yes (empty arrays + error_detail) | no |
| `failed_endpoint` | LLM/embedder/DB transient failure after retries | yes (empty arrays) | no |

**Scorer consumption rule:** `scorer reads = yes` only when `required_skill_ids` + `preferred_skill_ids` + `required_candidate_ids` + `preferred_candidate_ids` together are non-empty after filtering. If `status = ok` or `ok_with_warnings` but all arrays are empty (possible if the JD contained only candidate-level skills, none promoted), scorer still reads but receives empty inputs. This is distinct from `failed_qa` because the parse itself succeeded.

Priority for status assignment: `failed_endpoint` > `failed_schema` > `failed_qa` > `partial` > `ok_with_warnings` > `ok`.

**All failures are persisted** (not just logged). Reprocessing queries `WHERE status NOT IN ('ok','ok_with_warnings','partial')` or stale-version rows.

### 6.2 `error_detail` JSONB structure

```json
{
  "error_type": "failed_schema_candidate_id",
  "stage": "selector",
  "violations": [
    {"kind": "candidate_id_violation", "value": "esco:S99.99.99", "reason": "not in retrieved menu"},
    {"kind": "evidence_span_violation", "value": "Jenkins CI", "reason": "not found in jd_raw"}
  ],
  "retries": 1,
  "raw_llm_output_snippet": "..."
}
```

`error_detail` is set only on `failed_*` status. Selector violations that are dropped without failing the entire row appear in `qa_report.dropped_picked`.

### 6.3 Retry & threshold matrix

| Failure | Action | Config |
|---|---|---|
| `JSON_PARSE_FAIL` | Retry once same prompt | `selector_max_retries=1` |
| `PYDANTIC_VALIDATION_FAIL` | Retry once same prompt | same |
| Selector violation (any type) | 1. Attempt per-item repair (`evidence_span` → fuzzy `find()`; `candidate_id` → no repair). 2. Compute `invalid_ratio = invalid_count / total_picked`. 3. If `invalid_ratio ≤ threshold` (default 0.5): **drop invalid items**, keep valid ones, do NOT retry. 4. If `invalid_ratio > threshold`: retry once with corrective prompt addendum, then `failed_schema` if still above threshold. | `selector_max_retries=1`, `invalid_item_max_ratio=0.5` |
| LLM endpoint 5xx / timeout | Exponential backoff `[1s, 3s, 9s]` (default) | `llm_max_retries=3` |
| Embedder failure | Same backoff | same |
| DB write failure | Transaction rollback; raise to caller | none (caller handles) |

### 6.4 Idempotency

- Skip parse if all of: `status IN ('ok','ok_with_warnings','partial')` AND `ontology_version`, `selector_model`, `embedder_model`, `qa_config_version`, `selector_config_version` all match current runtime.
- Mismatch → reparse, write new row with `attempt_count + 1`.

**Concurrency protection:**
- `UNIQUE (job_id, attempt_count)` constraint.
- Atomic insert: `INSERT ... SELECT job_id, COALESCE(MAX(attempt_count),0)+1 ...`.
- Application-layer retry on `IntegrityError` (max 3).
- `pg_advisory_xact_lock(hashtextextended(job_id::text, 0))` at start of writer transaction blocks concurrent writes to same job_id.

### 6.5 Transactional Writer

```sql
BEGIN;
SELECT pg_advisory_xact_lock(hashtextextended(:job_id::text, 0));

INSERT INTO jobs.jd_skills_v3 (job_id, attempt_count, ...)
SELECT :job_id, COALESCE(MAX(attempt_count),0)+1, ...
FROM jobs.jd_skills_v3 WHERE job_id = :job_id
RETURNING id, attempt_count;

-- For each new_candidate:
WITH inserted AS (
  INSERT INTO jobs.skill_candidate_observations
    (candidate_id, job_id, company_id, evidence_hash, evidence_span, section_label)
  VALUES (...)
  ON CONFLICT (candidate_id, job_id, evidence_hash) DO NOTHING
  RETURNING candidate_id
)
UPDATE jobs.skill_candidates sc
SET evidence_count = evidence_count + 1,
    last_seen_at = now()
WHERE sc.candidate_id = (SELECT candidate_id FROM inserted);

-- Recompute distinct counts per affected candidate:
UPDATE jobs.skill_candidates sc
SET distinct_jd_count = sub.jd_n,
    distinct_company_count = sub.co_n
FROM (
  SELECT COUNT(DISTINCT job_id) AS jd_n,
         COUNT(DISTINCT company_id) FILTER (WHERE company_id IS NOT NULL) AS co_n
  FROM jobs.skill_candidate_observations
  WHERE candidate_id = :cid
) sub
WHERE sc.candidate_id = :cid;

COMMIT;
```

`evidence_count` is **only** incremented when an observation row was actually inserted (CTE returns non-empty).

Schema/QA/endpoint failure rows write `jd_skills_v3` only — no observations, no candidate count changes.

## 7. Configuration

`src/ats_score/jd_parse_v3/config.py`:

```python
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
    # version fingerprints (written into jd_skills_v3)
    qa_config_version: str = "v1"
    selector_config_version: str = "v1"
```

Environment variables override (`JD_PARSE_V3_*`). Test fixtures replace per-test.

## 8. Testing Strategy

### 8.1 Unit (target 80% per component)
- `test_chunker.py` — section heading recognition, no-heading fallback, multilingual JDs
- `test_embedder.py` — protocol contract: `dim` consistency, batch order preservation, empty input
- `test_retriever.py` — BM25 / semantic / RRF in isolation; 50-row mini ontology fixture
- `test_selector.py` — mock LLM; cover all 4 schema error types and retry paths; verify ratio thresholds
- `test_qa.py` — span verification, altLabel window, embedding fallback, fuzzy offset recovery, low_signal warning
- `test_candidate_router.py` — literal hit reuse; semantic ≥0.92 records possible_duplicates without merging; ICU normalization edge cases (trailing punctuation, emoji, mixed-script)
- `test_pipeline.py` — 6 components mocked; end-to-end status state machine

### 8.2 Integration (real Postgres)
- `test_v3_db_writes.py` — 30-row ESCO fixture + 3 candidate fixture
  - single JD parse → 4 tables consistent
  - reparse same job_id → attempt_count increments, unique constraint enforced
  - simulated concurrent 2-worker race → one succeeds, one IntegrityError-retries
  - `ON CONFLICT DO NOTHING` → evidence_count unchanged
  - distinct_jd_count / distinct_company_count recomputation correct
- `test_v3_idempotency.py` — each version field change triggers reparse; all-match skips

### 8.3 Regression (golden set)
- **MVP (Phase 1):** 30 JDs (20 high-quality + 10 v2 failure cases including the `jenkins ci` case → expects ESCO Jenkins + ESCO CI/CD as separate IDs).
- **Cutover gate (pre-Phase 3):** expanded to **80–100 JDs**, stratified by industry / size / language to avoid corpus bias.

### 8.4 Property tests (hypothesis)
- `evidence_span` is always a substring of `jd_raw` (after normalization)
- `attempt_count` strictly monotonic per `job_id`
- `qa_report.accepted` ⊆ top-level skill arrays; `qa_report.dropped_picked` ∩ top-level arrays = ∅

### 8.5 Evaluation harness
- `scripts/eval_v3_vs_v2.py` — same JD batch through v2 and v3, output diff report (picked deltas, QA pass rate, latency, cost).

## 9. Migration Plan

### Phase 0 — Preparation (no runtime change)
1. Enable pgvector extension (or commit to in-memory numpy fallback).
2. Create 4 new tables.
3. Run `import_esco.py --version 1.2.0 --activate` → ~14k ontology rows.
4. (Optional) `import_onet.py --version 28.0`.

### Phase 1 — v3 implementation + dry run
1. Implement 6 components + writer + scripts.
2. Unit + integration tests pass.
3. `parse_jd_v3.py` populates `jd_skills_v3` for all 724 existing JDs (does not touch `jd_structured`).
4. `eval_v3_vs_v2.py` produces comparison report.
5. Human review of `approved_pending_review` queue via `review_candidates.py`.

### Phase 2 — transitional scorer v2 (dual-track)
1. `ats_score/scorer_v2.py` reads `jd_skills_v3` ESCO IDs + candidate IDs.
2. **Profile-side is transitional:** scorer expands each ESCO ID's altLabels and substring-matches against profile strings. **This is not the terminal state** — see Future Work for `profile_parse_v3`.
3. `batch_score.py` adds `--scorer-version=v1|v2|both`, default `v1`.
4. `both` mode runs both scorers, writes `score_v1` and `score_v2` columns, outputs Pearson correlation report (reusing existing tooling).
5. Expand golden set from 30 → 80–100 JDs.

### Phase 3 — cutover gate + default switch

**Cutover requires ALL of:**

| Metric | Threshold |
|---|---|
| Pearson(v1, v2 score) | ≥ 0.80 |
| Top-10 candidate overlap rate | ≥ 0.70 |
| Top-20 candidate overlap rate | ≥ 0.80 |
| `jd_skills_v3` `ok` + `ok_with_warnings` rate | ≥ 90% |
| `failed_qa` rate | ≤ 3% |
| `failed_schema` rate | ≤ 2% |
| Known-fail-case improvement (30 v2 failures) | v3 fixes ≥ 24 / 30 (80%) |
| Per-JD avg latency vs v2 | ≤ 2× |
| Per-JD avg cost vs v2 (if cloud LLM) | ≤ 3× |

`scripts/cutover_gate_check.py` enforces this. Any miss → block cutover, return to Phase 2 for tuning.

If gate passes:
1. `batch_score.py` default switches to `--scorer-version=v2`.

### Phase 4 — observation period (active, not passive)
1. `scripts/v3_weekly_health.py` runs every week, generates markdown report:
   - Score distribution comparison (v1 vs v2 same candidate-job pairs)
   - Top-N (10, 20) overlap trend
   - Failure rate trend by status
   - Candidate promotion queue depth
2. Required minimum 4 weekly reports + no regression alarms before Phase 5.

### Phase 5 — deprecate v1/v2
1. Mark `src/ats_score/jd_parse.py` as deprecated (module-level `DeprecationWarning`).
2. Mark `jobs.jd_structured` as archived (README note + view restricted).
3. Next major release: physical removal of v1 code and `jd_structured` table.

### Rollback
- Any phase failure → `batch_score.py --scorer-version=v1` instantly reverts scoring.
- v3 data corrupt → `DELETE FROM jd_skills_v3` and rerun (does not touch v1 data).
- Bad ontology import → flip `is_active=FALSE` on bad version, `is_active=TRUE` on previous version. **No TRUNCATE in production.**

## 10. Observability

Per-JD parse emits one structured JSON line to stderr:
```json
{"job_id": "...", "status": "ok", "n_picked": 5, "n_new_candidates": 1,
 "n_qa_passed": 5, "stage_timings_ms": {"chunk":5,"retrieve":80,"select":1200,"qa":30,"write":15},
 "attempt_count": 1, "ontology_version": "esco:1.2.0+onet:28.0+local:2026-05-06"}
```

Batch driver emits final summary: status histogram, avg/p50/p95 latency, QA pass rate, cost estimate.

`v3_weekly_health.py` (Phase 4) consumes Postgres queries to build trend reports.

## 11. Future Work (out of scope for this spec)

1. **`profile_parse_v3`** — apply the same taxonomy-anchored pipeline to candidate profiles (resume / self-reported skills). Terminal-state scorer (v3) reads `jd_skills_v3.required_skill_ids` ↔ `profile_skills_v3.skill_ids` directly via set/cosine, eliminating the transitional altLabel reverse-lookup. **Separate brainstorm + spec required.**
2. Multi-language ontology activation per job locale.
3. Active learning loop: candidates approved by humans automatically tune retriever / selector prompts.
4. Real-time parse API (current scope: batch only).

## 12. Open Questions

None at spec-write time. All decisions during brainstorming were resolved (see commit history of this file).

---
