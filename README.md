# ATS Score

Three-layer resume scoring system inspired by academic research on ATS matching algorithms.

| Layer | Algorithm | What It Evaluates |
|-------|-----------|-------------------|
| 1 — Keyword | BM25S | Exact keyword overlap, Taleo-style |
| 2 — Semantic | BGE (BAAI/bge-base-en-v1.5) | Embedding-based semantic similarity |
| 3 — Job Title | JobBERT-v3 (TechWolf) | Cross-lingual job title matching |

## Install

```bash
git clone <repo>
cd ats-score
uv sync --extra dev
```

## Quick Start

```python
from ats_score.scorer import AtsScorer
from ats_score.schemas import Resume, JobDescription

scorer = AtsScorer()

resume = Resume(
    raw_text="Senior Python Developer with 8 years experience in Django, Flask, AWS",
    job_titles=["Senior Python Developer"],
)

jd = JobDescription(
    raw_text="Looking for a Backend Engineer with Python and cloud experience.",
    job_title="Backend Engineer",
)

result = scorer.score(resume, jd)

print(f"Final: {result.final_score:.2f}")
print(f"  Keyword:  {result.keyword.score:.2f}")
print(f"  Semantic: {result.semantic.score:.2f}")
print(f"  Title:    {result.jobtitle.score:.2f}")
print(f"  Flags:    {result.risk_flags}")
```

## Output

```
Final: 0.70
  Keyword:  0.61
  Semantic: 0.77
  Title:    0.72
  Flags:    []
```

## Custom Weights

```python
# Keyword-heavy (Taleo-style)
scorer = AtsScorer(weights=(0.6, 0.3, 0.1))

# Semantic-heavy (Workday-style)
scorer = AtsScorer(weights=(0.2, 0.7, 0.1))
```

## Custom Encoder

```python
from ats_score.layers.semantic import SemanticLayer
layer = SemanticLayer()
layer.set_encoder(my_custom_encoder)  # must have .encode(texts) -> np.ndarray
```

## Batch Scoring

```python
results = scorer.score_batch([resume1, resume2, resume3], jd)
for r in results:
    print(r.final_score)
```

## Run Tests

```bash
uv run pytest -v
```

## Architecture

```
AtsScorer
├── KeywordLayer (BM25S)
│   └── JD as query, resume as document
│   └── Normalizes raw BM25 scores to [0,1]
├── SemanticLayer (BGE or custom encoder)
│   └── Cosine similarity of normalized embeddings
└── JobTitleLayer (JobBERT-v3)
    └── Best-match cosine similarity across resume titles
```
