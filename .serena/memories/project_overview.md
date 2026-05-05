# ATS Score — Project Overview

Three-layer resume scoring system that simulates real-world ATS platforms.

**Purpose**: Production-ready Python library implementing academic research on ATS matching algorithms.
**License**: MIT
**Python**: >=3.11, managed via `uv`

## Three-Layer Architecture

| Layer | Algorithm | Model | Purpose |
|-------|-----------|-------|---------|
| 1 — Keyword | BM25S (k1=1.2, b=0.75) | — | Taleo-style exact keyword matching |
| 2 — Semantic | Cosine similarity | BAAI/bge-base-en-v1.5 (768d) | Workday/Greenhouse semantic matching |
| 3 — Job Title | Cosine similarity | TechWolf/JobBERT-v3 (1024d) | Cross-lingual job title normalization |

Default weights: (0.35, 0.45, 0.20)
38 tests, all passing.

## Key Dependencies
- `bm25s` — Fast Python BM25 implementation
- `sentence-transformers` — BGE and JobBERT-v3 encoders
- `pydantic` — Schema validation
- `pdfplumber`, `python-docx` — Resume parsing
