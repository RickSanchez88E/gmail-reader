"""Full pairwise feature extraction with ML models (BGE, JobBERT, BM25).

Computes all cross-text features in one pass. Models are called once per model type
(not per platform). Results cached by (resume_hash, jd_hash, model_version, extractor_version).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ats_score.layers.keyword import ChunkedKeywordScorer
from ats_score.layers.section import SectionLayer
from ats_score.quick_features import QuickFeatureExtractor, _SKILL_ABBREVIATIONS
from ats_score.schemas import JobDescription, Resume

# Lazy-loaded ML models
_ENCODER_CACHE: dict[str, object] = {}
_JOBBERT_CACHE: dict[str, object] = {}

MODEL_VERSION = "1.0.0"
EXTRACTOR_VERSION = "1.0.0"
BGE_MODEL = "BAAI/bge-base-en-v1.5"
JOBBERT_MODEL = "TechWolf/JobBERT-v3"


# ---------------------------------------------------------------------------
# PairwiseFeatures dataclass
# ---------------------------------------------------------------------------

@dataclass
class PairwiseFeatures:
    resume_hash: str
    jd_hash: str
    model_version: str
    extractor_version: str
    # Embedding-derived
    semantic_similarity: float = 0.0
    # Title matching
    title_similarity: float = 0.0
    best_matched_title: str = ""
    # Keyword-derived
    keyword_overlap_required: float = 0.0
    keyword_overlap_preferred: float = 0.0
    matched_required: list[str] = field(default_factory=list)
    unmatched_required: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    unmatched_preferred: list[str] = field(default_factory=list)
    # BM25
    bm25_chunk_score: float = 0.0
    bm25_section_scores: dict[str, float] = field(default_factory=dict)
    # Section
    resume_sections: dict[str, str] = field(default_factory=dict)
    jd_sections: dict[str, str] = field(default_factory=dict)
    resume_section_names: list[str] = field(default_factory=list)
    jd_section_names: list[str] = field(default_factory=list)
    # Skills
    resume_skills_normalized: list[str] = field(default_factory=list)
    jd_skills_normalized: list[str] = field(default_factory=list)
    skills_jaccard: float = 0.0


# ---------------------------------------------------------------------------
# FullFeatureExtractor
# ---------------------------------------------------------------------------

class FullFeatureExtractor:
    """Extract all pairwise features using ML models.

    Models loaded lazily and shared at process level.
    Each model is called once (not per-platform).
    """

    def __init__(
        self,
        bge_model: str | None = None,
        jobbert_model: str | None = None,
    ):
        self._bge_model = bge_model or BGE_MODEL
        self._jobbert_model = jobbert_model or JOBBERT_MODEL
        self._quick = QuickFeatureExtractor()
        self._section_layer: SectionLayer | None = None
        self._chunked: ChunkedKeywordScorer | None = None

    def extract(self, resume: Resume, jd: JobDescription) -> PairwiseFeatures:
        resume_hash = hashlib.sha256(resume.raw_text.encode()).hexdigest()[:32]
        jd_hash = hashlib.sha256(jd.raw_text.encode()).hexdigest()[:32]

        # Quick features first (CPU-only, fast)
        qf = self._quick.extract(resume, jd)

        # Semantic similarity via BGE
        semantic_sim = 0.0
        if resume.raw_text.strip() and jd.raw_text.strip():
            try:
                import numpy as np
                encoder = self._get_bge_encoder()
                embeddings = encoder.encode(
                    [resume.raw_text, jd.raw_text], normalize_embeddings=True
                )
                semantic_sim = round(float(np.dot(embeddings[0], embeddings[1])), 4)
                semantic_sim = max(0.0, semantic_sim)
            except Exception:
                semantic_sim = 0.0

        # Title similarity via JobBERT
        title_sim = 0.0
        best_title = ""
        resume_titles = resume.job_titles or []
        jd_title = jd.job_title
        if resume_titles and jd_title.strip():
            try:
                import numpy as np
                encoder = self._get_jobbert_encoder()
                titles = [jd_title] + resume_titles
                embeddings = encoder.encode(titles, normalize_embeddings=True)
                jd_emb = embeddings[0]
                resume_embs = embeddings[1:]
                similarities = np.dot(resume_embs, jd_emb)
                best_idx = int(np.argmax(similarities))
                title_sim = round(float(similarities[best_idx]), 4)
                title_sim = max(0.0, title_sim)
                best_title = resume_titles[best_idx]
            except Exception:
                title_sim = 0.0
                best_title = ""

        # BM25 chunk score
        bm25_chunk = 0.0
        if resume.raw_text.strip() and jd.raw_text.strip():
            try:
                if self._chunked is None:
                    self._chunked = ChunkedKeywordScorer()
                chunks = [
                    line.strip()
                    for line in resume.raw_text.splitlines()
                    if len(line.strip()) >= 3
                ]
                bm25_chunk = self._chunked.score_chunks(chunks, jd.raw_text)
            except Exception:
                bm25_chunk = 0.0

        # BM25 section scores
        bm25_sections: dict[str, float] = {}
        if qf.resume_sections and qf.jd_sections:
            try:
                if self._chunked is None:
                    self._chunked = ChunkedKeywordScorer()
                query_sections = {
                    k: v for k, v in qf.jd_sections.items()
                    if k in {"skills", "experience", "projects", "education"}
                }
                if query_sections:
                    bm25_sections = self._chunked.score_sections(
                        qf.resume_sections, query_sections
                    )
            except Exception:
                bm25_sections = {}

        # Section names (detected from text, not just non-empty sections)
        resume_section_names = self._detect_sections(resume.raw_text)
        jd_section_names = self._detect_sections(jd.raw_text)

        return PairwiseFeatures(
            resume_hash=resume_hash,
            jd_hash=jd_hash,
            model_version=MODEL_VERSION,
            extractor_version=EXTRACTOR_VERSION,
            semantic_similarity=semantic_sim,
            title_similarity=title_sim,
            best_matched_title=best_title,
            keyword_overlap_required=qf.required_coverage,
            keyword_overlap_preferred=qf.preferred_coverage,
            matched_required=qf.matched_required,
            unmatched_required=qf.unmatched_required,
            matched_preferred=qf.matched_preferred,
            unmatched_preferred=qf.unmatched_preferred,
            bm25_chunk_score=bm25_chunk,
            bm25_section_scores=bm25_sections,
            resume_sections=qf.resume_sections,
            jd_sections=qf.jd_sections,
            resume_section_names=resume_section_names,
            jd_section_names=jd_section_names,
            resume_skills_normalized=qf.resume_skills_normalized,
            jd_skills_normalized=qf.jd_skills_normalized,
            skills_jaccard=qf.skills_jaccard,
        )

    def _get_bge_encoder(self):
        if self._bge_model not in _ENCODER_CACHE:
            from sentence_transformers import SentenceTransformer
            _ENCODER_CACHE[self._bge_model] = SentenceTransformer(self._bge_model)
        return _ENCODER_CACHE[self._bge_model]

    def _get_jobbert_encoder(self):
        if self._jobbert_model not in _JOBBERT_CACHE:
            from sentence_transformers import SentenceTransformer
            _JOBBERT_CACHE[self._jobbert_model] = SentenceTransformer(self._jobbert_model)
        return _JOBBERT_CACHE[self._jobbert_model]

    @staticmethod
    def _detect_sections(text: str) -> list[str]:
        if not text.strip():
            return []
        found: list[tuple[int, str]] = []
        from ats_score.quick_features import SECTION_PATTERNS
        import re
        for section_name, pattern in SECTION_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                found.append((match.start(), section_name))
        found.sort(key=lambda x: x[0])
        return [name for _, name in found]


# ---------------------------------------------------------------------------
# PairwiseFeatureCache — disk + L1 memory
# ---------------------------------------------------------------------------

class PairwiseFeatureCache:
    """Two-level cache for PairwiseFeatures: in-memory LRU (128 entries) + disk JSON.

    Cache key: sha256(f"{resume_hash}:{jd_hash}:{model_version}:{extractor_version}")
    """

    _MAX_MEMORY = 128

    def __init__(self, cache_dir: str | None = None):
        if cache_dir is None:
            cache_dir = os.path.expanduser("~/.cache/ats-score/pairwise")
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, PairwiseFeatures] = {}
        self._lock = threading.Lock()

    def _cache_key(self, resume_hash: str, jd_hash: str) -> str:
        raw = f"{resume_hash}:{jd_hash}:{MODEL_VERSION}:{EXTRACTOR_VERSION}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _disk_path(self, key: str) -> Path:
        return self._cache_dir / key[:2] / f"{key}.json"

    def _to_dict(self, features: PairwiseFeatures) -> dict:
        return {
            "resume_hash": features.resume_hash,
            "jd_hash": features.jd_hash,
            "model_version": features.model_version,
            "extractor_version": features.extractor_version,
            "semantic_similarity": features.semantic_similarity,
            "title_similarity": features.title_similarity,
            "best_matched_title": features.best_matched_title,
            "keyword_overlap_required": features.keyword_overlap_required,
            "keyword_overlap_preferred": features.keyword_overlap_preferred,
            "matched_required": features.matched_required,
            "unmatched_required": features.unmatched_required,
            "matched_preferred": features.matched_preferred,
            "unmatched_preferred": features.unmatched_preferred,
            "bm25_chunk_score": features.bm25_chunk_score,
            "bm25_section_scores": features.bm25_section_scores,
            "resume_sections": features.resume_sections,
            "jd_sections": features.jd_sections,
            "resume_section_names": features.resume_section_names,
            "jd_section_names": features.jd_section_names,
            "resume_skills_normalized": features.resume_skills_normalized,
            "jd_skills_normalized": features.jd_skills_normalized,
            "skills_jaccard": features.skills_jaccard,
        }

    def _from_dict(self, d: dict) -> PairwiseFeatures:
        return PairwiseFeatures(
            resume_hash=d.get("resume_hash", ""),
            jd_hash=d.get("jd_hash", ""),
            model_version=d.get("model_version", ""),
            extractor_version=d.get("extractor_version", ""),
            semantic_similarity=d.get("semantic_similarity", 0.0),
            title_similarity=d.get("title_similarity", 0.0),
            best_matched_title=d.get("best_matched_title", ""),
            keyword_overlap_required=d.get("keyword_overlap_required", 0.0),
            keyword_overlap_preferred=d.get("keyword_overlap_preferred", 0.0),
            matched_required=d.get("matched_required", []),
            unmatched_required=d.get("unmatched_required", []),
            matched_preferred=d.get("matched_preferred", []),
            unmatched_preferred=d.get("unmatched_preferred", []),
            bm25_chunk_score=d.get("bm25_chunk_score", 0.0),
            bm25_section_scores=d.get("bm25_section_scores", {}),
            resume_sections=d.get("resume_sections", {}),
            jd_sections=d.get("jd_sections", {}),
            resume_section_names=d.get("resume_section_names", []),
            jd_section_names=d.get("jd_section_names", []),
            resume_skills_normalized=d.get("resume_skills_normalized", []),
            jd_skills_normalized=d.get("jd_skills_normalized", []),
            skills_jaccard=d.get("skills_jaccard", 0.0),
        )

    def get_or_compute(
        self,
        resume: Resume,
        jd: JobDescription,
        extractor: FullFeatureExtractor,
    ) -> PairwiseFeatures:
        resume_hash = hashlib.sha256(resume.raw_text.encode()).hexdigest()[:32]
        jd_hash = hashlib.sha256(jd.raw_text.encode()).hexdigest()[:32]
        cache_key = self._cache_key(resume_hash, jd_hash)

        with self._lock:
            if cache_key in self._memory:
                return self._memory[cache_key]

        disk_path = self._disk_path(cache_key)
        if disk_path.exists():
            try:
                data = json.loads(disk_path.read_text())
                features = self._from_dict(data)
                with self._lock:
                    self._maybe_evict()
                    self._memory[cache_key] = features
                return features
            except (json.JSONDecodeError, KeyError):
                pass

        features = extractor.extract(resume, jd)

        with self._lock:
            self._maybe_evict()
            self._memory[cache_key] = features

        disk_path.parent.mkdir(parents=True, exist_ok=True)
        disk_path.write_text(json.dumps(self._to_dict(features), sort_keys=True))

        return features

    def _maybe_evict(self):
        while len(self._memory) >= self._MAX_MEMORY:
            self._memory.pop(next(iter(self._memory)))
