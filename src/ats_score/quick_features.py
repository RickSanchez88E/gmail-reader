"""CPU-only feature extraction for fast scoring during iterative refinement.

Imports ZERO ML libraries. Only re, hashlib, dataclasses, json.
Runs in ~1ms for typical resume+JD pairs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ats_score.schemas import JobDescription, Resume

# ---------------------------------------------------------------------------
# Section detection — same regex patterns as layers/section.py
# ---------------------------------------------------------------------------

SECTION_PATTERNS: dict[str, str] = {
    "summary":    r"(?im)^\s*(professional\s+summary|profile|objective)\s*:?\s*$",
    "skills":     r"(?im)^\s*(skills|technical\s+skills|core\s+competenc(?:y|ies))\s*:?\s*$",
    "experience": r"(?im)^\s*(work\s+experience|professional\s+experience|employment|experience)\s*:?\s*$",
    "projects":   r"(?im)^\s*(projects|portfolio|open\s+source)\s*:?\s*$",
    "education":  r"(?im)^\s*(education|academic|certification|certifications)\s*:?\s*$",
}

_SKILL_ABBREVIATIONS: dict[str, str] = {
    "ai": "artificial intelligence", "ml": "machine learning",
    "nlp": "natural language processing", "dl": "deep learning",
    "llm": "large language model", "ui": "user interface", "ux": "user experience",
    "api": "application programming interface", "aws": "amazon web services",
    "gcp": "google cloud platform", "db": "database", "fe": "frontend",
    "be": "backend", "cicd": "continuous integration continuous deployment",
    "js": "javascript", "ts": "typescript",
}


# ---------------------------------------------------------------------------
# QuickFeatures dataclass
# ---------------------------------------------------------------------------

@dataclass
class QuickFeatures:
    resume_hash: str
    jd_hash: str
    # Keyword overlap
    matched_required: list[str] = field(default_factory=list)
    unmatched_required: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    unmatched_preferred: list[str] = field(default_factory=list)
    required_coverage: float = 0.0
    preferred_coverage: float = 0.0
    # Normalized skills
    resume_skills_normalized: list[str] = field(default_factory=list)
    jd_skills_normalized: list[str] = field(default_factory=list)
    skills_jaccard: float = 0.0
    # Section detection
    resume_sections: dict[str, str] = field(default_factory=dict)
    jd_sections: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# QuickFeatureExtractor — zero ML imports
# ---------------------------------------------------------------------------

class QuickFeatureExtractor:
    """Extract pairwise features using only CPU string operations.

    No sentence_transformers, no bm25s, no numpy.
    """

    def extract(self, resume: Resume, jd: JobDescription) -> QuickFeatures:
        resume_hash = hashlib.sha256(resume.raw_text.encode()).hexdigest()[:32]
        jd_hash = hashlib.sha256(jd.raw_text.encode()).hexdigest()[:32]

        # Keyword overlap (case-insensitive substring match)
        matched_req, unmatched_req = self._match_keywords(jd.required_skills, resume.raw_text)
        matched_pref, unmatched_pref = self._match_keywords(jd.preferred_skills, resume.raw_text)

        req_cov = len(matched_req) / len(jd.required_skills) if jd.required_skills else 0.0
        pref_cov = len(matched_pref) / len(jd.preferred_skills) if jd.preferred_skills else 0.0

        # Normalized skills
        resume_norm = [self._normalize_skill(s) for s in resume.skills]
        jd_norm = [self._normalize_skill(s) for s in jd.required_skills + jd.preferred_skills]

        # Skills Jaccard
        skills_jaccard = self._jaccard(set(resume_norm), set(jd_norm))

        # Section detection
        resume_sections = self._split_sections(resume.raw_text)
        jd_sections = self._split_sections(jd.raw_text)

        return QuickFeatures(
            resume_hash=resume_hash,
            jd_hash=jd_hash,
            matched_required=matched_req,
            unmatched_required=unmatched_req,
            matched_preferred=matched_pref,
            unmatched_preferred=unmatched_pref,
            required_coverage=round(req_cov, 4),
            preferred_coverage=round(pref_cov, 4),
            resume_skills_normalized=resume_norm,
            jd_skills_normalized=jd_norm,
            skills_jaccard=round(skills_jaccard, 4),
            resume_sections=resume_sections,
            jd_sections=jd_sections,
        )

    @staticmethod
    def _match_keywords(keywords: list[str], text: str) -> tuple[list[str], list[str]]:
        text_lower = text.lower()
        matched = [k for k in keywords if k.lower() in text_lower]
        unmatched = [k for k in keywords if k.lower() not in text_lower]
        return matched, unmatched

    @staticmethod
    def _normalize_skill(skill: str) -> str:
        skill = skill.lower().strip().rstrip(".")
        if skill in _SKILL_ABBREVIATIONS:
            return _SKILL_ABBREVIATIONS[skill]
        words = skill.split()
        if len(words) > 1:
            expanded = []
            for w in words:
                w_clean = w.strip().rstrip(".")
                expanded.append(_SKILL_ABBREVIATIONS.get(w_clean, w_clean))
            return " ".join(expanded)
        return skill

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _split_sections(text: str) -> dict[str, str]:
        if not text.strip():
            return {}
        found: list[tuple[int, int, str]] = []
        for section_name, pattern in SECTION_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                found.append((match.start(), match.end(), section_name))
        if not found:
            return {}
        found.sort(key=lambda x: x[0])
        result: dict[str, str] = {}
        for i, (_, end, section_name) in enumerate(found):
            content_start = end
            content_end = found[i + 1][0] if i + 1 < len(found) else len(text)
            section_text = text[content_start:content_end].strip()
            if section_text:
                result[section_name] = section_text
        return result


# ---------------------------------------------------------------------------
# QuickFeatureCache — disk + L1 memory
# ---------------------------------------------------------------------------

class QuickFeatureCache:
    """Two-level cache for QuickFeatures: in-memory LRU (256 entries) + disk JSON.

    Cache key: sha256(f"{resume_hash}:{jd_hash}:quick:v1")
    """

    _VERSION = "quick:v1"
    _MAX_MEMORY = 256

    def __init__(self, cache_dir: str | None = None):
        if cache_dir is None:
            cache_dir = os.path.expanduser("~/.cache/ats-score/quick")
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, QuickFeatures] = {}
        self._lock = threading.Lock()

    def _cache_key(self, resume_hash: str, jd_hash: str) -> str:
        raw = f"{resume_hash}:{jd_hash}:{self._VERSION}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _disk_path(self, key: str) -> Path:
        return self._cache_dir / key[:2] / f"{key}.json"

    def _to_dict(self, features: QuickFeatures) -> dict:
        return {
            "resume_hash": features.resume_hash,
            "jd_hash": features.jd_hash,
            "matched_required": features.matched_required,
            "unmatched_required": features.unmatched_required,
            "matched_preferred": features.matched_preferred,
            "unmatched_preferred": features.unmatched_preferred,
            "required_coverage": features.required_coverage,
            "preferred_coverage": features.preferred_coverage,
            "resume_skills_normalized": features.resume_skills_normalized,
            "jd_skills_normalized": features.jd_skills_normalized,
            "skills_jaccard": features.skills_jaccard,
            "resume_sections": features.resume_sections,
            "jd_sections": features.jd_sections,
        }

    def _from_dict(self, d: dict) -> QuickFeatures:
        return QuickFeatures(
            resume_hash=d["resume_hash"],
            jd_hash=d["jd_hash"],
            matched_required=d.get("matched_required", []),
            unmatched_required=d.get("unmatched_required", []),
            matched_preferred=d.get("matched_preferred", []),
            unmatched_preferred=d.get("unmatched_preferred", []),
            required_coverage=d.get("required_coverage", 0.0),
            preferred_coverage=d.get("preferred_coverage", 0.0),
            resume_skills_normalized=d.get("resume_skills_normalized", []),
            jd_skills_normalized=d.get("jd_skills_normalized", []),
            skills_jaccard=d.get("skills_jaccard", 0.0),
            resume_sections=d.get("resume_sections", {}),
            jd_sections=d.get("jd_sections", {}),
        )

    def get_or_compute(
        self, resume: Resume, jd: JobDescription, extractor: QuickFeatureExtractor
    ) -> QuickFeatures:
        resume_hash = hashlib.sha256(resume.raw_text.encode()).hexdigest()[:32]
        jd_hash = hashlib.sha256(jd.raw_text.encode()).hexdigest()[:32]
        cache_key = self._cache_key(resume_hash, jd_hash)

        with self._lock:
            # L1: in-memory
            if cache_key in self._memory:
                return self._memory[cache_key]

        # L2: disk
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

        # Compute fresh
        features = extractor.extract(resume, jd)

        # Store
        with self._lock:
            self._maybe_evict()
            self._memory[cache_key] = features

        disk_path.parent.mkdir(parents=True, exist_ok=True)
        disk_path.write_text(json.dumps(self._to_dict(features), sort_keys=True))

        return features

    def _maybe_evict(self):
        while len(self._memory) >= self._MAX_MEMORY:
            self._memory.pop(next(iter(self._memory)))
