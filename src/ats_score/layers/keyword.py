from __future__ import annotations

import math
import re

import bm25s

from ats_score.schemas import LayerScore


class KeywordLayer:
    """Layer 1: BM25S keyword matching — Taleo-style exact keyword scoring."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def _tokenize(self, texts: list[str]) -> list[list[str]]:
        return [self._split(text) for text in texts]

    @staticmethod
    def _split(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z#.+\-]+", text.lower())

    def _extract_keywords(self, text: str) -> set[str]:
        return set(self._split(text))

    def score(self, resume_text: str, jd_text: str) -> LayerScore:
        tokens = self._tokenize([resume_text])
        if not tokens[0]:
            return LayerScore(score=0.0, details={"error": "empty_resume"})

        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        retriever.index(tokens)

        jd_tokens = self._tokenize([jd_text])
        _results, raw_scores = retriever.retrieve(jd_tokens, k=1)
        raw = float(raw_scores[0, 0])

        jd_keywords = self._extract_keywords(jd_text)
        resume_keywords = self._extract_keywords(resume_text)
        matched = jd_keywords & resume_keywords
        missing = jd_keywords - resume_keywords

        return LayerScore(
            score=round(self._normalize(raw), 4),
            details={
                "raw_bm25": round(raw, 4),
                "matched_keywords": sorted(matched),
                "missing_keywords": sorted(missing),
                "matched_count": len(matched),
                "jd_keyword_count": len(jd_keywords),
            },
        )

    def score_batch(self, resume_texts: list[str], jd_text: str) -> list[LayerScore]:
        resume_tokens = self._tokenize(resume_texts)
        jd_tokens = self._tokenize([jd_text])

        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        retriever.index(resume_tokens)

        k = min(len(resume_texts), 5)
        results, raw_scores = retriever.retrieve(jd_tokens, k=k)

        jd_keywords = self._extract_keywords(jd_text)
        scores: list[LayerScore] = []
        for i in range(raw_scores.shape[1]):
            raw = float(raw_scores[0, i])
            doc_idx = results[0, i]
            resume_keywords = self._extract_keywords(resume_texts[doc_idx])
            matched = jd_keywords & resume_keywords
            missing = jd_keywords - resume_keywords

            scores.append(
                LayerScore(
                    score=round(self._normalize(raw), 4),
                    details={
                        "raw_bm25": round(raw, 4),
                        "resume_index": int(doc_idx),
                        "matched_keywords": sorted(matched),
                        "missing_keywords": sorted(missing),
                        "matched_count": len(matched),
                        "jd_keyword_count": len(jd_keywords),
                    },
                )
            )
        return scores

    @staticmethod
    def _normalize(raw: float) -> float:
        if raw <= 0:
            return 0.0
        # Exponential saturation: maps [0, ~10] → [0, ~1]
        return round(1.0 - math.exp(-raw), 4)


class ChunkedKeywordScorer:
    """Lightweight wrapper over KeywordLayer for chunked and section-scoped BM25 scoring.

    Used by TaleoScorer (chunk mode) and GreenhouseScorer (section mode).
    Does NOT modify KeywordLayer.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self._layer = KeywordLayer(k1=k1, b=b)

    def score_chunks(self, chunks: list[str], query_text: str) -> float:
        """Score a list of text chunks against a query. Returns max chunk BM25 score."""
        chunks = [c for c in chunks if c.strip()]
        if not chunks:
            return 0.0

        def tokenize(text: str) -> list[str]:
            return re.findall(r"[a-zA-Z#.+\-]+", text.lower())

        chunk_tokens = [tokenize(c) for c in chunks]
        query_tokens = [tokenize(query_text)]

        retriever = bm25s.BM25(k1=self._layer.k1, b=self._layer.b)
        retriever.index(chunk_tokens)

        k = min(len(chunks), max(1, len(chunks)))
        _results, raw_scores = retriever.retrieve(query_tokens, k=k)

        def normalize(raw: float) -> float:
            if raw <= 0:
                return 0.0
            return round(1.0 - math.exp(-raw), 4)

        return max(normalize(float(s)) for s in raw_scores[0])

    def score_sections(
        self,
        sections: dict[str, str],
        query_sections: dict[str, str],
    ) -> dict[str, float]:
        """Score each section of a resume against the corresponding JD section."""
        scores: dict[str, float] = {}
        for section_name, query_text in query_sections.items():
            resume_section = sections.get(section_name, "")
            if resume_section.strip() and query_text.strip():
                layer_score = self._layer.score(resume_section, query_text)
                scores[section_name] = layer_score.score
            else:
                scores[section_name] = 0.0
        return scores
