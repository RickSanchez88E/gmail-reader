from __future__ import annotations

import math
from typing import Protocol

from ats_score.jd_parse_v3.models import JDChunk, SkillCandidate


class Retriever(Protocol):
    def retrieve(self, chunk: JDChunk) -> list[SkillCandidate]: ...


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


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
            doc_tokens = _tokenize(
                row["preferred_label"] + " " + " ".join(row.get("alt_labels", []))
            )
            bm25_docs.append(doc_tokens)
            self._bm25_ids.append(sid)

        try:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(bm25_docs) if bm25_docs else None
        except ImportError:
            self._bm25 = None

    def retrieve(self, chunk: JDChunk) -> list[SkillCandidate]:
        if not chunk.text.strip():
            return []

        query_tokens = _tokenize(chunk.text)
        bm25_scores: dict[str, float] = {}
        if self._bm25:
            scores = self._bm25.get_scores(query_tokens)
            for i, s in enumerate(scores):
                if s > 0:
                    bm25_scores[self._bm25_ids[i]] = s

        query_embedding = self._embedder.embed([chunk.text])[0]
        semantic_scores: dict[str, float] = {}
        for sid, row in self._skills.items():
            emb = row.get("embedding")
            if emb is not None:
                if isinstance(emb, str):
                    import json as _json
                    emb = _json.loads(emb)
                semantic_scores[sid] = _cosine(query_embedding, emb)

        return self._rrf_fuse(bm25_scores, semantic_scores)

    def _rrf_fuse(self, bm25_scores: dict[str, float],
                  semantic_scores: dict[str, float]) -> list[SkillCandidate]:
        ranked: dict[str, dict] = {}

        sorted_bm25 = sorted(bm25_scores.items(), key=lambda x: -x[1])[:self._lexical_top_k]
        for rank, (sid, _) in enumerate(sorted_bm25):
            ranked[sid] = {"bm25_rank": rank, "semantic_rank": None}

        sorted_sem = sorted(semantic_scores.items(), key=lambda x: -x[1])[:self._semantic_top_k]
        for rank, (sid, _) in enumerate(sorted_sem):
            if sid not in ranked:
                ranked[sid] = {"bm25_rank": None, "semantic_rank": rank}
            else:
                ranked[sid]["semantic_rank"] = rank

        rrf_results = []
        for sid, ranks in ranked.items():
            rrf = 0.0
            if ranks["bm25_rank"] is not None:
                rrf += 1.0 / (self._rrf_k + 1 + ranks["bm25_rank"])
            if ranks["semantic_rank"] is not None:
                rrf += 1.0 / (self._rrf_k + 1 + ranks["semantic_rank"])
            rrf_results.append((sid, rrf, ranks["bm25_rank"], ranks["semantic_rank"]))

        rrf_results.sort(key=lambda x: -x[1])
        rrf_results = rrf_results[:self._final_top_k]

        out = []
        for sid, rrf, bm25_r, sem_r in rrf_results:
            row = self._skills[sid]
            out.append(SkillCandidate(
                skill_id=sid,
                preferred_label=row["preferred_label"],
                alt_labels=row.get("alt_labels", []),
                description=row.get("description", ""),
                retrieval_signals={"bm25_rank": bm25_r,
                                   "semantic_rank": sem_r,
                                   "rrf_score": round(rrf, 6)},
                similarity=round(rrf, 6),
            ))
        return out
