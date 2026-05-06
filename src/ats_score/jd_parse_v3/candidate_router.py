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

            # Semantic layer: check embedding similarity
            dup_matches = self._semantic_lookup(nc.surface_form)
            matched_via = "new"
            possible_dups = []
            if dup_matches:
                matched_via = "embedding_possible_dup"
                possible_dups = [(str(d[0]), round(d[1], 4)) for d in dup_matches]

            cid = uuid4()
            norm = " ".join(nc.surface_form.lower().split())
            try:
                self._db.table("skill_candidates").insert({
                    "candidate_id": str(cid),
                    "surface_forms": [nc.surface_form],
                    "normalized_form": norm,
                    "status": "candidate",
                    "possible_duplicates": [{"candidate_id": str(d[0]), "cosine": d[1]}
                                           for d in dup_matches],
                }).execute()
            except Exception:
                pass
            resolved.append(ResolvedCandidate(
                candidate_id=cid, is_newly_created=True,
                matched_via=matched_via, possible_duplicates=possible_dups))
        return resolved

    def _semantic_lookup(self, surface_form: str) -> list[tuple]:
        """Check embedding similarity against existing candidates. Returns [(candidate_id, cosine), ...]."""
        try:
            candidates_resp = (
                self._db.table("skill_candidates")
                .select("candidate_id, embedding")
                .not_.is_("embedding", "null")
                .execute()
            )
        except Exception:
            return []
        if not candidates_resp.data:
            return []
        norm_emb = self._embedder.embed([surface_form])[0]
        matches = []
        for row in candidates_resp.data:
            emb = row.get("embedding")
            if emb is None:
                continue
            sim = self._cosine(norm_emb, emb)
            if sim >= self._config.duplicate_cosine_threshold:
                matches.append((row["candidate_id"], sim))
        return sorted(matches, key=lambda x: -x[1])

    @staticmethod
    def _cosine(a, b):
        import math
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def _literal_lookup(self, surface_form: str) -> UUID | None:
        norm = " ".join(surface_form.lower().split())
        try:
            resp = (self._db.table("skill_candidates")
                    .select("candidate_id").eq("normalized_form", norm)
                    .limit(1).execute())
            if resp.data:
                return UUID(resp.data[0]["candidate_id"])
        except Exception:
            pass
        return None
