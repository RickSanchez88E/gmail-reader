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
                    matched_via="literal"))
                continue
            cid = uuid4()
            norm = " ".join(nc.surface_form.lower().split())
            try:
                self._db.table("skill_candidates").insert({
                    "candidate_id": str(cid),
                    "surface_forms": [nc.surface_form],
                    "normalized_form": norm,
                    "status": "candidate",
                }).execute()
            except Exception:
                pass
            resolved.append(ResolvedCandidate(
                candidate_id=cid, is_newly_created=True, matched_via="new"))
        return resolved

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
