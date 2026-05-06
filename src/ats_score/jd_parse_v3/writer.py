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
    table = db_client.table("jd_skills_v3")
    row_data = row.model_dump(mode="json")
    row_data["id"] = str(row_data["id"])
    row_data["job_id"] = str(row_data["job_id"])
    row_data["required_candidate_ids"] = [str(c) for c in row.required_candidate_ids]
    row_data["preferred_candidate_ids"] = [str(c) for c in row.preferred_candidate_ids]
    table.insert(row_data).execute()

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
            pass
