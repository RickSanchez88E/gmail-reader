"""Transitional scorer: reads jd_skills_v3 ESCO IDs, matches against profile strings via altLabel lookup."""
from __future__ import annotations


def score_v2(jd_skills_v3_row, profile_text: str, ontology: dict) -> dict:
    """Expand ESCO skill IDs to altLabels, substring-match against profile."""
    matches = []
    for sid in jd_skills_v3_row.get("required_skill_ids", []):
        row = ontology.get(sid, {})
        labels = [row.get("preferred_label", "")] + list(row.get("alt_labels", []))
        for label in labels:
            if label and label.lower() in profile_text.lower():
                matches.append({"skill_id": sid, "label": label, "kind": "required"})
                break
    # Also check approved candidates
    for cid in jd_skills_v3_row.get("required_candidate_ids", []):
        matches.append({"candidate_id": cid, "kind": "candidate_required"})
    return {"matched_skills": matches, "match_count": len(matches)}
