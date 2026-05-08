"""Centralized Supabase client creation and cache check for JD Parse v3.

Force schema("jobs") so ontology and table queries always target the jobs schema.
"""
from __future__ import annotations

import os
from typing import Any


def create_jd_parse_client():
    """Return a Supabase client scoped to the jobs schema."""
    from supabase import create_client
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"],
    ).schema("jobs")


def check_cache(
    db: Any,
    job_id: str,
    *,
    qa_config_version: str,
    selector_config_version: str,
    ontology_version: str,
    selector_model: str,
    embedder_model: str,
) -> dict | None:
    """Check if we have a cached parse result with matching config versions.

    Returns the cached row (dict) if all version fingerprints match,
    or None if we need to reparse.
    """
    resp = (
        db.table("jd_skills_v3")
        .select("*")
        .eq("job_id", job_id)
        .order("attempt_count", desc=True)
        .limit(1)
        .execute()
    )
    if not resp.data:
        return None

    row = resp.data[0]
    if (
        row.get("qa_config_version") == qa_config_version
        and row.get("selector_config_version") == selector_config_version
        and row.get("ontology_version") == ontology_version
        and row.get("selector_model") == selector_model
        and row.get("embedder_model") == embedder_model
    ):
        return row

    return None


def next_attempt_count(db: Any, job_id: str) -> int:
    """Return the next attempt_count for a job (1 if no rows exist)."""
    resp = (
        db.table("jd_skills_v3")
        .select("attempt_count")
        .eq("job_id", job_id)
        .order("attempt_count", desc=True)
        .limit(1)
        .execute()
    )
    if not resp.data:
        return 1
    return resp.data[0]["attempt_count"] + 1
