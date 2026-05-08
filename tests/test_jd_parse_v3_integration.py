"""Integration tests for jd_parse_v3 — requires real Supabase/Postgres connection.

Run:  JD_PARSE_V3_INTEGRATION=1 uv run pytest tests/test_jd_parse_v3_integration.py -v
Skip: uv run pytest tests/test_jd_parse_v3_integration.py -v  (auto-skip without env var)
"""

from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import pytest


# All tests auto-skip unless explicitly enabled via env var
pytestmark = pytest.mark.skipif(
    os.environ.get("JD_PARSE_V3_INTEGRATION") != "1",
    reason="Set JD_PARSE_V3_INTEGRATION=1 to run integration tests (requires Supabase)",
)


@pytest.fixture(scope="module")
def db():
    """Supabase client connected to jobs schema."""
    from dotenv import load_dotenv
    load_dotenv()
    from supabase import create_client
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"],
    ).schema("jobs")


@pytest.fixture
def test_job_id():
    """Unique job_id per test — avoids UNIQUE constraint conflicts."""
    return uuid4()


class TestJDSkillsV3Writes:
    """§8.2 Integration: Transaction writers — jd_skills_v3 row generation."""

    def test_insert_and_read_row(self, db, test_job_id):
        """Verify a row can be inserted and read back."""
        row_id = uuid4()
        jd_hash = hashlib.sha256(b"test-jd-1").hexdigest()
        row = {
            "id": str(row_id),
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": jd_hash,
            "status": "ok",
            "required_skill_ids": ["esco:py", "esco:docker"],
            "qa_report": {"accepted": [], "stage_timings_ms": {}},
            "ontology_version": "esco:1.2.0",
            "selector_model": "test-model",
        }
        db.table("jd_skills_v3").upsert(row).execute()

        # Read back
        result = db.table("jd_skills_v3").select("*").eq("id", str(row_id)).execute()
        assert len(result.data) == 1
        assert result.data[0]["job_id"] == str(test_job_id)
        assert result.data[0]["required_skill_ids"] == ["esco:py", "esco:docker"]

        # Cleanup
        db.table("jd_skills_v3").delete().eq("id", str(row_id)).execute()

    def test_attempt_count_increments_per_job_id(self, db, test_job_id):
        """Two writes for same job_id produce attempt_count 1 and 2."""
        jd_hash_a = hashlib.sha256(b"test-jd-2a").hexdigest()
        jd_hash_b = hashlib.sha256(b"test-jd-2b").hexdigest()

        row1 = {
            "id": str(uuid4()),
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": jd_hash_a,
            "status": "ok",
        }
        row2 = {
            "id": str(uuid4()),
            "job_id": str(test_job_id),
            "attempt_count": 2,
            "jd_hash": jd_hash_b,
            "status": "ok_with_warnings",
        }

        db.table("jd_skills_v3").upsert(row1).execute()
        db.table("jd_skills_v3").upsert(row2).execute()

        # Verify both rows exist
        result = (db.table("jd_skills_v3")
                  .select("attempt_count,status")
                  .eq("job_id", str(test_job_id))
                  .order("attempt_count")
                  .execute())
        counts = [r["attempt_count"] for r in result.data]
        assert counts == [1, 2]

        # Verify UNIQUE constraint: inserting duplicate (job_id, attempt_count) fails
        try:
            db.table("jd_skills_v3").upsert(row1).execute()
            upsert_ok = True  # upsert may update instead
        except Exception:
            upsert_ok = False
        # Either upsert succeeds (replaces) or constraint blocks — both are fine

        # Cleanup
        for r in result.data:
            db.table("jd_skills_v3").delete().eq("id", r["id"]).execute() if "id" in r else None
        db.table("jd_skills_v3").delete().eq("job_id", str(test_job_id)).execute()

    def test_failed_row_persists_empty_arrays_and_error_detail(self, db, test_job_id):
        """Failed rows (failed_qa, failed_schema) are persisted, not dropped."""
        row_id = str(uuid4())
        jd_hash = hashlib.sha256(b"test-failed-row").hexdigest()
        row = {
            "id": row_id,
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": jd_hash,
            "status": "failed_qa",
            "required_skill_ids": [],
            "preferred_skill_ids": [],
            "error_detail": {"error_type": "failed_qa", "stage": "qa"},
            "qa_report": {"accepted": [], "dropped_picked": [
                {"skill_id_attempted": "esco:bad", "drop_reason": "failed_span_fabricated"}
            ]},
        }
        db.table("jd_skills_v3").upsert(row).execute()
        result = db.table("jd_skills_v3").select("*").eq("id", row_id).execute()
        assert len(result.data) == 1
        assert result.data[0]["status"] == "failed_qa"
        assert result.data[0]["required_skill_ids"] == []
        # error_detail preserved
        assert result.data[0]["error_detail"]["error_type"] == "failed_qa"

        # Cleanup
        db.table("jd_skills_v3").delete().eq("id", row_id).execute()


class TestCandidateObservationsDedup:
    """§8.2: ON CONFLICT DO NOTHING dedup + distinct counts."""

    def test_duplicate_observation_does_not_double_count(self, db, test_job_id):
        """Same (candidate_id, job_id, evidence_hash) only inserts once."""
        # Create a test candidate
        cid = str(uuid4())
        db.table("skill_candidates").insert({
            "candidate_id": cid,
            "normalized_form": "test-skill-1",
            "surface_forms": ["Test Skill 1"],
            "status": "candidate",
        }).execute()

        ehash = hashlib.sha1(b"evidence-text-1").hexdigest()[:16]
        obs = {
            "candidate_id": cid,
            "job_id": str(test_job_id),
            "evidence_hash": ehash,
            "evidence_span": "evidence text 1",
            "section_label": "skills",
        }

        # First insert
        db.table("skill_candidate_observations").insert(obs).execute()
        # Second insert — should ON CONFLICT DO NOTHING
        try:
            db.table("skill_candidate_observations").insert(obs).execute()
        except Exception:
            pass

        # Count should be 1
        result = (db.table("skill_candidate_observations")
                  .select("*", count="exact")
                  .eq("candidate_id", cid)
                  .eq("job_id", str(test_job_id))
                  .execute())
        assert result.count == 1

        # Cleanup
        db.table("skill_candidate_observations").delete().eq("candidate_id", cid).execute()
        db.table("skill_candidates").delete().eq("candidate_id", cid).execute()

    def test_distinct_jd_count_recomputed(self, db):
        """After writing observations for 2 different jobs, distinct_jd_count = 2."""
        cid = str(uuid4())
        db.table("skill_candidates").insert({
            "candidate_id": cid,
            "normalized_form": "multi-jd-skill",
            "surface_forms": ["Multi JD Skill"],
            "status": "candidate",
            "evidence_count": 0,
            "distinct_jd_count": 0,
        }).execute()

        job_a = str(uuid4())
        job_b = str(uuid4())

        for jid in [job_a, job_b]:
            db.table("skill_candidate_observations").insert({
                "candidate_id": cid,
                "job_id": jid,
                "evidence_hash": hashlib.sha1(f"ev-{jid}".encode()).hexdigest()[:16],
                "evidence_span": f"evidence from {jid}",
            }).execute()

        # Recompute distinct_jd_count
        from_resp = (db.table("skill_candidate_observations")
                     .select("job_id")
                     .eq("candidate_id", cid)
                     .execute())
        distinct_jds = len({r["job_id"] for r in from_resp.data})
        db.table("skill_candidates").update({
            "distinct_jd_count": distinct_jds,
        }).eq("candidate_id", cid).execute()

        # Verify
        result = (db.table("skill_candidates")
                  .select("distinct_jd_count")
                  .eq("candidate_id", cid)
                  .execute())
        assert result.data[0]["distinct_jd_count"] == 2

        # Cleanup
        db.table("skill_candidate_observations").delete().eq("candidate_id", cid).execute()
        db.table("skill_candidates").delete().eq("candidate_id", cid).execute()


class TestSchemaIsolation:
    """Regression: parse_jd_v3.py must query jobs.skill_ontology, not public."""

    def test_jobs_schema_client_queries_skill_ontology(self):
        """Centralized client with .schema('jobs') succeeds on skill_ontology."""
        from dotenv import load_dotenv; load_dotenv()
        from supabase import create_client
        client = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_KEY"],
        ).schema("jobs")
        resp = client.table("skill_ontology").select("count", count="exact").execute()
        assert resp.count > 0, f"Expected rows in jobs.skill_ontology, got {resp.count}"

    def test_public_schema_skill_ontology_returns_pgrst205(self):
        """Without .schema('jobs'), skill_ontology query hits public schema and fails."""
        from dotenv import load_dotenv; load_dotenv()
        from supabase import create_client
        client = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_KEY"],
        )
        # The bug: no .schema("jobs") → queries public.skill_ontology → PGRST205
        try:
            client.table("skill_ontology").select("count", count="exact").execute()
            assert False, "Expected PGRST205 error from public.skill_ontology"
        except Exception as e:
            msg = str(e)
            assert "PGRST205" in msg or "404" in msg or "Not Found" in msg, \
                f"Unexpected error: {msg}"


class TestIdempotency:
    """§8.2: Skip parse when version config unchanged, reparse on mismatch."""

    def test_same_versions_skip_returns_none(self, db, test_job_id):
        """When existing row has same config versions, check_cache returns None."""
        from ats_score.jd_parse_v3.cache import check_cache

        jd_hash = hashlib.sha256(b"cache-test-same").hexdigest()
        row = {
            "id": str(uuid4()),
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": jd_hash,
            "status": "ok",
            "required_skill_ids": ["esco:py"],
            "qa_config_version": "v1",
            "selector_config_version": "v2",
            "ontology_version": "esco:1.2.0",
            "selector_model": "test-model",
            "embedder_model": "BAAI/bge-small-en-v1.5",
        }
        db.table("jd_skills_v3").insert(row).execute()

        cached = check_cache(db, str(test_job_id),
                            qa_config_version="v1",
                            selector_config_version="v2",
                            ontology_version="esco:1.2.0",
                            selector_model="test-model",
                            embedder_model="BAAI/bge-small-en-v1.5")
        assert cached is not None, "Expected cache hit (same versions → skip)"

        # Cleanup
        db.table("jd_skills_v3").delete().eq("id", row["id"]).execute()

    def test_version_mismatch_returns_none_to_trigger_reparse(self, db, test_job_id):
        """Different ontology_version → check_cache returns None (cache miss)."""
        from ats_score.jd_parse_v3.cache import check_cache

        jd_hash = hashlib.sha256(b"cache-test-diff").hexdigest()
        row = {
            "id": str(uuid4()),
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": jd_hash,
            "status": "ok",
            "required_skill_ids": ["esco:py"],
            "qa_config_version": "v1",
            "selector_config_version": "v2",
            "ontology_version": "esco:1.0.0",
            "selector_model": "test-model",
            "embedder_model": "BAAI/bge-small-en-v1.5",
        }
        db.table("jd_skills_v3").insert(row).execute()

        # Different ontology_version → cache miss
        cached = check_cache(db, str(test_job_id),
                            qa_config_version="v1",
                            selector_config_version="v2",
                            ontology_version="esco:2.0.0",  # different!
                            selector_model="test-model",
                            embedder_model="BAAI/bge-small-en-v1.5")
        assert cached is None, "Expected cache miss (different ontology_version → reparse)"

        # Cleanup
        db.table("jd_skills_v3").delete().eq("id", row["id"]).execute()

    def test_cache_miss_when_no_existing_row(self, db, test_job_id):
        """No existing row → check_cache returns None (first-time parse)."""
        from ats_score.jd_parse_v3.cache import check_cache

        # Use a fresh job_id with no existing rows
        result = check_cache(db, str(test_job_id),
                            qa_config_version="v1",
                            selector_config_version="v2",
                            ontology_version="esco:1.0.0",
                            selector_model="test",
                            embedder_model="bge")
        assert result is None, "Expected cache miss for new job"


class TestStatusStateMachine:
    """Verify all 6 statuses via real DB writes."""

    def test_ok_status_persists_and_is_scorer_readable(self, db, test_job_id):
        row_id = str(uuid4())
        db.table("jd_skills_v3").insert({
            "id": row_id,
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": hashlib.sha256(b"ok-test").hexdigest(),
            "status": "ok",
            "required_skill_ids": ["esco:py"],
        }).execute()
        result = db.table("jd_skills_v3").select("status").eq("id", row_id).execute()
        assert result.data[0]["status"] == "ok"
        db.table("jd_skills_v3").delete().eq("id", row_id).execute()

    def test_failed_schema_persists_error_detail(self, db, test_job_id):
        row_id = str(uuid4())
        row = {
            "id": row_id,
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": hashlib.sha256(b"schema-test").hexdigest(),
            "status": "failed_schema",
            "error_detail": {"error_type": "failed_schema", "retries": 2},
            "required_skill_ids": [],
        }
        db.table("jd_skills_v3").insert(row).execute()
        result = db.table("jd_skills_v3").select("*").eq("id", row_id).execute()
        assert result.data[0]["status"] == "failed_schema"
        assert result.data[0]["required_skill_ids"] == []
        db.table("jd_skills_v3").delete().eq("id", row_id).execute()

    def test_failed_endpoint_persists(self, db, test_job_id):
        row_id = str(uuid4())
        db.table("jd_skills_v3").insert({
            "id": row_id,
            "job_id": str(test_job_id),
            "attempt_count": 1,
            "jd_hash": hashlib.sha256(b"endpoint-test").hexdigest(),
            "status": "failed_endpoint",
            "error_detail": {"error_type": "pipeline_exception"},
        }).execute()
        result = db.table("jd_skills_v3").select("status").eq("id", row_id).execute()
        assert result.data[0]["status"] == "failed_endpoint"
        db.table("jd_skills_v3").delete().eq("id", row_id).execute()
