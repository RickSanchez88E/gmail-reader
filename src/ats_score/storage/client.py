from __future__ import annotations

from uuid import UUID

from ats_score.storage.models import ResumeRecord, ScoreRecord


class AtsStorage:
    """Supabase-backed storage for resumes and score results.

    Takes a supabase client (from supabase-py) with schema configured.
    Tables: {schema}.ats_resumes, {schema}.ats_scores
    """

    RESUME_TABLE = "ats_resumes"
    SCORE_TABLE = "ats_scores"

    def __init__(self, supabase_client, schema: str = "public"):
        if schema:
            self._client = supabase_client.schema(schema)
        else:
            self._client = supabase_client

    def upsert_resume(self, resume: ResumeRecord) -> ResumeRecord:
        data = resume.model_dump(mode="json")
        # Check if hash already exists (PostgREST upsert would UPDATE, failing FK)
        existing = (
            self._client.table(self.RESUME_TABLE)
            .select("*")
            .eq("resume_hash", resume.resume_hash)
            .limit(1)
            .execute()
        )
        if existing.data:
            return ResumeRecord(**existing.data[0])

        result = self._client.table(self.RESUME_TABLE).insert(data).execute()
        if result.data:
            return ResumeRecord(**result.data[0])
        return resume

    def upsert_score_result(self, score: ScoreRecord) -> ScoreRecord:
        """Idempotent insert under UNIQUE (job_id, resume_id, platform, scorer_version, config_hash).
        Inserts new row or returns existing without modification."""
        data = score.model_dump(mode="json")
        result = (
            self._client.table(self.SCORE_TABLE)
            .upsert(
                data,
                on_conflict="job_id,resume_id,platform,scorer_version,config_hash",
                ignore_duplicates=True,
            )
            .execute()
        )
        if result.data:
            return ScoreRecord(**result.data[0])
        return score

    def get_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]:
        rows = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("job_id", str(job_id))
            .execute()
        ).data
        return [ScoreRecord(**r) for r in rows]

    def get_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]:
        rows = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("resume_id", str(resume_id))
            .execute()
        ).data
        return [ScoreRecord(**r) for r in rows]

    def get_latest_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]:
        rows = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("job_id", str(job_id))
            .order("created_at", desc=True)
            .execute()
        ).data
        return [ScoreRecord(**r) for r in rows]

    def get_latest_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]:
        rows = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("resume_id", str(resume_id))
            .order("created_at", desc=True)
            .execute()
        ).data
        return [ScoreRecord(**r) for r in rows]
