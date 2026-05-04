from __future__ import annotations

from datetime import datetime
from uuid import UUID

from ats_score.storage.models import ResumeRecord, ScoreRecord
from ats_score.platforms.base import compute_config_hash


class AtsStorage:
    """Supabase-backed storage for resumes and score results.

    Takes a supabase client (from supabase-py) via dependency injection.
    The client is expected to have:
      - table(table_name: str) -> Table
      - Table.insert(row: dict, count: str) -> ...
      - Table.upsert(row: dict, count: str) -> ...  (for upsert_resume)
      - Table.select(*cols).eq(col, val).execute() -> ...
      - Table.select(*cols).eq(col1, val1).eq(col2, val2).order(col, desc=...).limit(n).execute() -> ...
    """

    RESUME_TABLE = "jobs.ats_resumes"
    SCORE_TABLE = "jobs.ats_scores"

    def __init__(self, supabase_client):
        self._client = supabase_client

    def upsert_resume(self, resume: ResumeRecord) -> ResumeRecord:
        """Insert or update resume by resume_hash UNIQUE constraint."""
        data = resume.model_dump()
        result = self._client.table(self.RESUME_TABLE).upsert(data, count="exact").execute()
        if result.data:
            return ResumeRecord(**result.data[0])
        return resume

    def upsert_score_result(self, score: ScoreRecord) -> ScoreRecord:
        """Idempotent insert: same UNIQUE key (job_id, resume_id, platform, scorer_version, config_hash)
        returns existing row. Different version/hash inserts new row."""
        data = score.model_dump()
        try:
            result = self._client.table(self.SCORE_TABLE).insert(data, count="exact").execute()
            if result.data:
                return ScoreRecord(**result.data[0])
        except Exception:
            # Duplicate UNIQUE key -- fetch existing
            existing = (
                self._client.table(self.SCORE_TABLE)
                .select("*")
                .eq("job_id", str(score.job_id))
                .eq("resume_id", str(score.resume_id))
                .eq("platform", score.platform)
                .eq("scorer_version", score.scorer_version)
                .eq("config_hash", score.config_hash)
                .execute()
            )
            if existing.data:
                return ScoreRecord(**existing.data[0])
        return score

    def get_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]:
        result = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("job_id", str(job_id))
            .execute()
        )
        return [ScoreRecord(**row) for row in result.data]

    def get_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]:
        result = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("resume_id", str(resume_id))
            .execute()
        )
        return [ScoreRecord(**row) for row in result.data]

    def get_latest_scores_for_job(self, job_id: UUID) -> list[ScoreRecord]:
        """Get latest score per (resume_id, platform) for a job."""
        result = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("job_id", str(job_id))
            .order("created_at", desc=True)
            .execute()
        )
        return [ScoreRecord(**row) for row in result.data]

    def get_latest_scores_for_resume(self, resume_id: UUID) -> list[ScoreRecord]:
        """Get latest score per (job_id, platform) for a resume."""
        result = (
            self._client.table(self.SCORE_TABLE)
            .select("*")
            .eq("resume_id", str(resume_id))
            .order("created_at", desc=True)
            .execute()
        )
        return [ScoreRecord(**row) for row in result.data]
