"""Tests for parse_jd_structured.py batch script v2 wiring."""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest


class TestParserVersionDefaults:
    """Batch script defaults to parser_version=2 and schema_version=1."""

    def test_defaults_to_parser_version_2(self, monkeypatch):
        """When JD_PARSE_PARSER_VERSION is unset, PARSER_VERSION defaults to '2'."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.delenv("JD_PARSE_PARSER_VERSION", raising=False)

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.PARSER_VERSION == "2"

    def test_respects_parser_version_env(self, monkeypatch):
        """When JD_PARSE_PARSER_VERSION is set, PARSER_VERSION uses it."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.setenv("JD_PARSE_PARSER_VERSION", "1")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.PARSER_VERSION == "1"

    def test_defaults_to_schema_version_1(self, monkeypatch):
        """When JD_PARSE_SCHEMA_VERSION is unset, SCHEMA_VERSION defaults to '1'."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.delenv("JD_PARSE_SCHEMA_VERSION", raising=False)

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.SCHEMA_VERSION == "1"

    def test_respects_schema_version_env(self, monkeypatch):
        """When JD_PARSE_SCHEMA_VERSION is set, SCHEMA_VERSION uses it."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.setenv("JD_PARSE_SCHEMA_VERSION", "2")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.SCHEMA_VERSION == "2"


class TestCacheKeyIsolation:
    """Cache key must include parser_version so v1 rows do not block v2."""

    def test_cache_key_includes_parser_version(self, monkeypatch):
        """fetch_existing_cache builds keys as (job_id, jd_hash, schema_version, parser_version)."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        # Build a fake response
        fake_resp = MagicMock()
        fake_resp.data = [
            {
                "job_id": "job-1",
                "jd_hash": "abc123",
                "schema_version": "1",
                "parser_version": "1",
                "id": "id-1",
            },
        ]
        mock_client = MagicMock()
        mock_client.table.return_value.select.return_value.execute.return_value = fake_resp

        cache = pjs.fetch_existing_cache(mock_client)

        # Key must be a 4-tuple including parser_version
        key = ("job-1", "abc123", "1", "1")
        assert key in cache

    def test_v1_cache_does_not_block_v2(self, monkeypatch):
        """A v1 cached row should NOT match a v2 cache key."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        fake_resp = MagicMock()
        fake_resp.data = [
            {
                "job_id": "job-1",
                "jd_hash": "abc123",
                "schema_version": "1",
                "parser_version": "1",
                "id": "id-1",
            },
        ]
        mock_client = MagicMock()
        mock_client.table.return_value.select.return_value.execute.return_value = fake_resp

        cache = pjs.fetch_existing_cache(mock_client)

        # v2 key should NOT be in cache even though v1 key is
        v2_key = ("job-1", "abc123", "1", "2")
        assert v2_key not in cache


class TestBatchParseParameter:
    """batch_parse receives parser_version from the batch script."""

    def test_batch_parse_receives_parser_version(self, monkeypatch):
        """main() passes parser_version=PARSER_VERSION to batch_parse."""
        from uuid import uuid4

        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.setenv("JD_PARSE_PARSER_VERSION", "2")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        job_id = str(uuid4())

        # Patch Supabase client
        mock_jobs = MagicMock()
        mock_target = MagicMock()

        fake_jobs_resp = MagicMock()
        fake_jobs_resp.data = [
            {
                "id": job_id,
                "job_title": "Dev",
                "job_description": "Strong Python experience required." * 5,
            },
        ]
        mock_jobs.table.return_value.select.return_value.not_.is_.return_value.order.return_value.execute.return_value = fake_jobs_resp

        fake_cache_resp = MagicMock()
        fake_cache_resp.data = []
        mock_target.table.return_value.select.return_value.execute.return_value = fake_cache_resp

        # Patch create_client
        mock_supabase = MagicMock()
        mock_supabase.schema.side_effect = lambda name: mock_jobs if name == "jobs" else mock_target

        with patch("scripts.parse_jd_structured.create_client", return_value=mock_supabase):
            with patch.object(pjs, "batch_parse") as mock_batch:
                mock_batch.return_value = []
                pjs.main()

                # Verify batch_parse was called with parser_version
                assert mock_batch.called
                call_kwargs = mock_batch.call_args.kwargs
                assert call_kwargs.get("parser_version") == "2"


class TestUpsertParsed:
    """upsert_parsed must use upsert, not insert, to survive unique conflicts."""

    def test_uses_upsert_not_insert(self, monkeypatch):
        """upsert_parsed calls .upsert() with the correct on_conflict clause."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        from uuid import uuid4
        from ats_score.jd_parse import JDStructured

        result = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            required_skills=["python"],
            jd_raw="test",
            jd_hash="abc123",
            status="ok",
        )

        mock_client = MagicMock()
        mock_table = MagicMock()
        mock_client.table.return_value = mock_table

        pjs.upsert_parsed(mock_client, result)

        # Must call upsert, not insert
        assert mock_table.upsert.called
        # Must specify on_conflict with the composite key columns
        call_kwargs = mock_table.upsert.call_args.kwargs
        assert "on_conflict" in call_kwargs
        conflict_cols = call_kwargs["on_conflict"]
        assert "job_id" in conflict_cols
        assert "jd_hash" in conflict_cols
        assert "schema_version" in conflict_cols
        assert "parser_version" in conflict_cols


class TestNormalizeDedupStrengthen:
    """normalize_requirement_to_skills should not keep near-duplicates."""

    def test_dedup_does_not_return_python_programming(self):
        """Near-duplicates like 'Python' and 'Python programming' should collapse."""
        from ats_score.jd_parse import normalize_requirement_to_skills

        result = normalize_requirement_to_skills(["Python", "Python programming", "python"])
        assert "python programming" not in result
        # "python" should appear exactly once (the canonical form)
        assert result.count("python") == 1

    def test_dedup_collapses_case_variants(self):
        """Case variants should collapse to one entry."""
        from ats_score.jd_parse import normalize_requirement_to_skills

        result = normalize_requirement_to_skills(["Python", "python", "PYTHON"])
        assert result.count("python") == 1


class TestJDParserLimit:
    """JD_PARSE_LIMIT env var limits the number of JDs sent to batch_parse."""

    def test_limit_applied_after_cache(self, monkeypatch):
        """When JD_PARSE_LIMIT=20, only 20 uncached JDs are parsed."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.setenv("JD_PARSE_LIMIT", "20")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.JD_PARSE_LIMIT == 20

    def test_limit_default_is_zero(self, monkeypatch):
        """When JD_PARSE_LIMIT is unset, it defaults to 0 (unlimited)."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.delenv("JD_PARSE_LIMIT", raising=False)

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        assert pjs.JD_PARSE_LIMIT == 0

    def test_limit_caps_to_parse_list(self, monkeypatch):
        """to_parse list is sliced to JD_PARSE_LIMIT when limit > 0."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.setenv("JD_PARSE_LIMIT", "2")

        import scripts.parse_jd_structured as pjs

        importlib.reload(pjs)

        # Simulate 5 uncached jobs
        mock_jobs = MagicMock()
        mock_target = MagicMock()

        fake_jobs_resp = MagicMock()
        fake_jobs_resp.data = [
            {
                "id": str(uuid4()),
                "job_title": f"Dev {i}",
                "job_description": f"Python developer role {i}. " * 10,
            }
            for i in range(5)
        ]
        mock_jobs.table.return_value.select.return_value.not_.is_.return_value.order.return_value.execute.return_value = fake_jobs_resp

        fake_cache_resp = MagicMock()
        fake_cache_resp.data = []  # no cache
        mock_target.table.return_value.select.return_value.execute.return_value = fake_cache_resp

        mock_supabase = MagicMock()
        mock_supabase.schema.side_effect = lambda name: mock_jobs if name == "jobs" else mock_target

        with patch("scripts.parse_jd_structured.create_client", return_value=mock_supabase):
            with patch.object(pjs, "batch_parse") as mock_batch:
                mock_batch.return_value = []
                pjs.main()

                # batch_parse should have been called with only 2 jobs (the limit)
                call_args = mock_batch.call_args
                jobs_arg = call_args[0][0] if call_args[0] else call_args.kwargs.get("jobs", [])
                assert len(jobs_arg) == 2
