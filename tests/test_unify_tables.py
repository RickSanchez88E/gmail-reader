"""Tests for unifying ATS tables under jobs schema.

Default target should be jobs.jd_structured, not public.ats_jd_structured.
"""

import importlib


class TestParserDefaults:
    def test_parser_defaults_to_jobs_schema(self, monkeypatch):
        """Default target schema/table is jobs.jd_structured."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://test:8091")
        monkeypatch.delenv("JD_PARSE_SCHEMA", raising=False)
        monkeypatch.delenv("JD_PARSE_TABLE", raising=False)

        import scripts.parse_jd_structured as pjs  # noqa: F811

        importlib.reload(pjs)

        assert pjs.TARGET_SCHEMA == "jobs"
        assert pjs.TARGET_TABLE == "jd_structured"


class TestBatchScoreDefaults:
    def test_batch_score_defaults_to_jobs_schema(self, monkeypatch):
        """batch_score.py defaults to jobs.jd_structured source."""
        monkeypatch.setenv("SUPABASE_URL", "http://test")
        monkeypatch.setenv("SUPABASE_KEY", "test-key")
        monkeypatch.delenv("JD_PARSE_SCHEMA", raising=False)
        monkeypatch.delenv("JD_PARSE_TABLE", raising=False)

        import scripts.batch_score as bs

        importlib.reload(bs)

        assert bs.JD_PARSE_SCHEMA == "jobs"
        assert bs.JD_PARSE_TABLE == "jd_structured"
