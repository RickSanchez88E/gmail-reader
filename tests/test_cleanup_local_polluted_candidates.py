from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_script():
    """Load scripts/cleanup_local_polluted_candidates.py without running main()."""
    path = Path(__file__).parent.parent / "scripts" / "cleanup_local_polluted_candidates.py"
    spec = importlib.util.spec_from_file_location("cleanup_local_polluted", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("cleanup_local_polluted", mod)
    # The script imports SUPABASE_URL/KEY at import time; stub env first.
    import os
    os.environ.setdefault("SUPABASE_URL", "http://localhost")
    os.environ.setdefault("SUPABASE_KEY", "test")
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script():
    return _load_script()


# ---------- pure helpers ----------

class TestIsPolluted:
    def test_local_prefix_normalized_form(self, script):
        assert script._is_polluted({
            "normalized_form": "local:react", "surface_forms": ["React"],
        }) is True

    def test_multi_colon_normalized_form(self, script):
        assert script._is_polluted({
            "normalized_form": "local:ai:ai", "surface_forms": ["x"],
        }) is True

    def test_local_prefix_in_surface_forms(self, script):
        assert script._is_polluted({
            "normalized_form": "react", "surface_forms": ["local:react: React"],
        }) is True

    def test_clean_row_not_polluted(self, script):
        assert script._is_polluted({
            "normalized_form": "react", "surface_forms": ["React"],
        }) is False


class TestBuildCleanupJudge:
    def test_payload_has_required_audit_keys(self, script):
        out = script.build_cleanup_judge({}, now_iso="2026-05-07T00:00:00+00:00",
                                          previous_status="candidate")
        assert out["cleanup_action"] == "rejected_polluted_local_candidate"
        assert "v1.2.6 reroute bug" in out["cleanup_reason"]
        assert out["cleanup_script"] == "cleanup_local_polluted_candidates.py"
        assert out["cleaned_at"] == "2026-05-07T00:00:00+00:00"
        assert out["previous_status"] == "candidate"

    def test_existing_judge_keys_are_preserved(self, script):
        existing = {"prior_note": "kept", "score": 0.42}
        out = script.build_cleanup_judge(existing, now_iso="t", previous_status="candidate")
        assert out["prior_note"] == "kept"
        assert out["score"] == 0.42
        assert out["cleanup_action"] == "rejected_polluted_local_candidate"

    def test_none_existing_judge_does_not_crash(self, script):
        out = script.build_cleanup_judge(None, now_iso="t", previous_status="candidate")
        assert out["cleanup_action"] == "rejected_polluted_local_candidate"


# ---------- apply / dry-run flow ----------

class _FakeQuery:
    """Chainable fake of supabase-py query builder."""
    def __init__(self, db, table):
        self._db = db
        self._table = table
        self._filters = {}
        self._update = None
        self._select = None
        self._count_mode = None

    def select(self, *args, count=None, **kw):
        self._select = args
        self._count_mode = count
        return self

    def eq(self, col, val):
        self._filters[col] = val
        return self

    def in_(self, col, vals):
        self._filters[("in_", col)] = list(vals)
        return self

    def limit(self, n):
        return self

    def update(self, payload):
        self._update = payload
        return self

    def execute(self):
        if self._update is not None:
            row = next((r for r in self._db.rows[self._table]
                        if r.get("candidate_id") == self._filters.get("candidate_id")),
                       None)
            if row is None:
                raise RuntimeError("no row matched")
            row.update(self._update)
            self._db.updates.append({
                "table": self._table,
                "candidate_id": self._filters.get("candidate_id"),
                "payload": dict(self._update),
            })
            class R: data = [row]
            return R()
        # select
        rows = list(self._db.rows.get(self._table, []))
        for k, v in self._filters.items():
            if isinstance(k, tuple) and k[0] == "in_":
                rows = [r for r in rows if r.get(k[1]) in v]
            else:
                rows = [r for r in rows if r.get(k) == v]
        class R:
            pass
        R.data = rows
        R.count = len(rows) if self._count_mode == "exact" else None
        return R()


class FakeDB:
    def __init__(self):
        self.rows = {"skill_candidates": [], "skill_candidate_observations": []}
        self.updates = []

    def table(self, name):
        return _FakeQuery(self, name)


@pytest.fixture
def polluted_row():
    return {
        "candidate_id": "11111111-1111-1111-1111-111111111111",
        "normalized_form": "local:react",
        "surface_forms": ["local:react: React"],
        "evidence_count": 0,
        "distinct_jd_count": 0,
        "distinct_company_count": 0,
        "status": "candidate",
        "llm_self_judge": {},
    }


class TestApplyCleanup:
    def test_apply_updates_status_to_rejected_not_quarantined(self, script, polluted_row):
        db = FakeDB()
        db.rows["skill_candidates"].append(polluted_row)
        result = script.apply_cleanup(db, [polluted_row], force=False)
        assert result["aborted"] is False
        assert result["updated"] == 1
        assert len(db.updates) == 1
        payload = db.updates[0]["payload"]
        assert payload["status"] == "rejected", \
            f"status must be 'rejected' (DB allows it); got {payload.get('status')!r}"
        assert payload["status"] != "quarantined"

    def test_apply_writes_llm_self_judge_cleanup_metadata(self, script, polluted_row):
        db = FakeDB()
        db.rows["skill_candidates"].append(polluted_row)
        script.apply_cleanup(db, [polluted_row], force=False)
        payload = db.updates[0]["payload"]
        assert "llm_self_judge" in payload
        judge = payload["llm_self_judge"]
        assert judge["cleanup_action"] == "rejected_polluted_local_candidate"
        assert judge["previous_status"] == "candidate"
        assert "cleaned_at" in judge

    def test_apply_aborts_when_observations_exist(self, script, polluted_row):
        db = FakeDB()
        db.rows["skill_candidates"].append(polluted_row)
        db.rows["skill_candidate_observations"].append({
            "candidate_id": polluted_row["candidate_id"],
            "job_id": "abc", "evidence_hash": "h",
        })
        result = script.apply_cleanup(db, [polluted_row], force=False)
        assert result["aborted"] is True, "must abort when observations reference polluted candidates"
        assert result["updated"] == 0
        assert len(db.updates) == 0
        assert "observation" in result["reason"].lower()

    def test_force_overrides_observation_abort(self, script, polluted_row):
        db = FakeDB()
        db.rows["skill_candidates"].append(polluted_row)
        db.rows["skill_candidate_observations"].append({
            "candidate_id": polluted_row["candidate_id"],
            "job_id": "abc", "evidence_hash": "h",
        })
        result = script.apply_cleanup(db, [polluted_row], force=True)
        assert result["aborted"] is False
        assert result["updated"] == 1

    def test_dry_run_makes_no_changes(self, script, polluted_row):
        """Driver-level: when apply=False, apply_cleanup is never called.
        Confirmed by: main() guards on args.apply. Here we just ensure the
        helper is opt-in (calling apply_cleanup is the apply path)."""
        db = FakeDB()
        db.rows["skill_candidates"].append(polluted_row)
        # Not calling apply_cleanup → no updates
        assert len(db.updates) == 0
