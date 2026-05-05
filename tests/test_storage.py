from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

import pytest

from ats_score.storage import AtsStorage, ResumeRecord, ScoreRecord


class MockResponse:
    def __init__(self, data):
        self.data = data


class MockBuilder:
    """Chainable query builder that delays execution until .execute() is called."""

    def __init__(self, data_store: list[dict]):
        self._store = data_store
        self._op: str | None = None
        self._item: dict | None = None
        self._filters: dict[str, str] = {}
        self._order_col: str | None = None
        self._order_desc: bool = False
        self._limit_n: int | None = None
        self._key_fields = [
            "job_id", "resume_id", "platform", "scorer_version", "config_hash",
        ]

    def upsert(self, data, on_conflict="", ignore_duplicates=False, **kw):
        self._op = "upsert"
        self._item = dict(data)
        self._ignore_duplicates = ignore_duplicates
        self._on_conflict = on_conflict
        return self

    def insert(self, data, **kw):
        self._op = "insert"
        self._item = dict(data)
        return self

    def select(self, *cols):
        self._op = "select"
        return self

    def eq(self, col, val):
        self._filters[col] = val
        return self

    def order(self, col, **kw):
        self._order_col = col
        self._order_desc = kw.get("desc", False)
        return self

    def limit(self, n):
        self._limit_n = n
        return self

    def execute(self):
        if self._op == "upsert" and self._item is not None:
            if self._ignore_duplicates and self._on_conflict:
                conflict_cols = [c.strip() for c in self._on_conflict.split(",")]
                existing = self._find_by_keys(self._item, conflict_cols)
                if existing is not None:
                    return MockResponse([existing])
            self._store.append(self._item)
            return MockResponse([self._item])

        if self._op == "insert" and self._item is not None:
            existing = self._find_existing(self._item)
            if existing is not None:
                return MockResponse([existing])
            self._store.append(self._item)
            return MockResponse([self._item])

        result = list(self._store)
        for col, val in self._filters.items():
            result = [d for d in result if str(d.get(col, "")) == str(val)]
        if self._order_col:
            result.sort(key=lambda d: d.get(self._order_col, ""), reverse=self._order_desc)
        if self._limit_n is not None:
            result = result[: self._limit_n]
        return MockResponse(result)

    def _find_existing(self, data: dict) -> dict | None:
        for d in self._store:
            if all(d.get(k) == data.get(k) for k in self._key_fields if k in data):
                return d
        return None

    def _find_by_keys(self, data: dict, keys: list[str]) -> dict | None:
        for d in self._store:
            if all(d.get(k) == data.get(k) for k in keys if k in data):
                return d
        return None


class MockClient:
    def __init__(self):
        self._stores: dict[str, list[dict]] = {}
        self._schema_name: str | None = None

    def schema(self, name: str) -> MockClient:
        self._schema_name = name
        return self

    def _get_store(self, name: str) -> list[dict]:
        full_name = f"{self._schema_name}.{name}" if self._schema_name else name
        if full_name not in self._stores:
            self._stores[full_name] = []
        return self._stores[full_name]

    def table(self, name: str) -> MockBuilder:
        return MockBuilder(self._get_store(name))


@pytest.fixture
def storage():
    return AtsStorage(MockClient())


@pytest.fixture
def sample_resume():
    return ResumeRecord(
        id=uuid4(),
        resume_hash="hash1",
        raw_text="Python developer with 5 years experience",
        created_at=datetime.now(),
    )


@pytest.fixture
def sample_score():
    return ScoreRecord(
        id=uuid4(),
        job_id=uuid4(),
        resume_id=uuid4(),
        platform="taleo_legacy",
        final_score=85.5,
        scorer_version="1.0.0",
        config_hash="abcd1234efgh5678",
        created_at=datetime.now(),
    )


class TestUpsertResume:
    def test_upsert_resume_stores_and_returns(self, storage, sample_resume):
        result = storage.upsert_resume(sample_resume)
        assert isinstance(result, ResumeRecord)
        assert result.id == sample_resume.id
        assert result.resume_hash == "hash1"

    def test_upsert_resume_dedupe_by_hash(self, storage, sample_resume):
        """Same hash twice → second call returns existing, no insert."""
        r1 = storage.upsert_resume(sample_resume)
        r2 = storage.upsert_resume(sample_resume)
        assert r1.id == sample_resume.id
        assert r2.id == sample_resume.id  # same existing record
        store = storage._client._stores[f"public.{AtsStorage.RESUME_TABLE}"]
        assert len(store) == 1  # only one insert, second was no-op


class TestUpsertScoreResult:
    def test_upsert_score_stores_and_returns(self, storage, sample_score):
        result = storage.upsert_score_result(sample_score)
        assert isinstance(result, ScoreRecord)
        assert result.id == sample_score.id
        assert result.final_score == 85.5

    def test_upsert_score_result_idempotent(self, storage, sample_score):
        """Same key (job_id, resume_id, platform, scorer_version, config_hash) → no duplicate."""
        r1 = storage.upsert_score_result(sample_score)
        assert r1.final_score == 85.5

        # Second insert with same key returns existing, no new record added
        r2 = storage.upsert_score_result(sample_score)
        assert r2.final_score == 85.5

        store = storage._client._stores[f"public.{AtsStorage.SCORE_TABLE}"]
        assert len(store) == 1  # Only one record in store

    def test_upsert_score_different_version_creates_new(self, storage, sample_score):
        """Changing scorer_version creates a new record."""
        storage.upsert_score_result(sample_score)

        score_v2 = ScoreRecord(
            id=uuid4(),
            job_id=sample_score.job_id,
            resume_id=sample_score.resume_id,
            platform=sample_score.platform,
            final_score=90.0,
            scorer_version="2.0.0",
            config_hash="newhash",
            created_at=datetime.now(),
        )
        storage.upsert_score_result(score_v2)

        store = storage._client._stores[f"public.{AtsStorage.SCORE_TABLE}"]
        assert len(store) == 2


class TestGetScoresForJob:
    def test_get_scores_for_job(self, storage):
        job_id = uuid4()
        resume_id_1 = uuid4()
        resume_id_2 = uuid4()

        score1 = ScoreRecord(
            id=uuid4(), job_id=job_id, resume_id=resume_id_1,
            platform="taleo_legacy", final_score=80.0,
            scorer_version="1.0.0", config_hash="hash1",
            created_at=datetime.now(),
        )
        score2 = ScoreRecord(
            id=uuid4(), job_id=job_id, resume_id=resume_id_2,
            platform="workday_semantic", final_score=90.0,
            scorer_version="1.0.0", config_hash="hash2",
            created_at=datetime.now(),
        )
        other = ScoreRecord(
            id=uuid4(), job_id=uuid4(), resume_id=uuid4(),
            platform="taleo_legacy", final_score=50.0,
            scorer_version="1.0.0", config_hash="hash3",
            created_at=datetime.now(),
        )

        storage.upsert_score_result(score1)
        storage.upsert_score_result(score2)
        storage.upsert_score_result(other)

        results = storage.get_scores_for_job(job_id)
        assert len(results) == 2
        assert all(isinstance(r, ScoreRecord) for r in results)

    def test_get_scores_for_job_empty(self, storage):
        results = storage.get_scores_for_job(uuid4())
        assert results == []


class TestGetScoresForResume:
    def test_get_scores_for_resume(self, storage):
        resume_id = uuid4()
        score1 = ScoreRecord(
            id=uuid4(), job_id=uuid4(), resume_id=resume_id,
            platform="taleo_legacy", final_score=80.0,
            scorer_version="1.0.0", config_hash="h1",
            created_at=datetime.now(),
        )
        storage.upsert_score_result(score1)
        results = storage.get_scores_for_resume(resume_id)
        assert len(results) == 1
        assert results[0].resume_id == resume_id


class TestGetLatestScores:
    def test_get_latest_scores_for_job(self, storage):
        job_id = uuid4()
        resume_id = uuid4()

        earlier = ScoreRecord(
            id=uuid4(), job_id=job_id, resume_id=resume_id,
            platform="taleo_legacy", final_score=70.0,
            scorer_version="1.0.0", config_hash="h1",
            created_at=datetime(2024, 1, 1),
        )
        later = ScoreRecord(
            id=uuid4(), job_id=job_id, resume_id=resume_id,
            platform="taleo_legacy", final_score=95.0,
            scorer_version="1.0.0", config_hash="h2",
            created_at=datetime(2024, 6, 1),
        )

        storage.upsert_score_result(earlier)
        storage.upsert_score_result(later)

        results = storage.get_latest_scores_for_job(job_id)
        assert len(results) == 2
        # Should be ordered by created_at descending
        assert results[0].final_score == 95.0

    def test_get_latest_scores_for_resume(self, storage):
        resume_id = uuid4()
        early = ScoreRecord(
            id=uuid4(), job_id=uuid4(), resume_id=resume_id,
            platform="taleo_legacy", final_score=60.0,
            scorer_version="1.0.0", config_hash="h1",
            created_at=datetime(2024, 1, 1),
        )
        storage.upsert_score_result(early)
        results = storage.get_latest_scores_for_resume(resume_id)
        assert len(results) == 1
        assert results[0].final_score == 60.0


class TestStorageTypes:
    def test_client_is_injected(self):
        client = MockClient()
        storage = AtsStorage(client)
        assert storage._client is client

    def test_resume_record_roundtrip(self, storage, sample_resume):
        stored = storage.upsert_resume(sample_resume)
        assert isinstance(stored.id, UUID)
        assert stored.raw_text == sample_resume.raw_text

    def test_score_record_roundtrip(self, storage, sample_score):
        stored = storage.upsert_score_result(sample_score)
        assert isinstance(stored.id, UUID)
        assert isinstance(stored.job_id, UUID)
        assert isinstance(stored.resume_id, UUID)
