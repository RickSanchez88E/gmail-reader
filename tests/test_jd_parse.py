from __future__ import annotations

import hashlib
import json
import threading
import urllib.request
from unittest.mock import patch, MagicMock
from uuid import uuid4

import pytest

from ats_score.jd_parse import JDStructured, jd_structured_to_job_description, parse_jd
from ats_score.schemas import JobDescription


def _openai_chat_response(content: str, status: int = 200) -> MagicMock:
    """Build a mock HTTP response in OpenAI chat completions format."""
    payload = {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "model": "qwen3-jd-parser.gguf",
        "object": "chat.completion",
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(payload).encode()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.status = status
    return mock_resp


def _llm_json(text: str) -> str:
    """Wrap a JSON object in markdown code block (as LLM typically returns)."""
    return f"```json\n{text}\n```"


class TestJDStructuredSchema:
    def test_valid_parser_json_validates(self):
        """A well-formed JDStructured dict creates a valid instance."""
        data = {
            "id": uuid4(),
            "job_id": uuid4(),
            "job_title": "Software Engineer",
            "required_skills": ["Python", "Docker"],
            "preferred_skills": ["Kubernetes"],
            "jd_raw": "We are looking for a Software Engineer...",
            "jd_hash": "abc123",
            "status": "ok",
        }
        parsed = JDStructured(**data)
        assert parsed.job_title == "Software Engineer"
        assert "Python" in parsed.required_skills
        assert parsed.status == "ok"

    def test_invalid_missing_required_field_fails(self):
        """Missing required fields (jd_raw, jd_hash) should raise ValidationError."""
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="")  # missing jd_hash

    def test_invalid_status_raises(self):
        """Invalid status value should raise ValidationError."""
        import pydantic

        data = {
            "id": uuid4(),
            "job_id": uuid4(),
            "jd_raw": "text",
            "jd_hash": "abc",
            "status": "invalid_status",
        }
        with pytest.raises(pydantic.ValidationError):
            JDStructured(**data)


class TestJDStructuredAdapter:
    def test_adapter_populates_required_skills(self):
        """jd_structured_to_job_description fills required_skills."""
        parsed = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            job_title="Data Scientist",
            required_skills=["python", "sql", "machine learning"],
            jd_raw="Looking for a data scientist...",
            jd_hash="def456",
            status="ok",
        )
        jd = jd_structured_to_job_description(parsed)
        assert isinstance(jd, JobDescription)
        assert jd.job_title == "Data Scientist"
        assert jd.required_skills == ["python", "sql", "machine learning"]
        assert jd.raw_text == "Looking for a data scientist..."

    def test_adapter_includes_preferred_skills(self):
        """Preferred skills from structured parse are included."""
        parsed = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            job_title="ML Engineer",
            required_skills=["python"],
            preferred_skills=["kubernetes", "aws"],
            jd_raw="ML Engineer needed",
            jd_hash="ghi789",
            status="ok",
        )
        jd = jd_structured_to_job_description(parsed)
        assert jd.preferred_skills == ["kubernetes", "aws"]


class TestParseClient:
    def test_parse_jd_sends_chat_completions_request(self):
        """parse_jd POSTs to /v1/chat/completions with OpenAI chat format."""
        captured = {}

        def fake_urlopen(req, *args, **kwargs):
            captured["url"] = req.full_url
            captured["method"] = req.method
            captured["body"] = json.loads(req.data.decode())
            captured["headers"] = dict(req.headers.items())
            return _openai_chat_response(
                _llm_json(json.dumps({"job_title": "Python Dev", "required_skills": ["python"]}))
            )

        with patch.object(urllib.request, "urlopen", fake_urlopen):
            result = parse_jd("Python dev needed", endpoint="http://test:8091")

        assert captured["url"] == "http://test:8091/v1/chat/completions"
        assert captured["method"] == "POST"
        assert captured["headers"].get("Content-type") == "application/json"
        # Chat format
        assert captured["body"]["model"] == "qwen3-jd-parser.gguf"
        assert len(captured["body"]["messages"]) == 2
        assert captured["body"]["messages"][1]["role"] == "user"
        assert captured["body"]["messages"][1]["content"] == "Python dev needed"
        assert result.job_title == "Python Dev"
        assert "python" in result.required_skills
        assert result.status == "ok"

    def test_parse_jd_sets_jd_hash(self):
        """parse_jd computes jd_hash from raw text via SHA-256."""
        jd_raw = "Test job description"
        expected_hash = hashlib.sha256(jd_raw.encode()).hexdigest()[:16]

        mock_resp = _openai_chat_response(
            _llm_json(json.dumps({"job_title": "Test", "required_skills": []}))
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd(jd_raw, endpoint="http://test:8091")

        assert result.jd_hash == expected_hash

    def test_parse_jd_http_error_sets_error_status(self):
        """When the endpoint returns 500, parse_jd sets status='failed_endpoint'."""
        mock_resp = MagicMock()
        mock_resp.read.return_value = b"Internal Error"
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 500

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Some job text", endpoint="http://test:8091")

        assert result.status == "failed_endpoint"
        assert "500" in result.error_detail

    def test_parse_jd_connection_error_sets_error_status(self):
        """When the endpoint is unreachable, parse_jd sets status='failed_endpoint'."""
        def fake_urlopen(req, *args, **kwargs):
            raise ConnectionError("Connection refused")

        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd("Some job text", endpoint="http://unreachable:8091")

        assert result.status == "failed_endpoint"

    def test_parse_jd_uses_env_endpoint_by_default(self, monkeypatch):
        """Without explicit endpoint, parse_jd reads from JD_PARSE_ENDPOINT."""
        monkeypatch.setenv("JD_PARSE_ENDPOINT", "http://env.endpoint:8091")

        mock_resp = _openai_chat_response(
            _llm_json(json.dumps({"job_title": "T", "required_skills": []}))
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("test")
            assert result.status == "ok"

    def test_parse_jd_handles_raw_json_in_response(self):
        """parse_jd handles LLM response with raw JSON (no markdown block)."""
        mock_resp = _openai_chat_response(
            json.dumps({"job_title": "Engineer", "required_skills": ["go"]})
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Go engineer", endpoint="http://test:8091")

        assert result.job_title == "Engineer"
        assert result.status == "ok"

    def test_parse_jd_invalid_llm_response(self):
        """When LLM returns non-JSON text, status is 'failed_schema'."""
        mock_resp = _openai_chat_response("I cannot parse this job description.")

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Some text", endpoint="http://test:8091")

        assert result.status == "failed_schema"
        assert "could not extract JSON" in result.error_detail

    def test_parse_jd_missing_choices(self):
        """When chat response lacks choices, status is 'failed_schema'."""
        payload = json.dumps({"object": "chat.completion", "choices": []})
        mock_resp = MagicMock()
        mock_resp.read.return_value = payload.encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("test", endpoint="http://test:8091")

        assert result.status == "failed_schema"

    def test_parse_jd_coerces_min_years_string_to_int(self):
        """When LLM returns \"5\" (string) for min_years_experience, parse_jd coerces to int."""
        mock_resp = _openai_chat_response(
            _llm_json(json.dumps({
                "job_title": "Senior Dev",
                "required_skills": ["python"],
                "min_years_experience": "5",
            }))
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Senior Python dev 5 years", endpoint="http://test:8091")

        assert result.status == "ok"
        assert result.min_years_experience == 5

    def test_parse_jd_coerces_education_string(self):
        """String education_level passes through."""
        mock_resp = _openai_chat_response(
            _llm_json(json.dumps({
                "job_title": "Dev",
                "required_skills": [],
                "education_level": "Bachelor's",
            }))
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Dev needed bachelor", endpoint="http://test:8091")

        assert result.status == "ok"
        assert result.education_level == "Bachelor's"

    def test_parse_jd_handles_empty_min_years(self):
        """Null min_years_experience is accepted."""
        mock_resp = _openai_chat_response(
            _llm_json(json.dumps({
                "job_title": "Dev",
                "required_skills": [],
                "min_years_experience": None,
            }))
        )

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd("Dev needed", endpoint="http://test:8091")

        assert result.status == "ok"
        assert result.min_years_experience is None


class TestBatchParse:
    def test_batch_parse_handles_partial_failure(self):
        """When some jobs fail, batch_parse returns results for both successes and failures."""
        from ats_score.jd_parse import batch_parse

        calls = []

        def fake_urlopen(req, *args, **kwargs):
            calls.append(req.full_url)
            body = json.loads(req.data.decode())
            text = body.get("messages", [{}])[-1].get("content", "")
            mock_resp = _openai_chat_response(
                _llm_json(json.dumps({"job_title": "Parsed", "required_skills": ["python"]}))
            )
            if "fail" in text:
                mock_resp.status = 500
                mock_resp.read.return_value = b"Error"
            return mock_resp

        jobs = [
            ("Python developer needed", uuid4()),
            ("This will fail", uuid4()),
        ]

        with patch("urllib.request.urlopen", fake_urlopen):
            results = batch_parse(jobs, endpoint="http://test.parse.local:8091")

        assert len(results) == 2
        ok_results = [r for r in results if r.status == "ok"]
        error_results = [r for r in results if r.status not in ("ok",)]
        assert len(ok_results) == 1
        assert len(error_results) == 1

    def test_batch_parse_all_fail(self):
        """When endpoint is down, batch_parse returns error for all inputs."""
        from ats_score.jd_parse import batch_parse

        def fake_urlopen(req, *args, **kwargs):
            raise ConnectionError("down")

        jobs = [
            ("Job 1 text", uuid4()),
            ("Job 2 text", uuid4()),
        ]

        with patch("urllib.request.urlopen", fake_urlopen):
            results = batch_parse(jobs, endpoint="http://down:8091")

        assert len(results) == 2
        assert all(r.status != "ok" for r in results)

    def test_batch_parse_respects_concurrency(self):
        """batch_parse uses max_workers to limit concurrency without changing output."""
        from ats_score.jd_parse import batch_parse

        call_count = 0
        call_lock = threading.Lock()
        max_concurrent = 0
        active = 0

        def fake_urlopen(req, *args, **kwargs):
            nonlocal max_concurrent, active, call_count
            with call_lock:
                call_count += 1
                active += 1
                max_concurrent = max(max_concurrent, active)
            # Simulate response
            mock_resp = _openai_chat_response(
                _llm_json(json.dumps({"job_title": "Dev", "required_skills": []}))
            )
            with call_lock:
                active -= 1
            return mock_resp

        jobs = [
            (f"Job {i} text", uuid4()) for i in range(6)
        ]

        with patch("urllib.request.urlopen", fake_urlopen):
            results = batch_parse(jobs, endpoint="http://test:8091", max_workers=2)

        assert len(results) == 6
        assert max_concurrent <= 2
        assert all(r.status == "ok" for r in results)

    def test_batch_parse_calls_progress_callback(self):
        """batch_parse invokes progress_callback for each completed job."""
        from ats_score.jd_parse import batch_parse

        called = []

        def on_progress(idx, total, result):
            called.append((idx, total, result.status))

        def fake_urlopen(req, *args, **kwargs):
            mock_resp = _openai_chat_response(
                _llm_json(json.dumps({"job_title": "Dev", "required_skills": []}))
            )
            return mock_resp

        jobs = [
            ("Job A", uuid4()),
            ("Job B", uuid4()),
        ]

        with patch("urllib.request.urlopen", fake_urlopen):
            results = batch_parse(
                jobs, endpoint="http://test:8091", max_workers=2,
                progress_callback=on_progress,
            )

        assert len(called) == 2
        assert called[0][1] == 2  # total
        assert called[1][0] == 2  # last idx
        assert all(cb[2] == "ok" for cb in called)


class TestIdempotencyKey:
    def test_same_job_id_and_jd_hash_idempotent(self):
        """Two JDStructured with same job_id+jd_hash represent the same logical parse."""
        job_id = uuid4()
        jd_hash = hashlib.sha256(b"same text").hexdigest()[:16]

        first = JDStructured(
            id=uuid4(),
            job_id=job_id,
            jd_raw="same text",
            jd_hash=jd_hash,
            status="ok",
        )
        second = JDStructured(
            id=uuid4(),
            job_id=job_id,
            jd_raw="same text",
            jd_hash=jd_hash,
            status="ok",
        )
        assert first.job_id == second.job_id
        assert first.jd_hash == second.jd_hash


class TestFinishReason:
    """parse_jd must detect truncation via finish_reason."""

    def test_finish_reason_length_returns_non_ok(self):
        """When finish_reason='length', status must not be 'ok'."""
        jd_text = "Looking for a Python developer with Django experience" * 3
        payload = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"job_title": "Dev", "required_skills": ["python'},
                    "finish_reason": "length",
                }
            ],
            "model": "qwen3-jd-parser.gguf",
            "object": "chat.completion",
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status != "ok"
        assert "length" in result.error_detail.lower() or "truncat" in result.error_detail.lower()

    def test_finish_reason_stop_is_ok(self):
        """When finish_reason='stop' and JSON is valid, status is 'ok'."""
        jd_text = "Looking for a Python developer with Django experience" * 3
        payload = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"job_title": "Dev", "required_skills": ["python"]}'},
                    "finish_reason": "stop",
                }
            ],
            "model": "qwen3-jd-parser.gguf",
            "object": "chat.completion",
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status == "ok"

    def test_missing_finish_reason_does_not_crash(self):
        """When finish_reason is absent from response, parse_jd does not crash."""
        jd_text = "Looking for a Python developer with Django experience" * 3
        payload = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"job_title": "Dev", "required_skills": ["python"]}'},
                }
            ],
            "model": "qwen3-jd-parser.gguf",
            "object": "chat.completion",
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status in ("ok", "failed_schema")


class TestRetryOnTransientFailure:
    """parse_jd must retry on transient network/HTTP errors."""

    def test_retries_on_connection_error_then_succeeds(self):
        """One transient error → retry → success."""
        attempts = [0]

        def fake_urlopen(req, *args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise ConnectionError("transient failure")
            payload = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"job_title": "Dev", "required_skills": ["python"]}'},
                        "finish_reason": "stop",
                    }
                ],
                "model": "qwen3-jd-parser.gguf",
            }
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(payload).encode()
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.status = 200
            return mock_resp

        jd_text = "Looking for a Python developer with Django experience" * 3
        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status == "ok"
        assert attempts[0] == 2

    def test_exhausts_retries_then_fails(self):
        """All retries exhausted → failed_endpoint with attempt count."""
        attempts = [0]

        def fake_urlopen(req, *args, **kwargs):
            attempts[0] += 1
            raise ConnectionError(f"failure #{attempts[0]}")

        jd_text = "Looking for a Python developer with Django experience" * 3
        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status == "failed_endpoint"
        assert "3" in result.error_detail or "attempt" in result.error_detail.lower()

    def test_no_retry_on_schema_failure(self):
        """JSON parse failure is NOT retried (not transient)."""
        attempts = [0]

        def fake_urlopen(req, *args, **kwargs):
            attempts[0] += 1
            payload = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "not json at all"},
                        "finish_reason": "stop",
                    }
                ],
                "model": "qwen3-jd-parser.gguf",
            }
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(payload).encode()
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.status = 200
            return mock_resp

        jd_text = "Looking for a Python developer with Django experience" * 3
        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status == "failed_schema"
        assert attempts[0] == 1

    def test_retry_on_http_500(self):
        """HTTP 500 is retried (transient server error)."""
        attempts = [0]

        def fake_urlopen(req, *args, **kwargs):
            attempts[0] += 1
            if attempts[0] < 3:
                mock_resp = MagicMock()
                mock_resp.read.return_value = b"Internal Server Error"
                mock_resp.__enter__.return_value = mock_resp
                mock_resp.status = 500
                return mock_resp
            payload = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"job_title": "Dev", "required_skills": ["python"]}'},
                        "finish_reason": "stop",
                    }
                ],
                "model": "qwen3-jd-parser.gguf",
            }
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(payload).encode()
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.status = 200
            return mock_resp

        jd_text = "Looking for a Python developer with Django experience" * 3
        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd(jd_text, endpoint="http://test:8091")

        assert result.status == "ok"
        assert attempts[0] == 3
