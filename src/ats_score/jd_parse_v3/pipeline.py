from __future__ import annotations

import hashlib
import socket
import time
import urllib.error
from uuid import UUID, uuid4

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import JDSkillsV3, LLMMeta
from ats_score.jd_parse_v3.selector import LLMSelectorError


def _classify_error(exc: Exception, stage: str) -> str:
    """Map exception to a precise error_detail type based on stage and content."""
    exc_name = type(exc).__name__.lower()
    exc_msg = str(exc).lower()

    if "embed" in exc_name or "embed" in exc_msg:
        return "failed_embedder"
    if any(kw in exc_name or kw in exc_msg
           for kw in ("db", "supabase", "postgres", "database")):
        return "failed_db_write"
    return "pipeline_exception"


class JDParseV3Pipeline:
    def __init__(self, *, chunker, embedder, retriever, selector, qa,
                 router, writer, config: JDParseV3Config):
        self._chunker = chunker
        self._embedder = embedder
        self._retriever = retriever
        self._selector = selector
        self._qa = qa
        self._router = router
        self._writer = writer
        self._config = config

    def parse(self, jd_raw: str, job_id: UUID, company_id: UUID | None = None,
              ontology_version: str = "", selector_model: str = "",
              embedder_model: str = "") -> JDSkillsV3:
        timings: dict[str, float] = {}
        selector_meta: LLMMeta | None = None
        jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()
        _stage = "init"
        version_fields = {
            "ontology_version": ontology_version,
            "selector_model": selector_model,
            "embedder_model": embedder_model,
            "qa_config_version": self._config.qa_config_version,
            "selector_config_version": self._config.selector_config_version,
        }

        try:
            t0 = time.monotonic()
            _stage = "chunk"
            chunks = self._chunker.chunk(jd_raw)
            timings["chunk"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            _stage = "retrieve"
            all_candidates = []
            seen_ids = set()
            for chunk in chunks:
                for c in self._retriever.retrieve(chunk):
                    if c.skill_id not in seen_ids:
                        all_candidates.append(c)
                        seen_ids.add(c.skill_id)
            timings["retrieve"] = (time.monotonic() - t0) * 1000
            valid_ids = {c.skill_id for c in all_candidates}

            t0 = time.monotonic()
            _stage = "select"
            selector_out = self._selector.select(jd_raw, chunks, all_candidates)
            timings["select"] = (time.monotonic() - t0) * 1000
            selector_meta = selector_out.llm_meta

            # P0: stop + unparseable/empty output → failed_schema, not failed_endpoint
            # Triggers for: (a) unparseable JSON (raw_output_snippet set), or
            # (b) empty content with zero completion tokens.
            # Valid but empty JSON (0 picks, raw_output_snippet="", tokens>0)
            # falls through to failed_qa.
            if (not selector_out.picked and not selector_out.new_candidates
                    and selector_meta is not None
                    and selector_meta.finish_reason == "stop"
                    and (selector_meta.raw_output_snippet
                         or selector_meta.completion_tokens == 0)):
                return self._build_failed_schema_row(
                    job_id, jd_hash, selector_out, selector_meta,
                    ontology_version, selector_model, embedder_model, timings)

            # Safety invariant (do NOT pre-reroute):
            #   ratio <= threshold   → drop invalid picked, continue (partial/ok)
            #   ratio >  threshold   → corrective retry
            #   still >  threshold   → failed_schema
            for attempt in range(self._config.selector_max_retries + 1):
                v_total, v_invalid = self._count_selector_violations(
                    selector_out, jd_raw, valid_ids)
                if v_total == 0 or (v_invalid / v_total) <= self._config.invalid_item_max_ratio:
                    break
                if attempt < self._config.selector_max_retries:
                    bad_ids = [ps.skill_id for ps in selector_out.picked
                              if ps.skill_id not in valid_ids]
                    corrections = (
                        f"The following skill_ids were NOT in the candidate menu: "
                        f"{', '.join(bad_ids[:5])}. "
                        f"Only use exact skill_ids from the menu. "
                        f"Move unknown skills (like local:*, invented IDs) "
                        f"to new_candidates with a human surface_form."
                    )
                    selector_out = self._selector.select(
                        jd_raw, chunks, all_candidates, corrections=corrections)
                    selector_meta = selector_out.llm_meta
            else:
                return self._build_failed_schema_row(
                    job_id, jd_hash, selector_out, selector_meta,
                    ontology_version, selector_model, embedder_model, timings)

            # Drop invalid picked items (ratio is below threshold by invariant)
            if valid_ids:
                selector_out.picked = [ps for ps in selector_out.picked
                                       if ps.skill_id in valid_ids]

            # Sanitize new_candidates surface_form: strip 'local:' prefixes,
            # drop empty/colon-only forms. Prevents pollution of skill_candidates
            # with fake IDs like 'local:react: React'.
            selector_out.new_candidates = self._sanitize_new_candidates(
                selector_out.new_candidates)


            t0 = time.monotonic()
            _stage = "qa"
            qa_out = self._qa.verify(jd_raw, selector_out.picked,
                                     selector_out.new_candidates, {})
            timings["qa"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            _stage = "write"
            resolved = self._router.upsert_and_record(
                qa_out.accepted_new_candidates, job_id, company_id)
            _ = resolved
            timings["write"] = (time.monotonic() - t0) * 1000

            status = self._compute_status(selector_out, qa_out)

            row = JDSkillsV3(
                id=uuid4(), job_id=job_id,
                required_skill_ids=[r.skill_id for r in qa_out.accepted_picked
                                    if r.qa_status.startswith("passed")],
                jd_hash=jd_hash, status=status,
                qa_report=self._build_qa_report(qa_out, timings, selector_meta),
                **version_fields,
            )
            return row

        except LLMSelectorError as exc:
            return self._build_failed_endpoint_row(
                job_id, jd_hash, exc.error_type, "LLMSelectorError",
                str(exc), _stage, exc.llm_meta, timings, **version_fields)

        except RuntimeError as exc:
            msg = str(exc)
            if "length" in msg.lower() or "truncat" in msg.lower():
                error_type = "failed_length_truncation"
            else:
                error_type = _classify_error(exc, _stage)
            return self._build_failed_endpoint_row(
                job_id, jd_hash, error_type, type(exc).__name__, str(exc),
                _stage, selector_meta, timings, **version_fields)

        except urllib.error.HTTPError as exc:
            return self._build_failed_endpoint_row(
                job_id, jd_hash, "failed_http_error", "HTTPError",
                f"HTTP {exc.code}: {exc.reason}", _stage, selector_meta, timings,
                http_code=exc.code, **version_fields)

        except urllib.error.URLError as exc:
            return self._build_failed_endpoint_row(
                job_id, jd_hash, "failed_http_error", "URLError",
                str(exc.reason), _stage, selector_meta, timings, **version_fields)

        except (TimeoutError, socket.timeout) as exc:
            return self._build_failed_endpoint_row(
                job_id, jd_hash, "failed_timeout", type(exc).__name__,
                str(exc), _stage, selector_meta, timings, **version_fields)

        except Exception as exc:
            return self._build_failed_endpoint_row(
                job_id, jd_hash, _classify_error(exc, _stage),
                type(exc).__name__, str(exc), _stage, selector_meta, timings,
                **version_fields)

    def _count_selector_violations(self, selector_out, jd_raw: str,
                                    valid_ids: set) -> tuple[int, int]:
        total = len(selector_out.picked)
        if total == 0:
            return 0, 0
        invalid = 0
        if valid_ids:
            for ps in selector_out.picked:
                if ps.skill_id not in valid_ids:
                    invalid += 1
        return total, invalid

    @staticmethod
    def _sanitize_new_candidates(new_candidates: list) -> list:
        """Strip fake 'local:' prefixes and skill_id-style colons from
        new_candidate surface_forms. Drop entries whose surface_form is
        empty after normalization. Prevents pollution of skill_candidates
        with rows like 'local:react: React'."""
        import re
        sanitized = []
        for nc in new_candidates:
            sf = nc.surface_form or ""
            sf = re.sub(r"^(local:)+", "", sf, flags=re.IGNORECASE)
            if ":" in sf:
                # Take the substring after the last colon (the human label)
                sf = sf.rsplit(":", 1)[-1]
            sf = sf.strip().strip(":").strip()
            if not sf:
                continue
            nc.surface_form = sf
            sanitized.append(nc)
        return sanitized

    @staticmethod
    def _span_found(jd_raw: str, span: str) -> bool:
        import re
        norm_jd = re.sub(r"\s+", " ", jd_raw.strip().lower())
        norm_span = re.sub(r"\s+", " ", span.strip().lower())
        return norm_span in norm_jd

    def _build_failed_endpoint_row(self, job_id, jd_hash, error_type: str,
                                    exception_class: str, exception_message: str,
                                    stage: str, selector_meta: LLMMeta | None,
                                    timings: dict, http_code: int | None = None,
                                    **version_fields) -> JDSkillsV3:
        detail: dict = {
            "error_type": error_type,
            "stage": stage,
            "exception_class": exception_class,
            "exception_message": exception_message[:500],
        }
        if http_code is not None:
            detail["http_code"] = http_code
        if selector_meta is not None:
            detail["finish_reason"] = selector_meta.finish_reason
            detail["prompt_tokens"] = selector_meta.prompt_tokens
            detail["completion_tokens"] = selector_meta.completion_tokens
            detail["total_tokens"] = selector_meta.total_tokens
            detail["max_tokens"] = selector_meta.max_tokens
            if selector_meta.raw_output_snippet:
                detail["raw_output_snippet"] = selector_meta.raw_output_snippet[:500]
        qa_report: dict = {"stage_timings_ms": timings}
        if selector_meta is not None:
            qa_report["selector_meta"] = selector_meta.model_dump(mode="json")

        return JDSkillsV3(
            id=uuid4(), job_id=job_id, jd_hash=jd_hash,
            status="failed_endpoint", error_detail=detail,
            qa_report=qa_report, **version_fields,
        )

    def _build_failed_schema_row(self, job_id, jd_hash, selector_out,
                                  selector_meta, ontology_version,
                                  selector_model, embedder_model, timings):
        error_detail: dict = {
            "error_type": "failed_schema",
            "stage": "selector",
            "violations": [],
            "retries": self._config.selector_max_retries + 1,
        }
        if selector_meta is not None:
            error_detail["finish_reason"] = selector_meta.finish_reason
            sel_dump = selector_meta.model_dump(mode="json")
            # Guarantee diagnostic output: if raw_output_snippet is empty,
            # explain why so validation SQL doesn't see silent "".
            if not sel_dump.get("raw_output_snippet"):
                if selector_meta.finish_reason == "stop":
                    sel_dump["parse_error_detail"] = (
                        "LLM returned stop but content was empty or "
                        "unparseable; no raw_output_snippet available"
                    )
                else:
                    sel_dump["parse_error_detail"] = (
                        f"finish_reason={selector_meta.finish_reason}, "
                        f"no parseable content captured"
                    )
            error_detail["selector_meta"] = sel_dump
        return JDSkillsV3(
            id=uuid4(), job_id=job_id, jd_hash=jd_hash,
            status="failed_schema",
            error_detail=error_detail,
            ontology_version=ontology_version,
            selector_model=selector_model,
            embedder_model=embedder_model,
            qa_config_version=self._config.qa_config_version,
            selector_config_version=self._config.selector_config_version,
            qa_report={
                "stage_timings_ms": timings,
                "selector_meta": selector_meta.model_dump(mode="json")
                    if selector_meta else None,
            },
        )

    def _compute_status(self, selector_out, qa_out) -> str:
        total_picked = len(selector_out.picked)
        accepted_picked = len(qa_out.accepted_picked)
        dropped_picked = len(qa_out.dropped_picked)

        if total_picked == 0 and len(qa_out.accepted_new_candidates) == 0:
            return "failed_qa"
        if accepted_picked == 0 and dropped_picked > 0:
            return "failed_qa"
        if dropped_picked > 0:
            return "partial"
        has_warnings = any(r.qa_warnings for r in qa_out.accepted_picked)
        if has_warnings:
            return "ok_with_warnings"
        return "ok"

    def _build_qa_report(self, qa_out, timings: dict,
                         selector_meta: LLMMeta | None = None) -> dict:
        report = {
            "accepted": [r.model_dump(mode="json") for r in qa_out.accepted_picked],
            "dropped_picked": [r.model_dump(mode="json") for r in qa_out.dropped_picked],
            "dropped_new_candidates": [r.model_dump(mode="json") for r in qa_out.dropped_new_candidates],
            "warnings": [],
            "config_thresholds": {
                "invalid_item_max_ratio": self._config.invalid_item_max_ratio,
                "evidence_irrelevant_embedding_min": self._config.evidence_irrelevant_embedding_min,
                "altlabel_window_chars": self._config.altlabel_window_chars,
            },
            "stage_timings_ms": timings,
        }
        if selector_meta is not None:
            report["selector_meta"] = selector_meta.model_dump(mode="json")
        return report
