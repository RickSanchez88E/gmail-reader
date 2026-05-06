from __future__ import annotations

import hashlib
import time
from uuid import UUID, uuid4

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import JDSkillsV3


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
        jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()

        try:
            t0 = time.monotonic()
            chunks = self._chunker.chunk(jd_raw)
            timings["chunk"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            all_candidates = []
            seen_ids = set()
            for chunk in chunks:
                for c in self._retriever.retrieve(chunk):
                    if c.skill_id not in seen_ids:
                        all_candidates.append(c)
                        seen_ids.add(c.skill_id)
            timings["retrieve"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            selector_out = self._selector.select(jd_raw, chunks, all_candidates)
            timings["select"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            qa_out = self._qa.verify(jd_raw, selector_out.picked,
                                     selector_out.new_candidates, {})
            timings["qa"] = (time.monotonic() - t0) * 1000

            t0 = time.monotonic()
            resolved = self._router.upsert_and_record(
                qa_out.accepted_new_candidates, job_id, company_id)
            _ = resolved  # consumed by writer for observations
            timings["write"] = (time.monotonic() - t0) * 1000

            status = self._compute_status(selector_out, qa_out)

            row = JDSkillsV3(
                id=uuid4(), job_id=job_id,
                required_skill_ids=[r.skill_id for r in qa_out.accepted_picked
                                    if r.qa_status.startswith("passed")],
                jd_hash=jd_hash, status=status,
                ontology_version=ontology_version,
                selector_model=selector_model,
                embedder_model=embedder_model,
                qa_config_version=self._config.qa_config_version,
                selector_config_version=self._config.selector_config_version,
                qa_report=self._build_qa_report(qa_out, timings),
            )
            return row

        except Exception:
            return JDSkillsV3(
                id=uuid4(), job_id=job_id, jd_hash=jd_hash,
                status="failed_endpoint",
                error_detail={"error_type": "pipeline_exception"},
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

    def _build_qa_report(self, qa_out, timings: dict) -> dict:
        return {
            "accepted_picked": [r.model_dump(mode="json") for r in qa_out.accepted_picked],
            "dropped_picked": [r.model_dump(mode="json") for r in qa_out.dropped_picked],
            "accepted_new_candidates": [n.model_dump(mode="json") for n in qa_out.accepted_new_candidates],
            "dropped_new_candidates": [n.model_dump(mode="json") for n in qa_out.dropped_new_candidates],
            "config_thresholds": {
                "invalid_item_max_ratio": self._config.invalid_item_max_ratio,
                "evidence_irrelevant_embedding_min": self._config.evidence_irrelevant_embedding_min,
                "altlabel_window_chars": self._config.altlabel_window_chars,
            },
            "stage_timings_ms": timings,
        }
