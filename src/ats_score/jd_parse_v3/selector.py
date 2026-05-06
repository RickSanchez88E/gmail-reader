from __future__ import annotations

import json
import time
import urllib.request
from typing import Protocol

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import (
    JDChunk, PickedSkill, NewCandidate, SelectorOutput, SkillCandidate,
)


_SELECTOR_PROMPT = (
    "You are a job-description skill extractor. Given a JD and a menu of "
    "candidate skills (with their canonical IDs), select the skills that are "
    "explicitly required or preferred in this JD.\n\n"
    "RULES:\n"
    "1. For each skill you select, you MUST copy a verbatim evidence span "
    "from the JD that proves the skill is mentioned.\n"
    "2. The evidence_span MUST be an exact substring of the JD.\n"
    "3. If a skill is NOT in the candidate menu, put it in new_candidates.\n"
    "4. requirement_kind is 'required' or 'preferred'.\n"
    "5. confidence is 0.0-1.0.\n\n"
    "Return ONLY valid JSON:\n"
    '{"picked_skills": [{"skill_id": "...", "requirement_kind": "required", '
    '"evidence_span": "...", "evidence_char_start": N, "evidence_char_end": N, '
    '"section_label": "...", "confidence": F, "llm_reasoning": "..."}], '
    '"new_candidates": [{"surface_form": "...", "requirement_kind": "required", '
    '"evidence_span": "...", "evidence_char_start": N, "evidence_char_end": N, '
    '"section_label": "...", "confidence": F, "llm_reasoning": "..."}]}'
)


class Selector(Protocol):
    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate]) -> SelectorOutput: ...


class LLMSelector:
    def __init__(self, endpoint: str, config: JDParseV3Config,
                 model: str = "qwen-jd-parse"):
        self._endpoint = endpoint
        self._model = model
        self._config = config

    def select(self, jd_raw: str, chunks: list[JDChunk],  # noqa: ARG002
               candidates: list[SkillCandidate]) -> SelectorOutput:
        _ = chunks  # part of Protocol, may be used by other implementations
        valid_ids = {c.skill_id for c in candidates}
        menu = "\n".join(
            f"- {c.skill_id}: {c.preferred_label}"
            + (f" (aka {', '.join(c.alt_labels)})" if c.alt_labels else "")
            for c in candidates
        )
        user_prompt = (
            f"JD:\n{jd_raw[:8000]}\n\n"
            f"CANDIDATE SKILL MENU (valid skill_ids):\n{menu}"
        )

        for _ in range(self._config.selector_max_retries + 2):
            raw = self._call_llm(user_prompt)
            try:
                parsed = self._parse_response(raw, valid_ids, jd_raw)
                if parsed is not None:
                    return parsed
            except Exception:
                pass  # Pydantic validation error, wrong structure → retry
            time.sleep(0.5)
        return SelectorOutput()

    def _call_llm(self, user_prompt: str) -> str:
        body = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SELECTOR_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
        }).encode()
        for attempt in range(self._config.llm_max_retries + 1):
            try:
                req = urllib.request.Request(
                    self._endpoint,
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read())
                    return data["choices"][0]["message"]["content"]
            except Exception:
                if attempt < self._config.llm_max_retries:
                    time.sleep(self._config.llm_backoff_seconds[attempt])
                else:
                    raise
        return ""

    def _parse_response(self, raw: str, valid_ids: set[str],
                        jd_raw: str) -> SelectorOutput | None:
        _ = valid_ids  # used by Protocol-conforming implementations
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None

        picked_raw = data.get("picked_skills", [])
        new_raw = data.get("new_candidates", [])

        picked = []
        for item in picked_raw:
            sid = item.get("skill_id", "")
            span = item.get("evidence_span", "")
            # System-correct offsets via jd_raw.find()
            norm_span = " ".join(span.lower().split())
            pos = " ".join(jd_raw.lower().split()).find(norm_span)
            if pos >= 0:
                item["evidence_char_start"] = pos
                item["evidence_char_end"] = pos + len(span)
            picked.append(PickedSkill(
                skill_id=sid,
                requirement_kind=item.get("requirement_kind", "required"),
                evidence_span=span,
                evidence_char_start=item.get("evidence_char_start", 0),
                evidence_char_end=item.get("evidence_char_end", 0),
                section_label=item.get("section_label", "unknown"),
                confidence=float(item.get("confidence", 0.5)),
                llm_reasoning=str(item.get("llm_reasoning", "")),
            ))

        new_cands = []
        for item in new_raw:
            span = item.get("evidence_span", "")
            norm_span = " ".join(span.lower().split())
            pos = " ".join(jd_raw.lower().split()).find(norm_span)
            if pos >= 0:
                item["evidence_char_start"] = pos
                item["evidence_char_end"] = pos + len(span)
            new_cands.append(NewCandidate(
                surface_form=item.get("surface_form", ""),
                requirement_kind=item.get("requirement_kind", "required"),
                evidence_span=span,
                evidence_char_start=item.get("evidence_char_start", 0),
                evidence_char_end=item.get("evidence_char_end", 0),
                section_label=item.get("section_label", "unknown"),
                confidence=float(item.get("confidence", 0.5)),
                llm_reasoning=str(item.get("llm_reasoning", "")),
            ))

        return SelectorOutput(picked=picked, new_candidates=new_cands)
