from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Tuple

from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.models import (
    JDChunk, LLMMeta, NewCandidate, PickedSkill, SelectorOutput, SkillCandidate,
)


class LLMSelectorError(Exception):
    """Typed exception carrying structured error info through the call stack.

    Raised by _call_llm when finish_reason='length' (truncation) so the
    pipeline can persist full metadata (tokens, finish_reason, snippet)
    instead of a bare string message.
    """
    def __init__(self, error_type: str, message: str,
                 llm_meta: LLMMeta | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.llm_meta = llm_meta


_SELECTOR_PROMPT = (
    "Extract skills from this JD using ONLY skill_ids from the menu below.\n\n"
    "RULES:\n"
    "1. Use exact skill_id strings from the menu. No invented IDs.\n"
    "2. Skills not in menu → put in new_candidates with the human surface_form "
    "(e.g. \"React\", not \"local:react\").\n"
    "3. evidence_span = short verbatim exact substring (5-30 chars) from JD.\n"
    "4. Max 8 total (picked_skills + new_candidates).\n"
    "5. Set llm_reasoning to \"\".\n"
    "6. No markdown. No code fences. No explanation. Return only valid JSON.\n\n"
    "Output ONLY this JSON structure, nothing else:\n"
    '{"picked_skills":[{"skill_id":"X","requirement_kind":"required",'
    '"evidence_span":"...","evidence_char_start":N,"evidence_char_end":N,'
    '"section_label":"skills","confidence":0.9,"llm_reasoning":""}],'
    '"new_candidates":[{"surface_form":"X","requirement_kind":"required",'
    '"evidence_span":"...","evidence_char_start":N,"evidence_char_end":N,'
    '"section_label":"skills","confidence":0.9,"llm_reasoning":""}]}'
)


def _extract_json_object(text: str) -> dict | None:
    """Extract the first complete JSON object from text using brace matching.

    Handles common LLM failures: trailing text after closing brace,
    nested objects in evidence_span values, escaped braces in strings.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


_MAX_EVIDENCE_SPAN_LEN = 30


_REASONING_INDICATORS = frozenset({
    "okay", "let me", "let's", "i'll", "first", "here's", "sure", "certainly",
    "based on", "looking at", "i see", "the job", "this jd", "to extract",
    "we need", "step", "analyzing",
})


def _is_reasoning_runaway(content: str) -> bool:
    """Detect when LLM output is reasoning text, not JSON."""
    stripped = content.strip().lower()
    if not stripped:
        return False
    if stripped.startswith("{"):
        return False
    for indicator in _REASONING_INDICATORS:
        if stripped.startswith(indicator):
            return True
    return False


_CORRECTIVE_SYSTEM_PROMPT = (
    "/no_think\n"
    "Return ONLY valid JSON. Start with '{'. No reasoning. No explanation. No markdown.\n\n"
    "Extract skills from this JD using ONLY skill_ids from the menu below.\n\n"
    "RULES:\n"
    "1. Use exact skill_id strings from the menu. No invented IDs.\n"
    "2. Skills not in menu → put in new_candidates with the human surface_form "
    "(e.g. \"React\", not \"local:react\").\n"
    "3. evidence_span = short verbatim exact substring (5-30 chars) from JD.\n"
    "4. Max 8 total (picked_skills + new_candidates).\n"
    "5. Set llm_reasoning to \"\".\n"
    "6. No markdown. No code fences. No explanation. Return only valid JSON.\n\n"
    "Output ONLY this JSON structure, nothing else:\n"
    '{"picked_skills":[{"skill_id":"X","requirement_kind":"required",'
    '"evidence_span":"...","evidence_char_start":N,"evidence_char_end":N,'
    '"section_label":"skills","confidence":0.9,"llm_reasoning":""}],'
    '"new_candidates":[{"surface_form":"X","requirement_kind":"required",'
    '"evidence_span":"...","evidence_char_start":N,"evidence_char_end":N,'
    '"section_label":"skills","confidence":0.9,"llm_reasoning":""}]}'
)


def _sanitize_evidence_span(span: str) -> str:
    """Clean evidence_span before it reaches QA.

    - Strip alias annotations like '(aka ML, ...)' copied from candidate menu.
    - Reject placeholder dots '...'.
    - Truncate to _MAX_EVIDENCE_SPAN_LEN chars.
    """
    if not span or span.strip() == "...":
        return ""
    # Strip "(aka ..." suffixes (candidate-menu pollution)
    aka_pos = span.lower().find("(aka ")
    if aka_pos >= 0:
        span = span[:aka_pos].strip()
    # Truncate to max length
    if len(span) > _MAX_EVIDENCE_SPAN_LEN:
        span = span[:_MAX_EVIDENCE_SPAN_LEN].rsplit(" ", 1)[0]
    return span


def _parse_selector_json(raw: str, jd_raw: str) -> SelectorOutput | None:
    cleaned = re.sub(r"</?think>", "", raw)
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned)
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Recovery: extract first complete JSON object via brace matching
        data = _extract_json_object(cleaned)
        if data is None:
            return None

    picked_raw = data.get("picked_skills", [])
    new_raw = data.get("new_candidates", [])

    picked = []
    for item in picked_raw:
        if isinstance(item, str):
            sid = item.split(":")[0].strip() if ":" in item else item.strip()
            picked.append(PickedSkill(
                skill_id=sid,
                requirement_kind="required",
                evidence_span=item,
                evidence_char_start=0, evidence_char_end=0,
                section_label="unknown",
                confidence=0.5,
            ))
            continue
        sid = item.get("skill_id", "")
        span = item.get("evidence_span", "")
        # Sanitize evidence_span: strip alias annotations copied from candidate menu,
        # reject placeholder dots, and truncate over-long spans.
        span = _sanitize_evidence_span(span)
        norm_span = " ".join(span.lower().split())
        norm_jd = " ".join(jd_raw.lower().split())
        pos = norm_jd.find(norm_span)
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
        if isinstance(item, str):
            new_cands.append(NewCandidate(
                surface_form=item,
                requirement_kind="required",
                evidence_span=item,
                evidence_char_start=0, evidence_char_end=0,
                section_label="unknown", confidence=0.5))
            continue
        span = item.get("evidence_span", "")
        span = _sanitize_evidence_span(span)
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

    # Hard cap: max 8 total items; dedupe by skill_id / surface_form.
    # This prevents LLM runaway output from consuming all completion tokens.
    _MAX_TOTAL_ITEMS = 8
    seen_ids = set()
    deduped_picked = []
    for ps in picked:
        if ps.skill_id not in seen_ids:
            seen_ids.add(ps.skill_id)
            deduped_picked.append(ps)
    seen_sf = set()
    deduped_new = []
    for nc in new_cands:
        sf_norm = " ".join(nc.surface_form.lower().split())
        if sf_norm not in seen_sf:
            seen_sf.add(sf_norm)
            deduped_new.append(nc)
    total = len(deduped_picked) + len(deduped_new)
    if total > _MAX_TOTAL_ITEMS:
        # Prefer picked skills; fill remainder with new candidates
        keep_picked = deduped_picked[:_MAX_TOTAL_ITEMS]
        remaining = _MAX_TOTAL_ITEMS - len(keep_picked)
        keep_new = deduped_new[:remaining] if remaining > 0 else []
        deduped_picked = keep_picked
        deduped_new = keep_new

    return SelectorOutput(picked=deduped_picked, new_candidates=deduped_new)


class LLMSelector:
    def __init__(self, endpoint: str, config: JDParseV3Config,
                 model: str = "qwen-jd-parse"):
        self._endpoint = endpoint
        self._model = model
        self._config = config

    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate],
               corrections: str | None = None) -> SelectorOutput:
        # P1: skill-section chunks only
        if self._config.skill_sections_only:
            jd_text = "\n".join(
                c.text for c in chunks
                if c.section_label in ("skills", "requirements", "qualifications")
            ) or jd_raw
        else:
            jd_text = jd_raw
        jd_text = jd_text[:self._config.jd_max_chars]

        # P1: limit candidates, drop descriptions
        top_cands = sorted(candidates, key=lambda c: -c.similarity)[:self._config.selector_max_candidates]
        menu_lines = []
        for c in top_cands:
            line = f"- {c.skill_id}: {c.preferred_label}"
            if c.alt_labels:
                line += f" (aka {', '.join(c.alt_labels)})"
            if self._config.include_candidate_descriptions and c.description:
                line += f" — {c.description}"
            menu_lines.append(line)
        menu = "\n".join(menu_lines)

        prefix = ""
        if corrections:
            prefix = (
                f"ERRORS FROM PREVIOUS ATTEMPT — fix these:\n"
                f"{corrections}\n\n"
            )
        user_prompt = f"{prefix}JD:\n{jd_text}\n\nCANDIDATE SKILL MENU (valid skill_ids):\n{menu}"
        prompt_chars = len(user_prompt)

        last_llm_meta = LLMMeta(
            model=self._model, endpoint=self._endpoint,
            candidate_count=len(top_cands), prompt_chars=prompt_chars,
        )
        used_corrective = False
        for retry in range(self._config.selector_max_retries + 2):
            try:
                raw, llm_meta = self._call_llm(user_prompt)
            except LLMSelectorError as e:
                if (not used_corrective
                        and e.error_type == "failed_length_truncation"
                        and e.llm_meta is not None
                        and _is_reasoning_runaway(e.llm_meta.raw_output_snippet)):
                    used_corrective = True
                    raw, llm_meta = self._call_llm(user_prompt,
                                                   system_prompt=_CORRECTIVE_SYSTEM_PROMPT)
                else:
                    raise

            # Empty content with finish_reason='stop' → retry once with /no_think
            if (not used_corrective
                    and not raw.strip()
                    and llm_meta.finish_reason == "stop"):
                used_corrective = True
                raw, llm_meta = self._call_llm(user_prompt,
                                               system_prompt=_CORRECTIVE_SYSTEM_PROMPT)

            llm_meta.prompt_chars = prompt_chars
            llm_meta.candidate_count = len(top_cands)
            llm_meta.retry_count = retry
            last_llm_meta = llm_meta
            try:
                parsed = _parse_selector_json(raw, jd_raw)
                if parsed is not None:
                    parsed.llm_meta = llm_meta
                    return parsed
                # parse returned None → save raw snippet for diagnostics
                llm_meta.raw_output_snippet = raw[:500]
            except Exception:
                llm_meta.raw_output_snippet = raw[:500]
                time.sleep(0.5)
        last_llm_meta.retry_count = self._config.selector_max_retries + 1
        return SelectorOutput(llm_meta=last_llm_meta)

    def _call_llm(self, user_prompt: str, system_prompt: str | None = None) -> Tuple[str, LLMMeta]:
        sp = system_prompt if system_prompt is not None else _SELECTOR_PROMPT
        body = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": sp},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._config.selector_temperature,
            "top_p": self._config.selector_top_p,
            "max_tokens": self._config.max_tokens,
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
                choice = data["choices"][0]
                finish_reason = choice.get("finish_reason", "stop")
                usage = data.get("usage", {})

                content_raw = choice["message"]["content"]

                # Qwen3 (llama.cpp) may put actual output in reasoning_content
                # while leaving content empty. Fall back to reasoning_content
                # when content is empty or whitespace-only.
                if not content_raw or not content_raw.strip():
                    content_raw = choice["message"].get("reasoning_content", "") or ""

                # P0: fail fast on length truncation — classify before raising.
                # Real max_tokens truncation: completion_tokens ~ max_tokens.
                # Server/context-budget truncation: total_tokens capped below
                # max_tokens (e.g. llama.cpp n_ctx limit).
                if finish_reason == "length":
                    prompt_tok = usage.get("prompt_tokens", 0)
                    comp_tok = usage.get("completion_tokens", 0)
                    total_tok = usage.get("total_tokens", 0)
                    cfg_max = self._config.max_tokens

                    # Heuristic: if completion used most of the configured budget,
                    # it's a genuine max_tokens truncation.
                    is_real_truncation = comp_tok >= cfg_max * 0.98

                    if is_real_truncation:
                        error_type = "failed_length_truncation"
                        message = (
                            f"LLM response truncated (finish_reason=length, "
                            f"prompt_tokens={prompt_tok}, "
                            f"completion_tokens={comp_tok}, "
                            f"total_tokens={total_tok}, "
                            f"configured_max_tokens={cfg_max}). "
                            f"Prompt was {len(user_prompt)} chars."
                        )
                    else:
                        # Server-side cap (n_ctx, proxy limit, etc.)
                        inferred_budget = total_tok
                        error_type = "failed_context_budget_or_server_limit"
                        message = (
                            f"LLM response stopped (finish_reason=length) but "
                            f"completion_tokens ({comp_tok}) is far below "
                            f"configured_max_tokens ({cfg_max}). "
                            f"Likely server context-budget or n_ctx limit. "
                            f"prompt_tokens={prompt_tok}, "
                            f"completion_tokens={comp_tok}, "
                            f"total_tokens={total_tok}, "
                            f"configured_max_tokens={cfg_max}, "
                            f"inferred_effective_budget={inferred_budget}. "
                            f"Prompt was {len(user_prompt)} chars."
                        )

                    raise LLMSelectorError(
                        error_type=error_type,
                        message=message,
                        llm_meta=LLMMeta(
                            model=self._model,
                            endpoint=self._endpoint,
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            total_tokens=total_tok,
                            finish_reason="length",
                            max_tokens=cfg_max,
                            raw_output_snippet=content_raw[:500],
                        ),
                    )

                content = content_raw
                meta = LLMMeta(
                    model=self._model,
                    endpoint=self._endpoint,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                    finish_reason=finish_reason,
                )
                return content, meta

            except (RuntimeError, LLMSelectorError):
                raise  # don't swallow length-truncation errors
            except Exception:
                if attempt < self._config.llm_max_retries:
                    time.sleep(self._config.llm_backoff_seconds[attempt])
                else:
                    raise
        return "", LLMMeta(model=self._model, endpoint=self._endpoint)


class AnthropicSelector:
    def __init__(self, config: JDParseV3Config,
                 model: str = "claude-haiku-4-5-20251001"):
        self._config = config
        self._model = model

    def select(self, jd_raw: str, chunks: list[JDChunk],
               candidates: list[SkillCandidate]) -> SelectorOutput:
        if self._config.skill_sections_only:
            jd_text = "\n".join(
                c.text for c in chunks
                if c.section_label in ("skills", "requirements", "qualifications")
            ) or jd_raw
        else:
            jd_text = jd_raw
        jd_text = jd_text[:self._config.jd_max_chars]

        menu_lines = []
        for c in candidates:
            line = f"- {c.skill_id}: {c.preferred_label}"
            if c.alt_labels:
                line += f" (aka {', '.join(c.alt_labels)})"
            if self._config.include_candidate_descriptions and c.description:
                line += f" — {c.description}"
            menu_lines.append(line)
        menu = "\n".join(menu_lines)

        user_prompt = f"JD:\n{jd_text}\n\nCANDIDATE SKILL MENU (valid skill_ids):\n{menu}"
        prompt_chars = len(user_prompt)

        import anthropic
        client = anthropic.Anthropic()

        for retry in range(self._config.selector_max_retries + 2):
            try:
                msg = client.messages.create(
                    model=self._model,
                    max_tokens=self._config.max_tokens,
                    temperature=self._config.selector_temperature,
                    system=_SELECTOR_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                text_blocks = [b for b in msg.content if hasattr(b, "text")]
                raw = "".join(b.text for b in text_blocks)

                stop_reason = getattr(msg, "stop_reason", "end_turn")
                if stop_reason == "max_tokens":
                    raise LLMSelectorError(
                        error_type="failed_length_truncation",
                        message=(
                            f"LLM response truncated (stop_reason=max_tokens). "
                            f"Prompt was {prompt_chars} chars."
                        ),
                        llm_meta=LLMMeta(
                            model=self._model,
                            endpoint="anthropic",
                            prompt_tokens=msg.usage.input_tokens if hasattr(msg, "usage") else 0,
                            completion_tokens=msg.usage.output_tokens if hasattr(msg, "usage") else 0,
                            total_tokens=(msg.usage.input_tokens + msg.usage.output_tokens)
                                if hasattr(msg, "usage") else 0,
                            finish_reason="max_tokens",
                            max_tokens=self._config.max_tokens,
                            raw_output_snippet=raw[:500] if raw else "",
                        ),
                    )

                meta = LLMMeta(
                    model=self._model,
                    endpoint="anthropic",
                    prompt_tokens=msg.usage.input_tokens if hasattr(msg, "usage") else 0,
                    completion_tokens=msg.usage.output_tokens if hasattr(msg, "usage") else 0,
                    total_tokens=(msg.usage.input_tokens + msg.usage.output_tokens)
                        if hasattr(msg, "usage") else 0,
                    finish_reason=stop_reason,
                    prompt_chars=prompt_chars,
                    candidate_count=len(candidates),
                    retry_count=retry,
                )
                parsed = _parse_selector_json(raw, jd_raw)
                if parsed is not None:
                    parsed.llm_meta = meta
                    return parsed
            except (RuntimeError, LLMSelectorError):
                raise
            except Exception:
                time.sleep(0.5)
        return SelectorOutput(llm_meta=LLMMeta(
            model=self._model, endpoint="anthropic",
            candidate_count=len(candidates), prompt_chars=prompt_chars,
            retry_count=self._config.selector_max_retries + 1,
        ))
