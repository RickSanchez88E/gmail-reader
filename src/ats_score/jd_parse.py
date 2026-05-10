from __future__ import annotations

import collections.abc
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

from ats_score.schemas import JobDescription


_VALID_STATUSES = frozenset({
    "ok",
    "error",
    "failed_schema",
    "failed_qa",
    "failed_endpoint",
})


class JDStructured(BaseModel):
    """Parsed structured output from the fine-tuned JD parser endpoint."""

    id: UUID
    job_id: UUID
    job_title: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_years_experience: int | None = None
    education_level: str | None = None
    jd_raw: str
    jd_hash: str
    schema_version: str = "1"
    parser_version: str = "1"
    status: str = "ok"
    error_detail: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # v2 raw requirement fields (populated by LLM, then normalized)
    raw_required_requirements: list[str] = Field(default_factory=list)
    raw_preferred_requirements: list[str] = Field(default_factory=list)
    raw_education_requirements: list[str] = Field(default_factory=list)
    raw_soft_skill_requirements: list[str] = Field(default_factory=list)
    raw_domain_requirements: list[str] = Field(default_factory=list)

    @field_validator("status")
    @classmethod
    def _validate_status(cls, v: str) -> str:
        if v not in _VALID_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_STATUSES)}, got {v!r}"
            )
        return v


_JD_PARSE_SYSTEM_PROMPT = (
    "You extract structured fields from job descriptions. "
    "Return ONLY valid JSON with these fields:\n"
    '  "job_title": the job title,\n'
    '  "required_skills": list of required skills,\n'
    '  "preferred_skills": list of preferred/nice-to-have skills,\n'
    '  "min_years_experience": minimum years of experience (integer or null),\n'
    '  "education_level": required education level (string or null).\n'
    "No markdown, no explanation, only valid JSON."
)

_JD_PARSE_SYSTEM_PROMPT_V2 = (
    "You extract SKILL AND REQUIREMENT phrases from the Skills, Requirements, "
    "Qualifications, or Must-have sections of job descriptions. "
    "You MUST NOT include responsibilities, company mission, benefits, "
    "\"what you will do\", \"about the team\", or generic sentences.\n\n"
    "Each phrase MUST be a NOUN PHRASE related to a specific skill, tool, "
    "technology, education level, domain knowledge, or years of experience. "
    "Do NOT output phrases starting with action verbs like build, maintain, "
    "develop, help, collaborate, lead, support, manage, design, implement, "
    "deliver, drive, or create.\n\n"
    "Return ONLY valid JSON with these fields:\n"
    '  "job_title": the job title,\n'
    '  "raw_required_requirements": list of raw required requirement phrases (noun phrases only),\n'
    '  "raw_preferred_requirements": list of raw preferred requirement phrases (noun phrases only),\n'
    '  "raw_education_requirements": list of education requirements,\n'
    '  "raw_soft_skill_requirements": list of soft skill requirements,\n'
    '  "raw_domain_requirements": list of domain/industry requirements,\n'
    '  "min_years_experience": minimum years of experience (integer or null),\n'
    '  "education_level": required education level (string or null).\n'
    "No markdown, no explanation, only valid JSON."
)

# Stopwords that should never appear as skill names
_SKILL_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "in", "of", "to", "for", "and", "or", "with",
    "is", "are", "be", "will", "you", "we", "our", "have", "has",
    "this", "that", "these", "those", "on", "at", "by", "as", "from",
    "it", "its", "about", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "nor", "not", "only", "own",
    "same", "so", "then", "too", "very", "just", "but", "if", "while",
    "also", "up", "out", "per", "etc", "your", "my", "can", "one",
    "re", "who", "what", "why", "how", "when", "where", "which",
    "able", "use", "used", "using", "like", "well", "good", "new",
    "work", "working", "knowledge", "experience", "skill", "skills",
    "higher", "lower", "owned",
})

# Verb stems suggesting a sentence rather than a skill name
_SENTENCE_VERBS: frozenset[str] = frozenset({
    "work", "works", "working", "worked",
    "manage", "manages", "managed", "managing",
    "lead", "leads", "led", "leading",
    "build", "builds", "built", "building",
    "develop", "develops", "developed", "developing",
    "create", "creates", "created", "creating",
    "design", "designs", "designed", "designing",
    "implement", "implements", "implemented", "implementing",
    "support", "supports", "supported", "supporting",
    "maintain", "maintains", "maintained", "maintaining",
    "collaborate", "collaborates", "collaborated", "collaborating",
    "communicate", "communicates", "communicated", "communicating",
    "understand", "understands", "understood",
    "demonstrate", "demonstrates", "demonstrated", "demonstrating",
    "ensure", "ensures", "ensured", "ensuring",
    "provide", "provides", "provided", "providing",
    "participate", "participates", "participated", "participating",
    "help", "helps", "helped", "helping",
    "drive", "drives", "driven", "driving",
    "own", "owns", "owned", "owning",
})

# Canonical skill name dedup — same concept, many forms
_SKILL_CANONICAL: dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "k8s": "kubernetes",
    "cicd": "ci/cd",
    "js": "javascript",
    "ts": "typescript",
}

# Short technical tokens that are valid skills despite being < 3 chars
_SHORT_TECH_TOKENS: frozenset[str] = frozenset({
    "c", "r", "go",
    "c#", "c++",
    "ai", "ml", "dl", "nlp",
    "ui", "ux", "qa",
})

# Aliases: skill_name_lower → list of surface forms that should match in JD text
# Used in QA hallucination check so "cybersecurity" matches JD text "cyber security"
_SKILL_ALIASES: dict[str, list[str]] = {
    "cybersecurity": ["cyber security", "cyber-security"],
    "ci/cd": ["cicd", "ci cd", "ci-cd"],
    "node.js": ["nodejs", "node js"],
    "c++": ["cpp"],
    "c#": ["csharp", "c sharp"],
}

_MAX_SKILL_LENGTH = 80

# Maximum length for a raw requirement before normalization (longer = sentence, not skill)
_MAX_RAW_REQUIREMENT_LENGTH = 80

# Mission/company phrases that indicate the requirement is not a skill
_MISSION_PHRASES: frozenset[str] = frozenset({
    "mission", "millions of people", "the world", "customers", "users",
    "company", "our team", "our mission",
})

# Action verbs indicating a responsibility/sentence, not a skill name
# Includes gerund (-ing) and base forms
_ACTION_VERB_PREFIXES: tuple[str, ...] = (
    "build ", "builds ", "built ", "building ",
    "maintain ", "maintains ", "maintained ", "maintaining ",
    "develop ", "develops ", "developed ", "developing ",
    "help ", "helps ", "helped ", "helping ",
    "collaborate ", "collaborates ", "collaborated ", "collaborating ",
    "lead ", "leads ", "led ", "leading ",
    "support ", "supports ", "supported ", "supporting ",
    "manage ", "manages ", "managed ", "managing ",
    "design ", "designs ", "designed ", "designing ",
    "implement ", "implements ", "implemented ", "implementing ",
    "deliver ", "delivers ", "delivered ", "delivering ",
    "create ", "creates ", "created ", "creating ",
    "drive ", "drives ", "driven ", "driving ",
    "own ", "owns ", "owned ", "owning ",
    "provide ", "provides ", "provided ", "providing ",
    "ensure ", "ensures ", "ensured ", "ensuring ",
    "serve ", "serves ", "served ", "serving ",
)


def _strip_parenthetical(name: str) -> str:
    """Remove parenthetical content from a skill name e.g. 'React (hooks)' -> 'React'."""
    return re.sub(r"\s*\([^)]*\)", "", name).strip()


def _is_sentence_like(name: str) -> bool:
    """Heuristic: starts with a sentence verb and has 4+ words = sentence, not a skill."""
    words = name.strip().split()
    if len(words) < 4:
        return False
    first_lower = words[0].lower().strip(".,;:!?")
    return first_lower in _SENTENCE_VERBS


def validate_parsed_skills(
    skills: list[str],
    jd_raw: str,
) -> tuple[list[str], list[str]]:
    """Validate and clean a list of parsed skill names.

    Returns (cleaned_skills, error_messages) where cleaned_skills are
    deduplicated, validated skill names suitable for use in scoring.
    """
    jd_lower = jd_raw.lower()
    cleaned: list[str] = []
    errors: list[str] = []
    seen_canonical: set[str] = set()

    for raw_skill in skills:
        # Step 1: Strip parenthetical content
        skill = _strip_parenthetical(raw_skill).strip()
        if not skill:
            continue

        # Step 2: Check length
        if len(skill) > _MAX_SKILL_LENGTH:
            errors.append(f"skill too long ({len(skill)} chars): {skill[:50]}...")
            continue

        # Step 3: Reject sentence-like skills
        if _is_sentence_like(skill):
            errors.append(f"sentence-like skill rejected: {skill[:60]}")
            continue

        # Step 4: Reject stopword-only or stopword-dominated skills
        #         A skill whose words are ALL stopwords is not a real skill.
        skill_lower = skill.lower().strip()
        if skill_lower in _SKILL_STOPWORDS:
            errors.append(f"stopword skill rejected: {skill}")
            continue
        # Also reject multi-word skills where every word is a stopword
        skill_words = skill_lower.split()
        if len(skill_words) > 1 and all(w in _SKILL_STOPWORDS for w in skill_words):
            errors.append(f"stopword-only skill rejected: {skill}")
            continue

        # Step 5: Check hallucination — at least one word from the skill
        #         should appear in the raw JD text. Multiple strategies:
        #         a) Content words (>=3 chars or short tech tokens)
        #         b) Canonical expansion (ai → artificial intelligence)
        #         c) Alias matching (cybersecurity → cyber security)
        #         d) The whole skill itself (for 1-2 char tech like "ai")
        skill_check = skill.lower()
        expanded = _SKILL_CANONICAL.get(skill_check, skill_check)
        words = [w.strip(".,;:!?()[]") for w in re.findall(r"[A-Za-z0-9+#.]+", skill)]
        # a) Content words — expanded short-tech-token whitelist
        content_words = [w for w in words if len(w) >= 3 or w.lower() in _SHORT_TECH_TOKENS]
        word_in_jd = any(w.lower() in jd_lower for w in content_words)
        # b) Canonical expansion
        canonical_in_jd = expanded in jd_lower
        # c) Alias matching (e.g. cybersecurity → cyber security)
        alias_match = False
        skill_lower = skill.lower()
        if skill_lower in _SKILL_ALIASES:
            for alias in _SKILL_ALIASES[skill_lower]:
                if alias in jd_lower:
                    alias_match = True
                    break
        # d) Whole-skill substring (for short tokens like "ai" that appear in JD)
        whole_skill_in_jd = skill_lower in jd_lower

        if not (word_in_jd or canonical_in_jd or alias_match or whole_skill_in_jd):
            errors.append(f"skill not found in jd_raw: {skill}")
            continue

        # Step 6: Canonical dedup — use canonical form if available
        canonical = _SKILL_CANONICAL.get(skill.lower(), skill)
        canonical_lower = canonical.lower()
        if canonical_lower in seen_canonical:
            continue
        seen_canonical.add(canonical_lower)
        cleaned.append(canonical)

    return cleaned, errors


# Leading adjectives that may appear before a raw requirement
_LEADING_ADJECTIVES: tuple[str, ...] = (
    "strong", "solid", "proven", "extensive", "deep",
    "good", "excellent", "proven", "practical", "solid",
)

# Prefixes that should be stripped from raw requirement phrases
_SKILL_PREFIXES: tuple[str, ...] = (
    r"experience with",
    r"understanding of",
    r"knowledge of",
    r"familiarity with",
    r"exposure to",
    r"proficiency in",
    r"proficient in",
    r"competence in",
    r"competency in",
    r"expertise in",
    r"skills in",
    r"background in",
    r"expert in",
    r"mastery of",
    r"command of",
)

# Trailing suffixes to strip: e.g. "Python development experience" → "Python"
_SKILL_SUFFIX_RE = re.compile(
    r"\s+(?:development|programming|engineering|coding)\s+experience$",
    re.IGNORECASE,
)

# Phrases that are not technical/domain skills and should be dropped
_EXCLUDED_PHRASES: frozenset[str] = frozenset({
    # soft skills
    "communication skills",
    "verbal communication",
    "written communication",
    "teamwork",
    "team player",
    "collaboration",
    "leadership",
    "problem solving",
    "critical thinking",
    "time management",
    "willingness to learn",
    "attention to detail",
    "detail oriented",
    "self motivated",
    "self starter",
    "interpersonal skills",
    "organizational skills",
    "adaptability",
    "flexibility",
    "multitasking",
    "work ethic",
    "positive attitude",
    # degree/education
    "bachelor",
    "master",
    "phd",
    "doctorate",
    "degree",
    "bs",
    "ba",
    "ms",
    "mba",
    "bsc",
    "msc",
    # generic
    "strong work ethic",
})

# Regex to split combined skills on ", and", ",", "/", or " / "
_SKILL_SPLIT_RE = re.compile(r"(?:,\s*and\s+|\s*/\s*|,\s*)")


def _strip_prefixes(phrase: str) -> str:
    """Remove leading qualifier prefixes like 'experience with'."""
    lower = phrase.lower().strip()
    # Strip leading adjectives FIRST (e.g. "Strong experience with Python")
    for adj in _LEADING_ADJECTIVES:
        if lower.startswith(adj + " "):
            phrase = phrase[len(adj):].strip()
            lower = phrase.lower()
            break  # strip one adjective layer only
    # Strip known prefixes
    for prefix in _SKILL_PREFIXES:
        if lower.startswith(prefix):
            return phrase[len(prefix):].strip()
    return phrase.strip()


def _is_excluded(phrase: str) -> bool:
    """Return True if the phrase is a soft skill, degree, or other excluded category."""
    lower = phrase.lower().strip()
    for excluded in _EXCLUDED_PHRASES:
        # Use word-boundary match to avoid false positives like "algorithms" containing "ms"
        if re.search(rf"\b{re.escape(excluded)}\b", lower):
            return True
    return False


def normalize_requirement_to_skills(raw_requirements: list[str]) -> list[str]:
    """Convert raw requirement phrases into atomic, normalized skill tokens.

    Steps:
      1. Strip trailing suffixes ("development experience", etc.).
      2. Strip qualifier prefixes ("experience with", etc.).
      3. Split combined skills on ",", "/", " and ".
      4. Drop excluded phrases (soft skills, degrees).
      5. Normalize and deduplicate.
    """
    seen: set[str] = set()
    atomic: list[str] = []

    for raw in raw_requirements:
        # Step 0: drop overly long requirements (sentences, not skills)
        if len(raw) > _MAX_RAW_REQUIREMENT_LENGTH:
            continue

        # Step 0b: drop mission/company phrases
        raw_lower = raw.lower()
        if any(phrase in raw_lower for phrase in _MISSION_PHRASES):
            continue

        # Step 0c: drop action-verb prefixes (responsibilities, not skills)
        raw_stripped = raw.strip()
        raw_stripped_lower = raw_stripped.lower()
        if any(raw_stripped_lower.startswith(prefix) for prefix in _ACTION_VERB_PREFIXES):
            continue

        # Step 1: strip trailing suffixes FIRST
        stripped = _SKILL_SUFFIX_RE.sub("", raw).strip()
        if not stripped:
            continue

        # Step 2: strip prefixes
        stripped = _strip_prefixes(stripped)
        if not stripped:
            continue

        # Step 3: split combined skills
        parts = [p.strip() for p in _SKILL_SPLIT_RE.split(stripped) if p.strip()]
        if not parts:
            parts = [stripped]

        for part in parts:
            clean = part.strip()
            if not clean:
                continue

            # Drop excluded phrases
            if _is_excluded(clean):
                continue

            # Drop if too short
            if len(clean) < 2:
                continue

            # Normalize to lowercase for dedup
            key = clean.lower()
            if key in seen:
                continue

            # Containment dedup: if "python" already exists, drop "python programming"
            # Use token-prefix matching so "sql" does NOT match inside "nosql"
            key_tokens = key.split()
            skip_key = False
            to_remove: list[str] = []
            for existing in seen:
                existing_tokens = existing.split()
                # existing is a prefix of key (e.g. existing="python", key="python programming")
                if (
                    len(existing_tokens) < len(key_tokens)
                    and key_tokens[: len(existing_tokens)] == existing_tokens
                ):
                    skip_key = True
                    break
                # key is a prefix of existing (e.g. key="python", existing="python programming")
                if (
                    len(key_tokens) < len(existing_tokens)
                    and existing_tokens[: len(key_tokens)] == key_tokens
                ):
                    to_remove.append(existing)

            if skip_key:
                continue
            for r in to_remove:
                seen.remove(r)
                atomic.remove(r)

            seen.add(key)
            atomic.append(key)

    return atomic


_TRANSIENT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

_RETRY_MAX = int(os.environ.get("JD_PARSE_RETRY_MAX", "2"))
_RETRY_BACKOFF_BASE = float(os.environ.get("JD_PARSE_RETRY_BACKOFF", "1.0"))


def _request_with_retry(
    req: urllib.request.Request,
    timeout: int,
) -> tuple[int, bytes]:
    """Send HTTP request with bounded retries for transient failures.

    Only retries on network-level errors and HTTP 5xx.
    Returns (status, body_bytes).
    """
    last_exc: Exception | None = None
    for attempt in range(_RETRY_MAX + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                if resp.status < 500:
                    return (resp.status, body)
                if attempt < _RETRY_MAX:
                    time.sleep(_RETRY_BACKOFF_BASE * (2 ** attempt))
                    continue
                return (resp.status, body)
        except _TRANSIENT_EXCEPTIONS as exc:
            last_exc = exc
            if attempt < _RETRY_MAX:
                time.sleep(_RETRY_BACKOFF_BASE * (2 ** attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _extract_json_from_text(text: str) -> dict | None:
    """Extract a JSON object from LLM response text (handles markdown code blocks
    and trailing chain-of-thought text)."""
    import re

    # 1. Try ```json ... ``` block first (lazy match)
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 2. Try first complete JSON object — find first '{', then try parsing
    #    progressively from each subsequent '}' until one succeeds.
    start = text.find("{")
    if start >= 0:
        idx = start
        depth = 0
        for i in range(start, min(start + 10000, len(text))):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        pass
            if depth == 0 and i > start:
                break

    return None


def parse_jd(
    jd_raw: str,
    endpoint: str | None = None,
    model: str = "qwen3-jd-parser.gguf",
    timeout: int = 90,
    parser_version: str = "1",
) -> JDStructured:
    """Send raw JD text to an OpenAI-compatible LLM parse endpoint and return structured result.

    Args:
        jd_raw: Raw job description text.
        endpoint: Base URL (e.g. ``http://host:8091``). Falls back to env var
                  ``JD_PARSE_ENDPOINT`` if not provided.
        model: Model name to use for the chat completion.
        timeout: Request timeout in seconds.
        parser_version: "1" for legacy skill-based parsing, "2" for raw-requirement
            normalization pipeline.

    Returns:
        JDStructured with status='ok' on success, or a failure status.
    """
    if endpoint is None:
        endpoint = os.environ.get("JD_PARSE_ENDPOINT", "")

    jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()[:16]

    system_prompt = (
        _JD_PARSE_SYSTEM_PROMPT_V2 if parser_version == "2" else _JD_PARSE_SYSTEM_PROMPT
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": jd_raw},
    ]
    body = json.dumps({"model": model, "messages": messages}).encode("utf-8")
    req = urllib.request.Request(
        url=f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        status, raw_body = _request_with_retry(req, timeout)
        if status != 200:
            return JDStructured(
                id=uuid4(),
                job_id=uuid4(),
                jd_raw=jd_raw,
                jd_hash=jd_hash,
                parser_version=parser_version,
                status="failed_endpoint",
                error_detail=f"HTTP {status}: {raw_body.decode('utf-8', errors='replace')[:200]}",
            )
        chat_response = json.loads(raw_body.decode("utf-8"))
    except Exception as exc:
        return JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw=jd_raw,
            jd_hash=jd_hash,
            parser_version=parser_version,
            status="failed_endpoint",
            error_detail=f"{type(exc).__name__}: {exc}",
        )

    # Check truncation before extracting content
    try:
        choice = chat_response["choices"][0]
        finish_reason = choice.get("finish_reason", "unknown")
        content = choice["message"]["content"]
    except (KeyError, IndexError) as exc:
        return JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw=jd_raw,
            jd_hash=jd_hash,
            parser_version=parser_version,
            status="failed_schema",
            error_detail=f"unexpected chat response format: {exc}",
        )

    # Reject truncated responses before attempting JSON parse
    if finish_reason == "length":
        return JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw=jd_raw,
            jd_hash=jd_hash,
            parser_version=parser_version,
            status="failed_endpoint",
            error_detail="finish_reason=length: LLM response was truncated",
        )

    # Parse JSON from LLM response
    parsed = _extract_json_from_text(content)
    if parsed is None:
        return JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw=jd_raw,
            jd_hash=jd_hash,
            parser_version=parser_version,
            status="failed_schema",
            error_detail=f"could not extract JSON from LLM response: {content[:300]}",
        )

    # Type coercion for LLM output quirks
    if not isinstance(parsed, dict):
        return JDStructured(
            id=uuid4(), job_id=uuid4(), jd_raw=jd_raw, jd_hash=jd_hash,
            parser_version=parser_version,
            status="failed_schema",
            error_detail=f"LLM returned {type(parsed).__name__}, expected dict",
        )

    raw_years = parsed.get("min_years_experience")
    if isinstance(raw_years, str):
        # Extract first integer from string like "5" or "5+" or "5 years"
        years_match = re.search(r"(\d+)", raw_years)
        min_years_experience = int(years_match.group(1)) if years_match else None
    else:
        min_years_experience = raw_years  # None or int

    # ---- v2 pipeline: raw requirements → deterministic normalization ----
    if parser_version == "2":
        raw_req = [r for r in parsed.get("raw_required_requirements", []) if isinstance(r, str)]
        raw_pref = [r for r in parsed.get("raw_preferred_requirements", []) if isinstance(r, str)]
        raw_edu = [r for r in parsed.get("raw_education_requirements", []) if isinstance(r, str)]
        raw_soft = [r for r in parsed.get("raw_soft_skill_requirements", []) if isinstance(r, str)]
        raw_dom = [r for r in parsed.get("raw_domain_requirements", []) if isinstance(r, str)]

        required_skills = normalize_requirement_to_skills(raw_req + raw_dom)
        preferred_skills = normalize_requirement_to_skills(raw_pref)

        result = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            job_title=parsed.get("job_title", ""),
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            min_years_experience=min_years_experience,
            education_level=parsed.get("education_level"),
            jd_raw=jd_raw,
            jd_hash=jd_hash,
            parser_version=parser_version,
            status="ok",
            raw_required_requirements=raw_req,
            raw_preferred_requirements=raw_pref,
            raw_education_requirements=raw_edu,
            raw_soft_skill_requirements=raw_soft,
            raw_domain_requirements=raw_dom,
        )

        # Blocking QA gate: failed rows are stored but excluded from scoring.
        all_skills = result.required_skills + result.preferred_skills
        cleaned, qa_errors = validate_parsed_skills(all_skills, jd_raw)
        if qa_errors:
            cleaned_set = set(s.lower() for s in cleaned)
            result.required_skills = [s for s in result.required_skills if s.lower() in cleaned_set]
            result.preferred_skills = [s for s in result.preferred_skills if s.lower() in cleaned_set]
            result.status = "failed_qa"
            # Include raw requirement sources for debug traceability
            raw_sources = (raw_req + raw_dom + raw_pref)[:5]
            raw_trace = f" [raw: {raw_sources!r}]" if raw_sources else ""
            result.error_detail = "; ".join(qa_errors[:10]) + raw_trace

        return result

    # ---- v1 pipeline: legacy direct skill extraction ----
    result = JDStructured(
        id=uuid4(),
        job_id=uuid4(),
        job_title=parsed.get("job_title", ""),
        required_skills=parsed.get("required_skills", []),
        preferred_skills=parsed.get("preferred_skills", []),
        min_years_experience=min_years_experience,
        education_level=parsed.get("education_level"),
        jd_raw=jd_raw,
        jd_hash=jd_hash,
        parser_version=parser_version,
        status="ok",
    )

    # QA gate: validate skills
    all_skills = result.required_skills + result.preferred_skills
    cleaned, qa_errors = validate_parsed_skills(all_skills, jd_raw)
    if qa_errors:
        cleaned_set = set(s.lower() for s in cleaned)
        r_skills = [s for s in result.required_skills if s.lower() in cleaned_set]
        p_skills = [s for s in result.preferred_skills if s.lower() in cleaned_set]
        result.required_skills = r_skills
        result.preferred_skills = p_skills
        result.status = "failed_qa"
        result.error_detail = "; ".join(qa_errors[:10])

    return result


def _parse_single(args: tuple) -> JDStructured:
    """Helper for concurrent batch parsing: unwrap args and call parse_jd."""
    jd_raw, job_id, endpoint, model, timeout, parser_version = args
    result = parse_jd(
        jd_raw,
        endpoint=endpoint,
        model=model,
        timeout=timeout,
        parser_version=parser_version,
    )
    result.job_id = job_id
    return result


def batch_parse(
    jobs: list[tuple[str, UUID]],
    endpoint: str | None = None,
    model: str = "qwen3-jd-parser.gguf",
    timeout: int = 90,
    max_workers: int | None = None,
    progress_callback: collections.abc.Callable[[int, int, JDStructured], None] | None = None,
    parser_version: str = "1",
) -> list[JDStructured]:
    """Parse multiple job descriptions with bounded concurrency.

    Args:
        jobs: List of (raw_text, job_id) tuples.
        endpoint: Parse endpoint URL (defaults to ``JD_PARSE_ENDPOINT`` env var).
        model: Model name for chat completion.
        timeout: Request timeout in seconds.
        max_workers: Max concurrent requests. Defaults to
                     ``JD_PARSE_CONCURRENCY`` env var (default 2).
        progress_callback: Optional ``fn(idx, total, result)`` called as each
                           job completes. ``idx`` is 1-based.

    Returns:
        List of JDStructured results in the same order as input.
    """
    if endpoint is None:
        endpoint = os.environ.get("JD_PARSE_ENDPOINT", "")
    if max_workers is None:
        max_workers = int(os.environ.get("JD_PARSE_CONCURRENCY", "2"))
    if timeout is None:
        timeout = int(os.environ.get("JD_PARSE_TIMEOUT_SECONDS", "90"))

    args_list = [
        (jd_raw, job_id, endpoint, model, timeout, parser_version)
        for jd_raw, job_id in jobs
    ]

    results: list[JDStructured] = [None] * len(args_list)  # type: ignore[list-item]
    done_count = 0
    total = len(args_list)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_parse_single, args): idx
            for idx, args in enumerate(args_list)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                jd_raw, job_id, *_ = args_list[idx]
                jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()[:16]
                results[idx] = JDStructured(
                    id=uuid4(),
                    job_id=job_id,
                    jd_raw=jd_raw,
                    jd_hash=jd_hash,
                    parser_version=parser_version,
                    status="failed_endpoint",
                    error_detail=str(exc),
                )
            done_count += 1
            if progress_callback:
                progress_callback(done_count, total, results[idx])

    return results


def jd_structured_to_job_description(parsed: JDStructured) -> JobDescription:
    """Convert a validated structured JD into the existing JobDescription schema.

    Populates ``raw_text``, ``job_title``, ``required_skills``, and
    ``preferred_skills`` from the parsed output.
    """
    return JobDescription(
        raw_text=parsed.jd_raw,
        job_title=parsed.job_title,
        required_skills=list(parsed.required_skills),
        preferred_skills=list(parsed.preferred_skills),
    )
