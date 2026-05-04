from __future__ import annotations

from pathlib import Path


def extract_text(file_path: str | Path) -> str:
    """Extract raw text from a PDF or DOCX file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _from_pdf(path)
    if suffix == ".docx":
        return _from_docx(path)
    raise ValueError(f"Unsupported file format: {suffix}. Use .pdf or .docx")


def _from_pdf(path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        parts = [p.extract_text() or "" for p in pdf.pages]
    return "\n".join(parts)


def _from_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_job_titles(text: str) -> list[str]:
    """Extract candidate job titles from resume text using regex heuristics."""
    import re

    titles: list[str] = []

    # First line of a resume is often the current/most recent job title
    first_line = text.strip().split("\n")[0].strip()
    if 3 < len(first_line) < 80 and not first_line.lower().startswith(("the ", "a ", "an ")):
        titles.append(first_line)

    # Experience section lines: "Company Inc, 2020-2023" with title on preceding line
    exp_pattern = r"^([A-Z][a-z]+(?: +[A-Z][a-z]+){0,4}),.*\d{4}"
    for m in re.finditer(exp_pattern, text, re.MULTILINE):
        title = m.group(1).strip()
        if title not in titles:
            titles.append(title)

    # Explicit labels: "Title: Senior Developer"
    label_pattern = r"(?:Job\s*)?(?:Title|Position|Role)[:\s]+([A-Z][A-Za-z\s]+?)(?:$|\n)"
    for m in re.finditer(label_pattern, text, re.MULTILINE):
        title = m.group(1).strip()
        if title not in titles:
            titles.append(title)

    return titles[:5]


def extract_keywords(text: str) -> dict[str, list[str]]:
    """Extract required and preferred keywords from job description text.

    Uses regex section detection + term frequency only (no LLM).
    Returns {"required": [...], "preferred": [...]}.
    """
    import re

    STOPWORDS = {
        "the", "a", "an", "in", "of", "to", "for", "and", "or", "with",
        "is", "are", "be", "will", "you", "we", "our", "have", "has",
        "this", "that", "these", "those", "on", "at", "by", "as", "from",
        "it", "its", "about", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "nor", "not", "only", "own",
        "same", "so", "then", "too", "very", "just", "but", "if", "while",
        "also", "up", "out", "per", "etc",
    }

    MAX_REQUIRED = 50
    MAX_PREFERRED = 30

    def _tokenize(segment: str) -> list[str]:
        """Lowercase, strip punctuation, remove stopwords, min 2 chars."""
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-_+#.]*", segment)
        result = []
        for t in tokens:
            cleaned = t.lower().strip("-_")
            if len(cleaned) >= 2 and cleaned not in STOPWORDS:
                result.append(cleaned)
        return result

    # Patterns that mark the start of required / preferred sections
    REQUIRED_PATTERN = re.compile(
        r"(?:required[:\s]|requirements[:\s]|must\s*have[:\s]|must-have[:\s]|"
        r"essential[:\s]|you\s+will\s+need[:\s]|qualifications[:\s])",
        re.IGNORECASE,
    )
    PREFERRED_PATTERN = re.compile(
        r"(?:preferred[:\s]|nice\s+to\s+have[:\s]|nice-to-have[:\s]|bonus[:\s]|"
        r"plus[:\s]|desired[:\s]|ideally[:\s]|advantageous[:\s])",
        re.IGNORECASE,
    )

    # Split text into labelled segments
    # Strategy: find all section-header positions, then extract content between them
    lines = text.split("\n")

    required_tokens: list[str] = []
    preferred_tokens: list[str] = []
    found_sections = False

    current_section: str | None = None
    buffer: list[str] = []

    def _flush_buffer(section: str, buf: list[str]) -> None:
        nonlocal required_tokens, preferred_tokens
        content = " ".join(buf)
        tokens = _tokenize(content)
        if section == "required":
            required_tokens.extend(tokens)
        elif section == "preferred":
            preferred_tokens.extend(tokens)

    for line in lines:
        if REQUIRED_PATTERN.search(line):
            if current_section and buffer:
                _flush_buffer(current_section, buffer)
            found_sections = True
            current_section = "required"
            # Include content on same line after the marker
            remainder = REQUIRED_PATTERN.sub("", line, count=1)
            buffer = [remainder] if remainder.strip() else []
        elif PREFERRED_PATTERN.search(line):
            if current_section and buffer:
                _flush_buffer(current_section, buffer)
            found_sections = True
            current_section = "preferred"
            remainder = PREFERRED_PATTERN.sub("", line, count=1)
            buffer = [remainder] if remainder.strip() else []
        else:
            if current_section:
                buffer.append(line)

    # Flush final buffer
    if current_section and buffer:
        _flush_buffer(current_section, buffer)

    if not found_sections:
        # Fallback: term frequency across whole text
        all_tokens = _tokenize(text)
        freq: dict[str, int] = {}
        for t in all_tokens:
            freq[t] = freq.get(t, 0) + 1
        required_tokens = [t for t, c in freq.items() if c >= 2]
        preferred_tokens = []

    # Deduplicate while preserving order; preferred cannot repeat required
    seen: set[str] = set()
    deduped_required: list[str] = []
    for t in required_tokens:
        if t not in seen:
            seen.add(t)
            deduped_required.append(t)

    deduped_preferred: list[str] = []
    for t in preferred_tokens:
        if t not in seen:
            seen.add(t)
            deduped_preferred.append(t)

    return {
        "required": deduped_required[:MAX_REQUIRED],
        "preferred": deduped_preferred[:MAX_PREFERRED],
    }
