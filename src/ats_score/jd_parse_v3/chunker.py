from __future__ import annotations

import re
from typing import Literal, Protocol, cast

from ats_score.jd_parse_v3.models import JDChunk

_SECTION_PATTERNS = [
    (re.compile(r"(?:SKILLS?\s*(?:&|AND)?\s*(?:REQUIREMENTS?|QUALIFICATIONS?)?)"
                r"|(?:REQUIRED|MUST\s+HAVE)"
                r"|(?:TECHNICAL\s+SKILLS?)"
                r"|(?:WHAT\s+YOU(?:'LL)?\s+BRING)", re.IGNORECASE), "skills"),
    (re.compile(r"(?:PREFERRED|NICE\s+TO\s+HAVE|BONUS|DESIRED|GOOD\s+TO\s+HAVE)", re.IGNORECASE), "skills"),
    (re.compile(r"(?:RESPONSIBILIT|WHAT\s+YOU(?:'LL)?\s+DO|THE\s+ROLE|YOUR\s+ROLE|ABOUT\s+THE\s+JOB)", re.IGNORECASE), "responsibilities"),
    (re.compile(r"(?:ABOUT\s+(?:US|THE\s+TEAM|THE\s+COMPANY)|WHO\s+WE\s+ARE|OUR\s+MISSION)", re.IGNORECASE), "about"),
    (re.compile(r"(?:QUALIFICATIONS)", re.IGNORECASE), "qualifications"),
    (re.compile(r"(?:EDUCATION|DEGREE|BACHELOR|MASTER|PHD)", re.IGNORECASE), "qualifications"),
]


class Chunker(Protocol):
    def chunk(self, jd_raw: str) -> list[JDChunk]: ...


class RegexChunker:
    def chunk(self, jd_raw: str) -> list[JDChunk]:
        matches: list[tuple[int, int, str]] = []  # (start, end, label)
        for pattern, label in _SECTION_PATTERNS:
            for m in pattern.finditer(jd_raw):
                matches.append((m.start(), m.end(), label))
        matches.sort()
        if not matches:
            return [JDChunk(text=jd_raw, section_label="unknown",
                           char_start=0, char_end=len(jd_raw))]

        # deduplicate: keep earliest match per position; also filter out
        # matches whose start falls inside an earlier match's span
        filtered: list[tuple[int, int, str]] = []
        for start, end, label in matches:
            if filtered and start < filtered[-1][1]:
                continue  # this match starts inside the previous match's span
            if not filtered or start >= filtered[-1][1]:
                filtered.append((start, end, label))

        chunks: list[JDChunk] = []
        for i, (pos, _end, label) in enumerate(filtered):
            next_pos = filtered[i + 1][0] if i + 1 < len(filtered) else len(jd_raw)
            chunk_text = jd_raw[pos:next_pos]
            if chunk_text.strip():
                from ats_score.jd_parse_v3.models import JDChunk as _JDChunk
                section: Literal["skills","requirements","qualifications",
                                 "responsibilities","about","unknown"] = cast(Literal["skills","requirements","qualifications","responsibilities","about","unknown"], label)
                chunks.append(_JDChunk(text=chunk_text, section_label=section,
                                      char_start=pos, char_end=next_pos))
        # prepend any text before first heading
        if filtered and filtered[0][0] > 0:
            pretext = jd_raw[:filtered[0][0]]
            if pretext.strip():
                chunks.insert(0, JDChunk(text=pretext, section_label="unknown",
                                         char_start=0, char_end=filtered[0][0]))
        return chunks
