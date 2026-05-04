from __future__ import annotations
import re


class SectionLayer:
    """Detect named sections by header regex, slice text from header to next header.
    Used by GreenhouseScorer only in MVP.
    """

    SECTION_PATTERNS: dict[str, str] = {
        "summary":    r"(?im)^\s*(professional\s+summary|profile|objective)\s*:?\s*$",
        "skills":     r"(?im)^\s*(skills|technical\s+skills|core\s+competenc(?:y|ies))\s*:?\s*$",
        "experience": r"(?im)^\s*(work\s+experience|professional\s+experience|employment|experience)\s*:?\s*$",
        "projects":   r"(?im)^\s*(projects|portfolio|open\s+source)\s*:?\s*$",
        "education":  r"(?im)^\s*(education|academic|certification|certifications)\s*:?\s*$",
    }

    def split(self, text: str) -> dict[str, str]:
        """Detect section headers, slice each section to next header, return non-empty sections."""
        # 1. Find all matches: for each pattern, use re.search to find the earliest match
        found: list[tuple[int, int, str]] = []  # (start, end, section_name)
        for section_name, pattern in self.SECTION_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                found.append((match.start(), match.end(), section_name))

        if not found:
            return {}

        # 2. Sort matches by start position
        found.sort(key=lambda x: x[0])

        # 3. Slice text between consecutive headers
        result: dict[str, str] = {}
        for i, (start, end, section_name) in enumerate(found):
            # Section content starts after the header line ends
            content_start = end
            # Section content ends at the start of next header (or end of text)
            if i + 1 < len(found):
                content_end = found[i + 1][0]
            else:
                content_end = len(text)

            # 4. Strip whitespace, skip empty sections
            section_text = text[content_start:content_end].strip()
            if section_text:
                result[section_name] = section_text

        # 5. Return dict[section_name, section_text]
        return result

    def detect_sections(self, text: str) -> list[str]:
        """Return ordered list of section names found in the text."""
        found: list[tuple[int, str]] = []
        for section_name, pattern in self.SECTION_PATTERNS.items():
            match = re.search(pattern, text)
            if match:
                found.append((match.start(), section_name))
        found.sort(key=lambda x: x[0])
        return [name for _, name in found]
