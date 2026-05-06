from __future__ import annotations

from ats_score.jd_parse_v3.models import JDChunk


class TestRegexChunker:
    def chunk(self, jd_raw: str) -> list[JDChunk]:
        from ats_score.jd_parse_v3.chunker import RegexChunker
        return RegexChunker().chunk(jd_raw)

    def test_extracts_skills_section(self):
        jd = "SKILLS\nPython, Docker\n\nQUALIFICATIONS\n5+ years experience."
        chunks = self.chunk(jd)
        labels = {c.section_label for c in chunks}
        assert "skills" in labels
        assert "qualifications" in labels

    def test_skills_chunk_contains_right_text(self):
        jd = "SKILLS & REQUIREMENTS\nPython, Docker, Kubernetes\n\nABOUT US\nWe are great."
        chunks = self.chunk(jd)
        skills = [c for c in chunks if c.section_label == "skills"]
        assert len(skills) >= 1
        assert "Python" in skills[0].text

    def test_char_offsets_are_valid(self):
        jd = "Requirements:\n- TypeScript\n- React"
        chunks = self.chunk(jd)
        for c in chunks:
            assert jd[c.char_start:c.char_end] == c.text

    def test_no_headings_falls_back_to_unknown(self):
        jd = "Just a paragraph about a job. No section headings at all."
        chunks = self.chunk(jd)
        assert len(chunks) == 1
        assert chunks[0].section_label == "unknown"
        assert chunks[0].text == jd

    def test_must_have_nice_to_have_recognized(self):
        jd = "Must Have:\nPython\n\nNice to Have:\nDocker"
        chunks = self.chunk(jd)
        labels = {c.section_label for c in chunks}
        assert "requirements" in labels or "skills" in labels

    def test_offsets_valid_with_section_whitespace(self):
        jd = "SKILLS\nPython, Docker\n\nQUALIFICATIONS\n5+ years experience."
        chunks = self.chunk(jd)
        for c in chunks:
            assert jd[c.char_start:c.char_end] == c.text, (
                f"offset mismatch for chunk {c.section_label!r}: "
                f"expected {jd[c.char_start:c.char_end]!r}, got {c.text!r}"
            )
