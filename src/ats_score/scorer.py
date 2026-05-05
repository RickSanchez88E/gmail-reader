from __future__ import annotations

from ats_score.layers.jobtitle import JobTitleLayer
from ats_score.layers.keyword import KeywordLayer
from ats_score.layers.semantic import SemanticLayer
from ats_score.schemas import AtsScore, JobDescription, LayerScore, Resume


class AtsScorer:
    """Three-layer ATS resume scoring engine.

    Layer 1: BM25S keyword matching (Taleo-style)
    Layer 2: BGE semantic embedding matching (Workday/Greenhouse-style)
    Layer 3: JobBERT-v3 job title normalization
    """

    def __init__(
        self,
        weights: tuple[float, float, float] = (0.35, 0.45, 0.20),
    ):
        w1, w2, w3 = weights
        total = w1 + w2 + w3
        self._weights = (w1 / total, w2 / total, w3 / total)

        self._keyword = KeywordLayer()
        self._semantic = SemanticLayer()
        self._jobtitle = JobTitleLayer()

    def score(self, resume: Resume, jd: JobDescription) -> AtsScore:
        kw = self._keyword.score(resume.raw_text, jd.raw_text)
        sem = self._semantic.score(resume.raw_text, jd.raw_text)

        resume_titles = resume.job_titles or self._extract_titles(resume.raw_text)
        jd_title = jd.job_title or self._extract_first_title(jd.raw_text)
        jt = self._jobtitle.score(resume_titles, jd_title)

        final = round(
            self._weights[0] * kw.score
            + self._weights[1] * sem.score
            + self._weights[2] * jt.score,
            4,
        )

        flags = self._detect_risks(kw, sem, jt)

        return AtsScore(keyword=kw, semantic=sem, jobtitle=jt, final_score=final, risk_flags=flags)

    def score_batch(
        self, resumes: list[Resume], jd: JobDescription
    ) -> list[AtsScore]:
        resume_texts = [r.raw_text for r in resumes]
        kw_batch = self._keyword.score_batch(resume_texts, jd.raw_text)
        sem_batch = self._semantic.score_batch(resume_texts, jd.raw_text)

        # Build kw map by resume_index
        kw_by_idx: dict[int, LayerScore] = {}
        for kw in kw_batch:
            idx = kw.details.get("resume_index", 0)
            kw_by_idx[idx] = kw

        jd_title = jd.job_title or self._extract_first_title(jd.raw_text)

        results: list[AtsScore] = []
        for i, resume in enumerate(resumes):
            kw = kw_by_idx.get(i) or kw_batch[i] if i < len(kw_batch) else LayerScore(score=0.0)
            sem = sem_batch[i] if i < len(sem_batch) else LayerScore(score=0.0)

            titles = resume.job_titles or self._extract_titles(resume.raw_text)
            jt = self._jobtitle.score(titles, jd_title)

            final = round(
                self._weights[0] * kw.score
                + self._weights[1] * sem.score
                + self._weights[2] * jt.score,
                4,
            )

            flags = self._detect_risks(kw, sem, jt)
            results.append(AtsScore(keyword=kw, semantic=sem, jobtitle=jt, final_score=final, risk_flags=flags))

        return results

    def _detect_risks(
        self, kw: LayerScore, sem: LayerScore, jt: LayerScore
    ) -> list[str]:
        flags: list[str] = []
        if kw.score > 0.6 and sem.score < 0.3:
            flags.append("keyword_stuffing_detected")
        if jt.score < 0.3:
            flags.append("title_mismatch")
        missing = kw.details.get("missing_keywords", [])
        jd_count = kw.details.get("jd_keyword_count", 0)
        if jd_count > 0 and len(missing) / jd_count > 0.7:
            flags.append("missing_critical_keywords")
        return flags

    @staticmethod
    def _extract_titles(text: str) -> list[str]:
        import re

        patterns = [
            r"(?:^|\n)([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,4})(?:\n|$)",
            r"(?:title|position|role)[:\s]+([A-Za-z\s]+?)(?:$|\n)",
        ]
        titles: list[str] = []
        for p in patterns:
            titles.extend(re.findall(p, text, re.MULTILINE))
        return titles[:5] or ["Unknown"]

    @staticmethod
    def _extract_first_title(text: str) -> str:
        # JD titles usually appear in the first few words or a header
        import re

        m = re.search(
            r"(?:hiring|seeking|looking\sfor)\s+(?:an?\s+)?([A-Z][A-Za-z\s]+?)(?:$|\.|\n)",
            text,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()
        first_line = text.strip().split("\n")[0]
        cleaned = re.sub(r"^.*?:\s*", "", first_line)
        return cleaned.strip()[:80]
