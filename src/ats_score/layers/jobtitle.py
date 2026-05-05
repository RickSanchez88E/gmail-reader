from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from ats_score.schemas import LayerScore


class JobTitleLayer:
    """Layer 3: JobBERT-v3 job title normalization and matching."""

    DEFAULT_MODEL = "TechWolf/JobBERT-v3"

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or self.DEFAULT_MODEL
        self._encoder: SentenceTransformer | None = None

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def score(
        self, resume_titles: list[str], jd_title: str
    ) -> LayerScore:
        if not resume_titles or not jd_title.strip():
            return LayerScore(score=0.0, details={"error": "missing_title"})

        titles = [jd_title] + resume_titles
        embeddings = self.encoder.encode(titles, normalize_embeddings=True)

        jd_emb = embeddings[0]
        resume_embs = embeddings[1:]

        similarities = np.dot(resume_embs, jd_emb)
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        return LayerScore(
            score=round(max(0.0, best_score), 4),
            details={
                "model": self._model_name,
                "matched_title": resume_titles[best_idx],
                "jd_title": jd_title,
                "all_scores": {
                    t: round(float(s), 4)
                    for t, s in zip(resume_titles, similarities)
                },
            },
        )
