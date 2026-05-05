from __future__ import annotations

from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

from ats_score.schemas import LayerScore


class Encoder(Protocol):
    def encode(self, texts: list[str], **kwargs) -> np.ndarray: ...


class SemanticLayer:
    """Layer 2: semantic embedding matching via cosine similarity."""

    DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or self.DEFAULT_MODEL
        self._encoder: Encoder | None = None

    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self._model_name)
        return self._encoder

    def set_encoder(self, encoder: Encoder) -> None:
        self._encoder = encoder

    def score(self, resume_text: str, jd_text: str) -> LayerScore:
        if not resume_text.strip() or not jd_text.strip():
            return LayerScore(score=0.0, details={"error": "empty_input"})

        embeddings = self.encoder.encode(
            [resume_text, jd_text], normalize_embeddings=True
        )
        sim = float(np.dot(embeddings[0], embeddings[1]))
        score = round(max(0.0, sim), 4)

        return LayerScore(
            score=score,
            details={"model": self._model_name, "similarity": score},
        )

    def score_batch(self, resume_texts: list[str], jd_text: str) -> list[LayerScore]:
        if not jd_text.strip():
            return [
                LayerScore(score=0.0, details={"error": "empty_jd"})
                for _ in resume_texts
            ]

        jd_embedding = self.encoder.encode(
            [jd_text], normalize_embeddings=True
        )[0]

        resume_embeddings = self.encoder.encode(
            resume_texts, normalize_embeddings=True
        )
        similarities = np.dot(resume_embeddings, jd_embedding)

        return [
            LayerScore(
                score=round(max(0.0, float(s)), 4),
                details={"model": self._model_name},
            )
            for s in similarities
        ]
