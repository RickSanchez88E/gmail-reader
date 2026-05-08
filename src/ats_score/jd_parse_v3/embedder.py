from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class MockEmbedder:
    """Deterministic embedder for tests only."""
    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            vec = [((h[i % len(h)] / 255.0) * 2 - 1) for i in range(self.dim)]
            out.append(vec)
        return out


class LocalSTEmbedder:
    _MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name or self._MODEL_NAME
        self._model = SentenceTransformer(self.model_name)
        self.dim = self._model.get_embedding_dimension()

    @property
    def cache_info(self) -> dict:
        """Return model path info for diagnostics."""
        import os
        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        model_dir = os.path.join(hf_home, "hub", f"models--{self.model_name.replace('/', '--')}")
        return {
            "model_name": self.model_name,
            "hf_home": hf_home,
            "model_dir": model_dir,
            "from_cache": os.path.isdir(model_dir),
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]
