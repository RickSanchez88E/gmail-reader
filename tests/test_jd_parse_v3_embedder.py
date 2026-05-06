from __future__ import annotations

import pytest


class MockEmbedder:
    """Deterministic embedder for tests."""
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


class TestEmbedderContract:
    def embedder(self):
        return MockEmbedder(dim=384)

    def test_dim_property(self):
        e = self.embedder()
        assert e.dim == 384

    def test_batch_preserves_order_and_dim(self):
        e = self.embedder()
        texts = ["Python", "Docker", "Kubernetes"]
        vecs = e.embed(texts)
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)
        assert vecs[0] != vecs[1]

    def test_empty_input(self):
        e = self.embedder()
        assert e.embed([]) == []
