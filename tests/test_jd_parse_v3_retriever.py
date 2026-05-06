from __future__ import annotations

from ats_score.jd_parse_v3.embedder import MockEmbedder

_mock_embedder = MockEmbedder(dim=384)

# Mini ontology fixture for testing — embeddings pre-computed so semantic leg works
MINI_ONTOLOGY = [
    {"skill_id": "esco:py", "preferred_label": "Python", "alt_labels": ["python3", "py"],
     "description": "Python programming language",
     "embedding": _mock_embedder.embed(["Python python3 py"])[0]},
    {"skill_id": "esco:java", "preferred_label": "Java", "alt_labels": ["java8", "jdk"],
     "description": "Java programming language",
     "embedding": _mock_embedder.embed(["Java java8 jdk"])[0]},
    {"skill_id": "esco:docker", "preferred_label": "Docker", "alt_labels": ["containerization"],
     "description": "Docker container platform",
     "embedding": _mock_embedder.embed(["Docker containerization"])[0]},
    {"skill_id": "esco:js", "preferred_label": "JavaScript", "alt_labels": ["JS", "ECMAScript"],
     "description": "JavaScript programming language",
     "embedding": _mock_embedder.embed(["JavaScript JS ECMAScript"])[0]},
    {"skill_id": "esco:k8s", "preferred_label": "Kubernetes", "alt_labels": ["K8s", "kube"],
     "description": "Kubernetes orchestration",
     "embedding": _mock_embedder.embed(["Kubernetes K8s kube"])[0]},
]


class TestHybridRetriever:
    def retriever(self):
        from ats_score.jd_parse_v3.retriever import HybridRetriever
        from ats_score.jd_parse_v3.embedder import MockEmbedder
        from ats_score.jd_parse_v3.models import JDChunk, SkillCandidate
        return HybridRetriever(
            ontology=MINI_ONTOLOGY,
            embedder=MockEmbedder(dim=384),
            lexical_top_k=50,
            semantic_top_k=50,
            final_top_k=25,
        )

    def test_lexical_match_ranks_python_high(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="We need Python experience", section_label="skills",
                       char_start=0, char_end=23)
        results = r.retrieve(chunk)
        scores = {c.skill_id: c.similarity for c in results}
        assert "esco:py" in scores

    def test_returns_at_most_final_top_k(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="Python Java Docker JavaScript Kubernetes",
                       section_label="skills", char_start=0, char_end=47)
        results = r.retrieve(chunk)
        assert len(results) <= 25

    def test_empty_chunk_returns_empty(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="", section_label="skills", char_start=0, char_end=0)
        assert r.retrieve(chunk) == []

    def test_each_result_has_retrieval_signals(self):
        from ats_score.jd_parse_v3.models import JDChunk
        r = self.retriever()
        chunk = JDChunk(text="Docker", section_label="skills", char_start=0, char_end=6)
        results = r.retrieve(chunk)
        for c in results:
            assert "rrf_score" in c.retrieval_signals
