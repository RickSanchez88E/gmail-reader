from __future__ import annotations

from pydantic import BaseModel


class JDParseV3Config(BaseModel):
    # retriever
    lexical_top_k: int = 100
    semantic_top_k: int = 100
    final_top_k: int = 50
    rrf_k_constant: int = 60
    # selector
    selector_max_retries: int = 1
    invalid_item_max_ratio: float = 0.5
    # qa
    altlabel_window_chars: int = 50
    evidence_irrelevant_embedding_min: float = 0.70
    low_signal_sections: set[str] = {"about", "responsibilities", "unknown"}
    # candidate router
    duplicate_cosine_threshold: float = 0.92
    promotion_distinct_jd_count_min: int = 3
    # embedder
    embedder_model: str = "BAAI/bge-small-en-v1.5"
    # selector prompt knobs
    selector_max_candidates: int = 8
    jd_max_chars: int = 3000
    skill_sections_only: bool = True
    include_candidate_descriptions: bool = False
    selector_temperature: float = 0.0
    selector_top_p: float = 1.0
    # endpoint
    llm_max_retries: int = 3
    llm_backoff_seconds: list[float] = [1.0, 3.0, 9.0]
    max_tokens: int = 4096
    # version fingerprints
    qa_config_version: str = "v1"
    selector_config_version: str = "v5"
