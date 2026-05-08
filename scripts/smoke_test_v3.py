#!/usr/bin/env python
"""Smoke test: run v3 pipeline on N JDs with real Supabase + local LLM."""
from __future__ import annotations

import os, sys, time
from collections import Counter
from uuid import UUID

from dotenv import load_dotenv; load_dotenv()
from supabase import create_client

from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
from ats_score.jd_parse_v3.chunker import RegexChunker
from ats_score.jd_parse_v3.embedder import LocalSTEmbedder
from ats_score.jd_parse_v3.retriever import HybridRetriever
from ats_score.jd_parse_v3.selector import LLMSelector
from ats_score.jd_parse_v3.qa import EvidenceQA
from ats_score.jd_parse_v3.candidate_router import CandidateRouter
from ats_score.jd_parse_v3.config import JDParseV3Config

LIMIT = int(os.environ.get("JD_PARSE_LIMIT", "5"))
ENDPOINT = os.environ.get("JD_PARSE_ENDPOINT", "http://localhost:8080/v1/chat/completions")
SELECTOR_MODEL = os.environ.get("JD_PARSE_SELECTOR_MODEL",
    "/Users/sanchezrick/Documents/Github/models/Rithankoushik:job-parser-model-qwen")

def main():
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    db = supabase.schema("jobs")
    config = JDParseV3Config()

    print("[1] Loading ontology...")
    resp = db.table("skill_ontology").select("*").eq("is_active", True).execute()
    ontology = resp.data
    import json as _json
    for row in ontology:
        if isinstance(row.get("embedding"), str):
            row["embedding"] = _json.loads(row["embedding"])
    n_embed = sum(1 for r in ontology if r.get("embedding"))
    print(f"    {len(ontology)} active rows ({n_embed} with embeddings)")

    print(f"[2] Initializing pipeline (embedder={config.embedder_model})...")
    embedder = LocalSTEmbedder(model_name=config.embedder_model)

    # P1: check HF cache / offline mode
    ci = embedder.cache_info
    print(f"    model: {ci['model_name']}")
    print(f"    from_cache: {ci['from_cache']}  ({ci['model_dir']})")
    if os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        print("    TRANSFORMERS_OFFLINE=1 — will fail if model not cached locally")
        if not ci["from_cache"]:
            print("    FATAL: model not cached locally, aborting")
            sys.exit(1)
    try:
        _dummy = embedder.embed(["ping"])[0]
        print(f"    embedder OK — dim={len(_dummy)}")
    except Exception as e:
        print(f"    embedder FAIL: {e}")
        sys.exit(1)

    retriever = HybridRetriever(
        ontology=ontology, embedder=embedder,
        lexical_top_k=50,
        semantic_top_k=50,
        final_top_k=15,  # P1: reduced for smoke
    )
    pipeline = JDParseV3Pipeline(
        chunker=RegexChunker(), embedder=embedder, retriever=retriever,
        selector=LLMSelector(endpoint=ENDPOINT, config=config, model=SELECTOR_MODEL),
        qa=EvidenceQA(embedder=embedder, config=config),
        router=CandidateRouter(db_client=db, embedder=embedder, config=config),
        writer=None, config=config,
    )

    print(f"[3] Config: final_top_k={config.final_top_k}, selector_max_candidates={config.selector_max_candidates}")
    print(f"    jd_max_chars={config.jd_max_chars}, skill_sections_only={config.skill_sections_only}")
    print(f"    selector_temperature={config.selector_temperature}, top_p={config.selector_top_p}")

    print("[4] Fetching jobs...")
    jobs = db.table("jobs").select("id,job_description").not_.is_("job_description", "null").limit(LIMIT).execute().data
    print(f"    {len(jobs)} jobs")

    print(f"[5] Parsing ({LIMIT} JDs)...")

    # Clean old rows for these jobs to avoid UNIQUE (job_id, attempt_count) conflict
    job_ids = [j["id"] for j in jobs]
    db.table("jd_skills_v3").delete().in_("job_id", job_ids).execute()
    print(f"    cleaned {len(job_ids)} old jd_skills_v3 rows")

    status_counts = Counter()
    token_totals: dict[str, int] = {"prompt": 0, "completion": 0, "total": 0}
    t0 = time.monotonic()

    for i, j in enumerate(jobs, 1):
        jd_raw = j["job_description"]
        job_id = UUID(j["id"])
        result = pipeline.parse(jd_raw, job_id, None,
                               "bootstrap-1", SELECTOR_MODEL, config.embedder_model)
        status_counts[result.status] += 1

        # Read selector_meta from qa_report
        sel_meta = result.qa_report.get("selector_meta") if result.qa_report else None

        # Write to DB
        row = result.model_dump(mode="json")
        row["id"] = str(row["id"])
        row["job_id"] = str(row["job_id"])
        try:
            db.table("jd_skills_v3").upsert(row).execute()
            db_ok = "+"
        except Exception as exc:
            db_ok = str(exc)[:40]

        picked_n = len(result.required_skill_ids)
        dropped_n = len(result.qa_report.get("dropped_picked", []))
        cand_n = len(result.qa_report.get("dropped_new_candidates", []))
        timings = result.qa_report.get("stage_timings_ms", {})
        ret_ms = timings.get("retrieve", 0)
        sel_ms = timings.get("select", 0)

        # P0: token/log line
        token_line = ""
        if sel_meta:
            pt = sel_meta.get("prompt_tokens", 0)
            ct = sel_meta.get("completion_tokens", 0)
            tt = sel_meta.get("total_tokens", 0)
            fr = sel_meta.get("finish_reason", "?")
            pc = sel_meta.get("prompt_chars", 0)
            cc = sel_meta.get("candidate_count", 0)
            rc = sel_meta.get("retry_count", 0)
            token_totals["prompt"] += pt
            token_totals["completion"] += ct
            token_totals["total"] += tt
            token_line = f"tok(in={pt} out={ct} tot={tt}) fr={fr} pch={pc} cc={cc} retry={rc} | "

        flag = ""
        if result.status == "failed_endpoint":
            ed = result.error_detail
            flag = f'{ed.get("error_type","")}: {ed.get("message","")}'[:80]

        print(f"  [{i:2d}/{len(jobs)}] {result.status:20s} | "
              f"{token_line}"
              f"ret={ret_ms:.0f}ms sel={sel_ms:.0f}ms | "
              f"picked={picked_n:2d} dropped={dropped_n:2d} cand={cand_n:2d} | "
              f"DB={db_ok} {flag}")
        if picked_n > 0:
            labels = []
            for sid in result.required_skill_ids[:6]:
                ont = next((r for r in ontology if r["skill_id"] == sid), None)
                labels.append(ont["preferred_label"] if ont else sid)
            print(f"          {labels}")

    elapsed = time.monotonic() - t0
    print(f"\n[6] Done in {elapsed:.0f}s ({elapsed/len(jobs):.1f}s/job)")
    print(f"     Token totals: prompt={token_totals['prompt']} completion={token_totals['completion']} total={token_totals['total']}")
    for s, n in status_counts.most_common():
        print(f"    {s}: {n}")


if __name__ == "__main__":
    main()
