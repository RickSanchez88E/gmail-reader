#!/usr/bin/env python
"""Batch parse JDs through the v3 taxonomy-anchored pipeline.

Writes to jobs.jd_skills_v3. Does NOT touch jd_structured (v1/v2).
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import UUID

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
from ats_score.jd_parse_v3.chunker import RegexChunker
from ats_score.jd_parse_v3.embedder import LocalSTEmbedder
from ats_score.jd_parse_v3.retriever import HybridRetriever
from ats_score.jd_parse_v3.selector import LLMSelector
from ats_score.jd_parse_v3.qa import EvidenceQA
from ats_score.jd_parse_v3.candidate_router import CandidateRouter
from ats_score.jd_parse_v3.config import JDParseV3Config

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
JD_PARSE_ENDPOINT = os.environ.get("JD_PARSE_ENDPOINT", "http://localhost:8091/v1/chat/completions")
JD_PARSE_LIMIT = int(os.environ.get("JD_PARSE_LIMIT", "0"))
JD_PARSE_CONCURRENCY = int(os.environ.get("JD_PARSE_CONCURRENCY", "2"))
ONTOLOGY_VERSION = os.environ.get("ONTOLOGY_VERSION", "esco:1.2.0")
SELECTOR_MODEL = os.environ.get("SELECTOR_MODEL", "qwen-jd-parse")
EMBEDDER_MODEL = os.environ.get("EMBEDDER_MODEL", "BAAI/bge-small-en-v1.5")


def main():
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    config = JDParseV3Config()

    print("[1] Loading ontology...")
    resp = supabase.table("skill_ontology").select("*").eq("is_active", True).execute()
    ontology = resp.data
    print(f"    {len(ontology)} active rows")

    print("[2] Initializing pipeline...")
    embedder = LocalSTEmbedder()
    retriever = HybridRetriever(
        ontology=ontology, embedder=embedder,
        lexical_top_k=config.lexical_top_k,
        semantic_top_k=config.semantic_top_k,
        final_top_k=config.final_top_k,
    )
    pipeline = JDParseV3Pipeline(
        chunker=RegexChunker(), embedder=embedder, retriever=retriever,
        selector=LLMSelector(endpoint=JD_PARSE_ENDPOINT, config=config),
        qa=EvidenceQA(embedder=embedder, config=config),
        router=CandidateRouter(db_client=supabase, embedder=embedder, config=config),
        writer=None, config=config,
    )

    print("[3] Fetching jobs...")
    jobs_q = supabase.table("jobs").select("id,description,company_id").not_.is_("description", "null")
    if JD_PARSE_LIMIT > 0:
        jobs_q = jobs_q.limit(JD_PARSE_LIMIT)
    jobs = jobs_q.execute().data
    print(f"    {len(jobs)} jobs")

    print("[4] Parsing...")
    status_counts = Counter()
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=JD_PARSE_CONCURRENCY) as ex:
        futures = {}
        for j in jobs:
            fut = ex.submit(
                pipeline.parse, j["description"], UUID(j["id"]),
                UUID(j["company_id"]) if j.get("company_id") else None,
                ONTOLOGY_VERSION, SELECTOR_MODEL, EMBEDDER_MODEL,
            )
            futures[fut] = j["id"]

        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            status_counts[result.status] += 1
            n_skills = len(result.required_skill_ids)
            print(f"  [{i}/{len(jobs)}] {result.status} | "
                  f"skills={n_skills}+{len(result.required_candidate_ids)}candidates")
            # Write to DB
            row = result.model_dump(mode="json")
            row["id"] = str(row["id"])
            row["job_id"] = str(row["job_id"])
            try:
                supabase.table("jd_skills_v3").upsert(row).execute()
            except Exception as exc:
                print(f"    WARNING: DB write failed: {exc}")

    elapsed = time.monotonic() - t0
    print(f"\n[5] Done in {elapsed:.0f}s")
    for s, n in status_counts.most_common():
        print(f"    {s}: {n}")


if __name__ == "__main__":
    main()
