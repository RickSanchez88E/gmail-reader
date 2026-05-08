#!/usr/bin/env python
"""Batch parse JDs through the v3 taxonomy-anchored pipeline.

Writes to jobs.jd_skills_v3. Does NOT touch jd_structured (v1/v2).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import UUID

from dotenv import load_dotenv

load_dotenv()

from ats_score.jd_parse_v3.pipeline import JDParseV3Pipeline
from ats_score.jd_parse_v3.chunker import RegexChunker
from ats_score.jd_parse_v3.embedder import LocalSTEmbedder
from ats_score.jd_parse_v3.retriever import HybridRetriever
from ats_score.jd_parse_v3.selector import LLMSelector
from ats_score.jd_parse_v3.qa import EvidenceQA
from ats_score.jd_parse_v3.candidate_router import CandidateRouter
from ats_score.jd_parse_v3.config import JDParseV3Config
from ats_score.jd_parse_v3.cache import create_jd_parse_client, check_cache, next_attempt_count

# JD_PARSE_LLM_ENDPOINT takes precedence; JD_PARSE_ENDPOINT is legacy fallback
JD_PARSE_ENDPOINT = os.environ.get(
    "JD_PARSE_LLM_ENDPOINT",
    os.environ.get("JD_PARSE_ENDPOINT", "http://localhost:8091/v1/chat/completions"),
)
JD_PARSE_CONCURRENCY = int(os.environ.get("JD_PARSE_CONCURRENCY", "2"))
JD_PARSE_MAX_TOKENS = int(os.environ.get("JD_PARSE_MAX_TOKENS", "4096"))
ONTOLOGY_VERSION = os.environ.get("ONTOLOGY_VERSION", "esco:1.2.0")
SELECTOR_MODEL = os.environ.get("SELECTOR_MODEL", "qwen3-jd-parser.gguf")
EMBEDDER_MODEL = os.environ.get("EMBEDDER_MODEL", "BAAI/bge-small-en-v1.5")


def main():
    parser = argparse.ArgumentParser(description="Batch parse JDs through v3 pipeline")
    parser.add_argument("--limit", type=int, default=0, help="Max JDs to parse (0=all)")
    parser.add_argument("--write", action="store_true", help="Write results to DB")
    parser.add_argument("--metrics", action="store_true", help="Print token/timing metrics")
    args = parser.parse_args()

    limit = args.limit or int(os.environ.get("JD_PARSE_LIMIT", "0"))

    db = create_jd_parse_client()
    config = JDParseV3Config(max_tokens=JD_PARSE_MAX_TOKENS)

    print("[1] Loading ontology from jobs.skill_ontology...")
    resp = db.table("skill_ontology").select("*").eq("is_active", True).execute()
    ontology = resp.data
    print(f"    {len(ontology)} active rows")

    print(f"[2] Initializing pipeline (selector_model={SELECTOR_MODEL}, embedder={EMBEDDER_MODEL})...")
    embedder = LocalSTEmbedder(model_name=EMBEDDER_MODEL)
    retriever = HybridRetriever(
        ontology=ontology, embedder=embedder,
        lexical_top_k=config.lexical_top_k,
        semantic_top_k=config.semantic_top_k,
        final_top_k=config.final_top_k,
    )
    pipeline = JDParseV3Pipeline(
        chunker=RegexChunker(), embedder=embedder, retriever=retriever,
        selector=LLMSelector(endpoint=JD_PARSE_ENDPOINT, config=config, model=SELECTOR_MODEL),
        qa=EvidenceQA(embedder=embedder, config=config),
        router=CandidateRouter(db_client=db, embedder=embedder, config=config),
        writer=None, config=config,
    )

    print("[3] Fetching jobs...")
    jobs_q = db.table("jobs").select("id,job_description").not_.is_("job_description", "null")
    if limit > 0:
        jobs_q = jobs_q.limit(limit)
    jobs = jobs_q.execute().data
    print(f"    {len(jobs)} jobs")

    # Pre-check cache: count how many will be skipped
    skipped = 0
    to_parse = []
    for j in jobs:
        jd_raw = j.get("job_description") or ""
        jd_hash = __import__("hashlib").sha256(jd_raw.encode()).hexdigest()
        cached = check_cache(db, str(j["id"]),
                           qa_config_version=config.qa_config_version,
                           selector_config_version=config.selector_config_version,
                           ontology_version=ONTOLOGY_VERSION,
                           selector_model=SELECTOR_MODEL,
                           embedder_model=EMBEDDER_MODEL)
        if cached is not None:
            skipped += 1
        else:
            to_parse.append(j)

    print(f"    cached (skipped): {skipped}, to parse: {len(to_parse)}")
    jobs = to_parse

    if not jobs:
        print("\n[Done] Nothing to parse.")
        return

    print(f"[4] Parsing {len(jobs)} JDs...")
    status_counts = Counter()
    token_totals = {"prompt": 0, "completion": 0, "total": 0}
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=JD_PARSE_CONCURRENCY) as ex:
        futures = {}
        for j in jobs:
            fut = ex.submit(
                pipeline.parse, j["job_description"], UUID(j["id"]), None,
                ONTOLOGY_VERSION, SELECTOR_MODEL, EMBEDDER_MODEL,
            )
            futures[fut] = j["id"]

        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            status_counts[result.status] += 1
            n_skills = len(result.required_skill_ids)

            sel_meta = result.qa_report.get("selector_meta") if result.qa_report else None

            token_str = ""
            if args.metrics and sel_meta:
                pt = sel_meta.get("prompt_tokens", 0)
                ct = sel_meta.get("completion_tokens", 0)
                tt = sel_meta.get("total_tokens", 0)
                fr = sel_meta.get("finish_reason", "?")
                token_totals["prompt"] += pt
                token_totals["completion"] += ct
                token_totals["total"] += tt
                token_str = f"tok(in={pt} out={ct}) fr={fr} | "

            print(f"  [{i}/{len(jobs)}] {result.status:20s} | {token_str}"
                  f"skills={n_skills}")

            if args.write:
                row = result.model_dump(mode="json")
                row["id"] = str(row["id"])
                row["job_id"] = str(row["job_id"])
                row["attempt_count"] = next_attempt_count(db, str(result.job_id))
                try:
                    db.table("jd_skills_v3").upsert(row).execute()
                except Exception as exc:
                    print(f"    WARNING: DB write failed: {exc}")

    elapsed = time.monotonic() - t0
    print(f"\n[5] Done in {elapsed:.0f}s ({elapsed/len(jobs):.1f}s/job)")
    if args.metrics:
        print(f"    Token totals: prompt={token_totals['prompt']} "
              f"completion={token_totals['completion']} total={token_totals['total']}")
    for s, n in status_counts.most_common():
        print(f"    {s}: {n}")
    if skipped:
        print(f"    skipped (cached): {skipped}")


if __name__ == "__main__":
    main()
