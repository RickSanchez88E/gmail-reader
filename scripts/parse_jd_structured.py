#!/usr/bin/env python
"""Batch parse all job descriptions via the fine-tuned JD parser endpoint.

Fetches jobs with descriptions from Supabase, checks the cache in
``jobs.jd_structured`` by (job_id, jd_hash, schema_version, parser_version),
sends only uncached JDs to the LLM endpoint, applies a QA gate, and upserts
results into ``jobs.jd_structured``.
"""

import hashlib
import os
import sys
import time
from collections import Counter

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

from ats_score.jd_parse import JDStructured, batch_parse

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
JD_PARSE_ENDPOINT = os.environ.get("JD_PARSE_ENDPOINT", "")
JD_PARSE_CONCURRENCY = int(os.environ.get("JD_PARSE_CONCURRENCY", "2"))
JD_PARSE_TIMEOUT = int(os.environ.get("JD_PARSE_TIMEOUT_SECONDS", "90"))
TARGET_SCHEMA = os.environ.get("JD_PARSE_SCHEMA", "jobs")
TARGET_TABLE = os.environ.get("JD_PARSE_TABLE", "jd_structured")

SCHEMA_VERSION = os.environ.get("JD_PARSE_SCHEMA_VERSION", "1")
PARSER_VERSION = os.environ.get("JD_PARSE_PARSER_VERSION", "2")
JD_PARSE_LIMIT = int(os.environ.get("JD_PARSE_LIMIT", "0"))


def fetch_existing_cache(
    db_client,
) -> dict[tuple[str, str, str, str], str]:
    """Query target table and build cache key → id mapping.

    Key is (job_id, jd_hash, schema_version, parser_version).
    Paginates to handle >1000 rows.
    """
    table = f"{TARGET_SCHEMA}.{TARGET_TABLE}"
    PAGE_SIZE = 1000
    all_rows: list[dict] = []
    offset = 0
    try:
        while True:
            resp = (
                db_client.table(TARGET_TABLE)
                .select("job_id, jd_hash, schema_version, parser_version, id")
                .range(offset, offset + PAGE_SIZE - 1)
                .execute()
            )
            rows = resp.data or []
            all_rows.extend(rows)
            if len(rows) < PAGE_SIZE:
                break
            offset += PAGE_SIZE
    except Exception as exc:
        print(f"  WARNING: cannot query {table}: {exc}")
        print(f"  Will attempt to create table on first insert.")
        return {}

    cache: dict[tuple[str, str, str, str], str] = {}
    for row in all_rows:
        key = (
            str(row["job_id"]),
            row.get("jd_hash", ""),
            row.get("schema_version", ""),
            row.get("parser_version", ""),
        )
        cache[key] = row["id"]
    return cache


def _warn_version_mismatch(
    cache: dict[tuple[str, str, str, str], str],
    current_schema: str,
    current_parser: str,
) -> None:
    """Print warning if cache contains rows with older schema/parser versions
    that will not be matched by the current run."""
    older: set[tuple[str, str, str]] = set()
    for (_job_id, jd_hash, schema_ver, parser_ver) in cache:
        if schema_ver != current_schema or parser_ver != current_parser:
            older.add((str(_job_id) if _job_id else "", jd_hash or "", schema_ver))
    if older:
        print(f"  WARNING: {len(older)} cached rows have older schema_version or parser_version")
        print(f"  Current: schema_version={current_schema}, parser_version={current_parser}")
        print(f"  These will be re-parsed and written as new rows.")


def upsert_parsed(db_client, result: JDStructured) -> bool:
    """Upsert one parsed JD into the target table.

    Conflict key is (job_id, jd_hash, schema_version, parser_version).
    Returns True on success.
    """
    try:
        data = result.model_dump(mode="json")
        # Convert UUID fields to strings for PostgREST
        data["id"] = str(data["id"])
        data["job_id"] = str(data["job_id"])
        db_client.table(TARGET_TABLE).upsert(
            data,
            on_conflict="job_id,jd_hash,schema_version,parser_version",
        ).execute()
        return True
    except Exception as exc:
        print(f"  UPSERT ERROR (job_id={result.job_id}): {exc}")
        return False


def main():
    print("=" * 60)
    print("JD Structured Batch Parser (hardened)")
    print("=" * 60)

    if not JD_PARSE_ENDPOINT:
        print("ERROR: JD_PARSE_ENDPOINT not set in .env")
        sys.exit(1)

    target = f"{TARGET_SCHEMA}.{TARGET_TABLE}"
    print(f"\n  Target table:  {target}")
    print(f"  Endpoint:      {JD_PARSE_ENDPOINT}")
    print(f"  Concurrency:   {JD_PARSE_CONCURRENCY}")
    print(f"  Timeout:       {JD_PARSE_TIMEOUT}s")
    print(f"  Schema vers:   {SCHEMA_VERSION}")
    print(f"  Parser vers:   {PARSER_VERSION}")
    print(f"  Limit:         {JD_PARSE_LIMIT or 'unlimited'}")

    # 1. Connect
    print(f"\n[1] Connecting to Supabase...")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    jobs_client = supabase.schema("jobs")
    target_client = supabase.schema(TARGET_SCHEMA)

    # 2. Fetch jobs with descriptions (paginated — Supabase defaults to 1000/page)
    print("\n[2] Fetching jobs with descriptions...")
    PAGE_SIZE = 1000
    all_job_rows: list[dict] = []
    offset = 0
    while True:
        page = (
            jobs_client.table("jobs")
            .select("id, job_title, job_description")
            .not_.is_("job_description", "null")
            .order("created_at")
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        rows = page.data or []
        all_job_rows.extend(rows)
        if len(rows) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
        print(f"  ...fetched {len(all_job_rows)} so far")
    jobs = [
        j for j in all_job_rows
        if j.get("job_description") and len(j["job_description"].strip()) > 50
    ]
    print(f"  got {len(jobs)} jobs")

    if not jobs:
        print("  No jobs with descriptions found.")
        sys.exit(0)

    # 3. Build parse inputs, pre-compute jd_hash, check cache
    print(f"\n[3] Checking cache ({target})...")
    cache = fetch_existing_cache(target_client)
    print(f"  cached rows: {len(cache)}")

    _warn_version_mismatch(cache, SCHEMA_VERSION, PARSER_VERSION)

    to_parse: list[tuple[str, str]] = []  # (jd_raw, job_id_str)
    cached_count = 0
    for job in jobs:
        jd_raw = job["job_description"]
        job_id = job["id"]
        jd_hash = hashlib.sha256(jd_raw.encode()).hexdigest()[:16]
        cache_key = (str(job_id), jd_hash, SCHEMA_VERSION, PARSER_VERSION)
        if cache_key in cache:
            cached_count += 1
        else:
            to_parse.append((jd_raw, job_id))

    print(f"  {cached_count} cached (skipped)")
    print(f"  {len(to_parse)} to parse")

    # Apply JD_PARSE_LIMIT after cache filtering
    if JD_PARSE_LIMIT > 0 and len(to_parse) > JD_PARSE_LIMIT:
        print(f"  JD_PARSE_LIMIT={JD_PARSE_LIMIT} — trimming {len(to_parse)} → {JD_PARSE_LIMIT}")
        to_parse = to_parse[:JD_PARSE_LIMIT]

    if not to_parse:
        print("\n  All jobs already cached. Nothing to parse.")
        print(f"\n{'=' * 60}")
        print(f"Total: {len(jobs)}, cached: {cached_count}, parsed: 0")
        return

    # 4. Parse with real-time progress
    print(f"\n[4] Parsing {len(to_parse)} JDs...")
    t_start = time.time()
    progress_counter: Counter[str] = Counter()
    LOG_INTERVAL = max(1, int(os.environ.get("JD_PARSE_LOG_INTERVAL", "10")))

    from uuid import UUID

    def _on_progress(idx: int, total: int, result):  # noqa
        elapsed = time.time() - t_start
        progress_counter[result.status] += 1
        status_icon = {"ok": "✓", "failed_qa": "⚠", "failed_schema": "✗", "failed_endpoint": "✗"}.get(result.status, "?")
        job_title = result.job_title[:30] if result.job_title else "?"
        detail = result.error_detail[:50] if result.error_detail else ""
        print(f"  [{idx:>4d}/{total}] {status_icon} {result.status:17s} | {job_title:30s} | {detail}")

        if idx % LOG_INTERVAL == 0 or idx == total:
            ok_c = progress_counter.get("ok", 0)
            qa_c = progress_counter.get("failed_qa", 0)
            sc_c = progress_counter.get("failed_schema", 0)
            ep_c = progress_counter.get("failed_endpoint", 0)
            rate = idx / elapsed if elapsed > 0 else 0
            eta = (total - idx) / rate if rate > 0 else 0
            print(f"  ─ [{idx:>4d}/{total}] {elapsed:4.0f}s  rate={rate:.1f}/s  eta={eta:.0f}s  "
                  f"ok={ok_c}  qa={qa_c}  schema={sc_c}  endpoint={ep_c}")

    try:
        parsed_results = batch_parse(
            [(raw, UUID(str(jid))) for raw, jid in to_parse],
            endpoint=JD_PARSE_ENDPOINT,
            max_workers=JD_PARSE_CONCURRENCY,
            timeout=JD_PARSE_TIMEOUT,
            parser_version=PARSER_VERSION,
            progress_callback=_on_progress,
        )
    except KeyboardInterrupt:
        print("\n  Interrupted. In-flight requests may have been lost.")
        print("  Rerun the script; cached rows will be skipped.")
        sys.exit(1)

    elapsed = time.time() - t_start
    print(f"\n  Parse completed in {elapsed:.0f}s")

    # 5. Count by status
    status_counts: Counter[str] = Counter()
    qa_failures: list[JDStructured] = []
    endpoint_failures: list[JDStructured] = []
    schema_failures: list[JDStructured] = []
    ok_results: list[JDStructured] = []

    for r in parsed_results:
        status_counts[r.status] += 1
        if r.status == "ok":
            ok_results.append(r)
        elif r.status == "failed_qa":
            qa_failures.append(r)
        elif r.status == "failed_endpoint":
            endpoint_failures.append(r)
        elif r.status == "failed_schema":
            schema_failures.append(r)

    # Set version fields on all results
    for r in parsed_results:
        r.schema_version = SCHEMA_VERSION
        r.parser_version = PARSER_VERSION

    # 6. Upsert to target table
    print(f"\n[5] Upserting to {target}...")
    inserted = 0
    upsert_errors = 0

    for result in parsed_results:
        if upsert_parsed(target_client, result):
            inserted += 1
        else:
            upsert_errors += 1

    print(f"  DB upserts:                    {inserted}")
    if upsert_errors:
        print(f"  Upsert errors:                 {upsert_errors}")

    # 7. Detailed summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    total_attempted = len(to_parse)
    print(f"  Total jobs with descriptions:  {len(jobs)}")
    print(f"  Cached (skipped before parse): {cached_count}")
    print(f"  Attempted parse:               {total_attempted}")
    print(f"  ├─ Parsed OK:                  {status_counts.get('ok', 0)}")
    print(f"  ├─ Failed QA:                  {status_counts.get('failed_qa', 0)}")
    print(f"  ├─ Failed endpoint:            {status_counts.get('failed_endpoint', 0)}")
    print(f"  └─ Failed schema:              {status_counts.get('failed_schema', 0)}")
    print(f"  DB upserts:                    {inserted} (all statuses)")

    # QA failure details (first 5)
    if qa_failures:
        print(f"\n  QA failures (first 5):")
        for r in qa_failures[:5]:
            print(f"    job_id={r.job_id}: {r.error_detail[:120]}")

    # Endpoint failure details (first 5)
    if endpoint_failures:
        print(f"\n  Endpoint errors (first 5):")
        for r in endpoint_failures[:5]:
            print(f"    job_id={r.job_id}: {r.error_detail[:120]}")

    # Schema failure details (first 5)
    if schema_failures:
        print(f"\n  Schema failures (first 5):")
        for r in schema_failures[:5]:
            print(f"    job_id={r.job_id}: {r.error_detail[:120]}")

    total = len(jobs)
    total_after = cached_count + len(ok_results)
    print(f"\n  Ready for scoring: {total_after}/{total} "
          f"({total_after/total*100:.1f}%)")


if __name__ == "__main__":
    main()
