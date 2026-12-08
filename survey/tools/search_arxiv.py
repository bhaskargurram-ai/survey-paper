#!/usr/bin/env python3
"""Run the protocol's arXiv query blocks against the arXiv API and write a CSV.

Reads query blocks from ``protocol/queries.json`` (section 4.1 of PROTOCOL.md),
AND-s each with the category filter and a ``submittedDate`` range, pages through
results politely (default 100 per page, 3 s sleep, per arXiv API terms of use),
and writes one de-duplicated CSV with the columns

    id,title,abstract,authors,date,primary_category,url,query_blocks

``query_blocks`` lists every block that returned the record (';'-separated),
which is needed for the PRISMA "records per source/query" table.

Examples
--------
    # all blocks, 2022-01-01 .. freeze date
    python tools/search_arxiv.py --date-to 2026-12-15 -o data/raw/arxiv_2026-12-15.csv

    # one block, quick smoke test
    python tools/search_arxiv.py --blocks Q1_adaptive_retrieval --max-per-block 50 -o /tmp/q1.csv

    # ad-hoc query (bypasses queries.json blocks)
    python tools/search_arxiv.py --raw-query 'abs:"tool overuse"' -o /tmp/raw.csv

Network note: needs outbound HTTPS to export.arxiv.org.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RECORD_FIELDS, eprint, load_queries, normalize_arxiv_id, write_csv  # noqa: E402

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom",
      "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}
USER_AGENT = "survey-pipeline/1.0 (systematic review; polite 3s rate limit)"


def build_query(block: str, category_filter: str, date_from: str, date_to: str) -> str:
    d0 = date_from.replace("-", "") + "0000"
    d1 = date_to.replace("-", "") + "2359"
    parts = [f"({block})"]
    if category_filter:
        parts.append(category_filter)
    parts.append(f"submittedDate:[{d0} TO {d1}]")
    return " AND ".join(parts)


def parse_feed(xml_text: str) -> tuple[list[dict], int]:
    """Parse an arXiv Atom feed into records; returns (records, totalResults)."""
    root = ET.fromstring(xml_text)
    total_el = root.find("os:totalResults", NS)
    total = int(total_el.text) if total_el is not None and total_el.text else 0
    out = []
    for e in root.findall("a:entry", NS):
        raw_id = (e.findtext("a:id", default="", namespaces=NS) or "").strip()
        aid = normalize_arxiv_id(raw_id)
        if not aid:  # error entries have no arXiv id
            continue
        title = " ".join((e.findtext("a:title", default="", namespaces=NS) or "").split())
        abstract = " ".join((e.findtext("a:summary", default="", namespaces=NS) or "").split())
        authors = "; ".join(" ".join((a.findtext("a:name", default="", namespaces=NS) or "").split())
                            for a in e.findall("a:author", NS))
        date = (e.findtext("a:published", default="", namespaces=NS) or "")[:10]
        pc = e.find("arxiv:primary_category", NS)
        out.append({"id": aid, "title": title, "abstract": abstract, "authors": authors,
                    "date": date, "primary_category": pc.get("term") if pc is not None else "",
                    "url": f"https://arxiv.org/abs/{aid}"})
    return out, total


def fetch_block(session: requests.Session, query: str, page_size: int, max_results: int,
                sleep: float, retries: int = 4) -> list[dict]:
    records: list[dict] = []
    start = 0
    total = None
    while True:
        params = {"search_query": query, "start": start, "max_results": page_size,
                  "sortBy": "submittedDate", "sortOrder": "ascending"}
        for attempt in range(retries):
            try:
                r = session.get(API_URL, params=params, timeout=60)
                if r.status_code == 200:
                    break
                eprint(f"  HTTP {r.status_code}; retry {attempt + 1}/{retries}")
            except requests.RequestException as exc:
                eprint(f"  {type(exc).__name__}: {exc}; retry {attempt + 1}/{retries}")
            time.sleep(sleep * (attempt + 2))
        else:
            raise RuntimeError(f"arXiv API failed repeatedly at start={start}")
        page, total_reported = parse_feed(r.text)
        if total is None:
            total = min(total_reported, max_results)
            eprint(f"  totalResults={total_reported} (fetching up to {total})")
            if total_reported > max_results:
                eprint("  WARNING: block exceeds --max-per-block; split it by year (PROTOCOL 4.1)")
        records.extend(page)
        start += page_size
        # arXiv occasionally returns an empty page transiently; stop when we have enough
        if not page or start >= total:
            break
        time.sleep(sleep)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", required=True, help="output CSV path")
    ap.add_argument("--queries", default=None, help="queries.json (default: protocol/queries.json)")
    ap.add_argument("--blocks", nargs="*", default=None, help="subset of block names (default: all)")
    ap.add_argument("--raw-query", default=None, help="run this arXiv query instead of the blocks")
    ap.add_argument("--date-from", default=None, help="YYYY-MM-DD (default: queries.json date_from)")
    ap.add_argument("--date-to", default=None, help="YYYY-MM-DD freeze date (default: today)")
    ap.add_argument("--no-category-filter", action="store_true", help="drop the cs.* category filter")
    ap.add_argument("--page-size", type=int, default=100)
    ap.add_argument("--max-per-block", type=int, default=2000)
    ap.add_argument("--sleep", type=float, default=3.0, help="seconds between requests (>=3 recommended)")
    ap.add_argument("--dry-run", action="store_true", help="print the final queries and exit")
    args = ap.parse_args(argv)

    q = load_queries(args.queries) if args.queries else load_queries()
    date_from = args.date_from or q.get("date_from", "2022-01-01")
    date_to = args.date_to or q.get("date_to", "")
    if not date_to or date_to == "FREEZE_DATE":
        date_to = dt.date.today().isoformat()
    cat = "" if args.no_category_filter else q["arxiv"].get("category_filter", "")

    if args.raw_query:
        blocks = {"RAW": args.raw_query}
    else:
        blocks = q["arxiv"]["blocks"]
        if args.blocks:
            unknown = set(args.blocks) - set(blocks)
            if unknown:
                ap.error(f"unknown blocks: {sorted(unknown)}; available: {sorted(blocks)}")
            blocks = {k: v for k, v in blocks.items() if k in args.blocks}

    queries = {name: build_query(b, cat, date_from, date_to) for name, b in blocks.items()}
    if args.dry_run:
        for name, qq in queries.items():
            print(f"[{name}]\n{qq}\n")
        return 0

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    merged: dict[str, dict] = {}
    for name, query in queries.items():
        eprint(f"[{name}] {query[:120]}...")
        recs = fetch_block(session, query, args.page_size, args.max_per_block, args.sleep)
        eprint(f"[{name}] {len(recs)} records")
        for r in recs:
            if r["id"] in merged:
                merged[r["id"]]["query_blocks"] += f";{name}"
            else:
                r["query_blocks"] = name
                merged[r["id"]] = r
        time.sleep(args.sleep)

    n = write_csv(sorted(merged.values(), key=lambda r: r["date"]), args.output,
                  RECORD_FIELDS + ["query_blocks"])
    eprint(f"wrote {n} unique records to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
