#!/usr/bin/env python3
"""Semantic Scholar Graph API: keyword search and citation snowballing.

Two sub-commands:

``search``   Run the protocol's boolean blocks (``protocol/queries.json`` ->
             ``semantic_scholar.blocks``) through ``/paper/search/bulk`` with a
             year range and fieldsOfStudy filter (PROTOCOL.md section 4.2).

``snowball`` Backward (references) and/or forward (citations) snowballing from
             seed paper ids (default: the 12 anchors in queries.json, or a CSV
             with an ``id`` column, e.g. the included set of the previous round).
             Optionally pre-filters candidates with the protocol's boolean blocks
             (PROTOCOL.md section 6) and drops ids already known.

Output CSV columns (superset of tools/search_arxiv.py):

    id,title,abstract,authors,date,primary_category,url,citationCount,venue,year,
    doi,s2_paper_id,query_blocks,snowball_from,relation

``id`` is the arXiv id when S2 knows one, otherwise ``DOI:<doi>`` or ``S2:<paperId>``.
``primary_category`` is filled with S2 fieldsOfStudy (arXiv categories are not exposed).

API key: set ``S2_API_KEY`` in the environment for higher rate limits
(https://www.semanticscholar.org/product/api#api-key). Without a key the shared
pool is used and 429s are retried with exponential back-off.

Examples
--------
    python tools/search_s2.py search --year 2022-2026 -o data/raw/s2_search.csv
    python tools/search_s2.py snowball --direction both --prefilter -o data/raw/s2_snowball_r1.csv
    python tools/search_s2.py snowball --seeds-csv data/included_r1.csv --known data/merged.csv \\
        --prefilter -o data/raw/s2_snowball_r2.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (RECORD_FIELDS, eprint, load_queries, normalize_arxiv_id,  # noqa: E402
                     normalize_doi, normalize_title, protocol_filter, write_csv)

API = "https://api.semanticscholar.org/graph/v1"
FIELDS = "paperId,externalIds,title,abstract,authors,publicationDate,year,venue,citationCount,url,fieldsOfStudy"
OUT_FIELDS = RECORD_FIELDS + ["citationCount", "venue", "year", "doi", "s2_paper_id",
                              "query_blocks", "snowball_from", "relation"]


class S2Client:
    def __init__(self, api_key: str | None, sleep: float, max_retries: int = 6):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "survey-pipeline/1.0 (systematic review)"
        if api_key:
            self.s.headers["x-api-key"] = api_key
        self.sleep = sleep
        self.max_retries = max_retries

    def get(self, path: str, params: dict) -> dict:
        url = f"{API}{path}"
        for attempt in range(self.max_retries):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as exc:
                eprint(f"  {type(exc).__name__}: {exc}")
                time.sleep(self.sleep * 2 ** attempt)
                continue
            if r.status_code == 200:
                time.sleep(self.sleep)
                return r.json()
            if r.status_code == 404:
                eprint(f"  404 for {path}")
                return {}
            if r.status_code in (429, 500, 502, 503, 504):
                wait = self.sleep * 2 ** (attempt + 1)
                eprint(f"  HTTP {r.status_code}; backing off {wait:.0f}s")
                time.sleep(wait)
                continue
            raise RuntimeError(f"S2 HTTP {r.status_code}: {r.text[:300]}")
        raise RuntimeError(f"S2 request failed after {self.max_retries} retries: {path}")


def to_record(p: dict) -> dict | None:
    if not p or not p.get("title"):
        return None
    ext = p.get("externalIds") or {}
    aid = normalize_arxiv_id(ext.get("ArXiv") or "")
    doi = normalize_doi(ext.get("DOI") or "")
    rid = aid or (f"DOI:{doi}" if doi else f"S2:{p.get('paperId', '')}")
    url = f"https://arxiv.org/abs/{aid}" if aid else (p.get("url") or "")
    return {
        "id": rid,
        "title": " ".join(p["title"].split()),
        "abstract": " ".join((p.get("abstract") or "").split()),
        "authors": "; ".join(a.get("name", "") for a in (p.get("authors") or [])),
        "date": p.get("publicationDate") or (str(p["year"]) if p.get("year") else ""),
        "primary_category": ";".join(p.get("fieldsOfStudy") or []),
        "url": url,
        "citationCount": p.get("citationCount", ""),
        "venue": p.get("venue") or "",
        "year": p.get("year") or "",
        "doi": doi,
        "s2_paper_id": p.get("paperId", ""),
    }


def s2_id(seed: str) -> str:
    """Convert '2310.11511' / 'DOI:..' / 'S2:..' / raw S2 id into an S2 path id."""
    seed = seed.strip()
    if seed.startswith("S2:"):
        return seed[3:]
    if seed.upper().startswith("DOI:"):
        return "DOI:" + seed[4:]
    aid = normalize_arxiv_id(seed)
    return f"ARXIV:{aid}" if aid else seed


def cmd_search(args, client: S2Client, queries: dict) -> list[dict]:
    blocks = queries["semantic_scholar"]["blocks"]
    if args.blocks:
        blocks = {k: v for k, v in blocks.items() if k in args.blocks}
    fos = queries["semantic_scholar"].get("fields_of_study", "")
    merged: dict[str, dict] = {}
    for name, q in blocks.items():
        params = {"query": q, "fields": FIELDS, "year": args.year}
        if fos:
            params["fieldsOfStudy"] = fos
        token, n = None, 0
        eprint(f"[{name}] {q}")
        while True:
            if token:
                params["token"] = token
            data = client.get("/paper/search/bulk", params)
            for p in data.get("data", []) or []:
                rec = to_record(p)
                if not rec:
                    continue
                n += 1
                if rec["id"] in merged:
                    merged[rec["id"]]["query_blocks"] += f";{name}"
                else:
                    rec["query_blocks"] = name
                    rec["relation"] = "search"
                    merged[rec["id"]] = rec
            token = data.get("token")
            if not token or n >= args.max_per_block:
                break
        eprint(f"[{name}] {n} records (total reported: {data.get('total', '?')})")
    return list(merged.values())


def _paged(client: S2Client, path: str, key: str, limit: int):
    offset = 0
    while True:
        data = client.get(path, {"fields": FIELDS, "offset": offset, "limit": 1000})
        rows = data.get("data", []) or []
        for row in rows:
            yield row.get(key) or {}
        nxt = data.get("next")
        if nxt is None or not rows or offset + len(rows) >= limit:
            break
        offset = nxt


def cmd_snowball(args, client: S2Client, queries: dict) -> list[dict]:
    if args.seeds_csv:
        import pandas as pd
        seeds = [str(x) for x in pd.read_csv(args.seeds_csv, dtype=str)["id"].dropna()]
    elif args.seeds:
        seeds = args.seeds
    else:
        seeds = queries["anchors"]
    known_ids, known_titles = set(), set()
    if args.known:
        import pandas as pd
        for kp in args.known:
            kdf = pd.read_csv(kp, dtype=str)
            known_ids |= {normalize_arxiv_id(x) or str(x) for x in kdf.get("id", []) if isinstance(x, str)}
            known_titles |= {normalize_title(t) for t in kdf.get("title", []) if isinstance(t, str)}
    pf = protocol_filter(queries) if args.prefilter else None
    y0, _, y1 = args.year.partition("-")

    merged: dict[str, dict] = {}
    stats = {"raw": 0, "out_of_range": 0, "known": 0, "prefiltered_out": 0}
    directions = ["references", "citations"] if args.direction == "both" else [args.direction]
    for seed in seeds:
        for d in directions:
            key = "citedPaper" if d == "references" else "citingPaper"
            eprint(f"[{seed}] {d}")
            for p in _paged(client, f"/paper/{s2_id(seed)}/{d}", key, args.max_per_seed):
                rec = to_record(p)
                if not rec:
                    continue
                stats["raw"] += 1
                yr = str(rec.get("year") or "")
                if yr and y0 and (yr < y0 or (y1 and yr > y1)):
                    stats["out_of_range"] += 1
                    continue
                if rec["id"] in known_ids or normalize_title(rec["title"]) in known_titles:
                    stats["known"] += 1
                    continue
                if pf is not None:
                    hits = pf(f"{rec['title']} {rec['abstract']}")
                    if not hits:
                        stats["prefiltered_out"] += 1
                        continue
                    rec["query_blocks"] = ";".join(hits)
                rel = "backward" if d == "references" else "forward"
                if rec["id"] in merged:
                    m = merged[rec["id"]]
                    if seed not in m["snowball_from"].split(";"):
                        m["snowball_from"] += f";{seed}"
                    if rel not in m["relation"]:
                        m["relation"] += f";{rel}"
                else:
                    rec["snowball_from"], rec["relation"] = seed, rel
                    merged[rec["id"]] = rec
    eprint(f"snowball stats: {stats}; unique new candidates: {len(merged)}")
    return list(merged.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=None, help="queries.json (default: protocol/queries.json)")
    ap.add_argument("--sleep", type=float, default=None,
                    help="seconds between requests (default 1.1 with key, 3.0 without)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="boolean bulk search with the protocol blocks")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--blocks", nargs="*", default=None)
    s.add_argument("--year", default="2022-", help="S2 year filter, e.g. 2022-2026 (default 2022-)")
    s.add_argument("--max-per-block", type=int, default=5000)

    b = sub.add_parser("snowball", help="backward/forward snowballing from seed ids")
    b.add_argument("-o", "--output", required=True)
    g = b.add_mutually_exclusive_group()
    g.add_argument("--seeds", nargs="*", help="arXiv ids / DOI:xx / S2:xx (default: anchors)")
    g.add_argument("--seeds-csv", help="CSV with an id column (e.g. included papers of last round)")
    b.add_argument("--direction", choices=["references", "citations", "both"], default="both")
    b.add_argument("--known", nargs="*", help="CSV(s) of already-known records to skip")
    b.add_argument("--prefilter", action="store_true", help="keep only candidates matching a protocol block")
    b.add_argument("--year", default="2022-", help="keep candidates in this year range")
    b.add_argument("--max-per-seed", type=int, default=10000)
    args = ap.parse_args(argv)

    queries = load_queries(args.queries) if args.queries else load_queries()
    key = os.environ.get("S2_API_KEY")
    sleep = args.sleep if args.sleep is not None else (1.1 if key else 3.0)
    client = S2Client(key, sleep)
    rows = cmd_search(args, client, queries) if args.cmd == "search" else cmd_snowball(args, client, queries)
    n = write_csv(rows, args.output, OUT_FIELDS)
    eprint(f"wrote {n} records to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
