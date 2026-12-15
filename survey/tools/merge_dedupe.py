#!/usr/bin/env python3
"""Merge search-result CSVs and de-duplicate them (PROTOCOL.md section 5).

Records are linked if they share (1) a version-less arXiv id, (2) a normalized
DOI, or (3) a normalized title (lower-case, accents/punctuation/whitespace
removed). Linking is transitive (union-find), so an arXiv preprint and its ACL
version with a DOI collapse into one record even if they came from different
sources. For every cluster the most complete record is kept; non-empty fields
from the other records fill its gaps, and a peer-reviewed venue beats "arXiv".

Added columns:
    sources     ';'-separated source names that returned the record
    n_sources   number of distinct sources
    dup_ids     other ids merged into this record
    in_seed     true if the record matches corpus/corpus_seed.csv (or --seed)

Also writes ``<output>.counts.json`` with per-source raw counts, total raw,
duplicates removed and unique records — consumed by tools/prisma_counts.py.

Examples
--------
    python tools/merge_dedupe.py data/raw/arxiv.csv data/raw/s2_search.csv \\
        data/raw/s2_snowball_r1.csv -o data/merged.csv
    # name sources explicitly and add the seed corpus as its own source
    python tools/merge_dedupe.py arxiv=data/raw/arxiv.csv s2=data/raw/s2.csv --add-seed -o data/merged.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import RECORD_FIELDS, SEED_CSV, eprint, normalize_arxiv_id, normalize_doi, normalize_title  # noqa: E402


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _keys(row: pd.Series) -> list[str]:
    keys = []
    rid = str(row.get("id", "") or "")
    aid = normalize_arxiv_id(rid) or normalize_arxiv_id(str(row.get("url", "") or ""))
    if aid:
        keys.append("arxiv:" + aid)
    doi = normalize_doi(row.get("doi", "") or (rid[4:] if rid.upper().startswith("DOI:") else ""))
    if doi:
        keys.append("doi:" + doi)
        # arXiv's own DOI (10.48550/arXiv.<id>) names the same record as the arXiv id
        if not aid and doi.lower().startswith("10.48550/arxiv."):
            tail = doi.split(".", 2)[2]
            keys.append("arxiv:" + (normalize_arxiv_id(tail) or tail))
    t = normalize_title(row.get("title", ""))
    if len(t) >= 15:  # avoid merging on very short generic titles
        keys.append("title:" + t)
    return keys


def _completeness(row: pd.Series) -> int:
    return sum(1 for v in row.values if isinstance(v, str) and v.strip() and v.lower() != "nan")


def load_inputs(specs: list[str]) -> list[tuple[str, pd.DataFrame]]:
    out = []
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep:
            name, path = Path(spec).stem, spec
        df = pd.read_csv(path, dtype=str).fillna("")
        out.append((name, df))
    return out


def merge(inputs: list[tuple[str, pd.DataFrame]], seed_df: pd.DataFrame | None):
    frames = []
    counts = {}
    for name, df in inputs:
        df = df.copy()
        df["_source"] = name
        counts[name] = int(len(df))
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True, sort=False).fillna("")
    n = len(all_df)

    uf = UnionFind(n)
    first_by_key: dict[str, int] = {}
    for i, row in all_df.iterrows():
        for k in _keys(row):
            if k in first_by_key:
                uf.union(i, first_by_key[k])
            else:
                first_by_key[k] = i

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(uf.find(i), []).append(i)

    seed_keys = set()
    if seed_df is not None:
        for _, row in seed_df.fillna("").iterrows():
            seed_keys.update(_keys(row))

    extra_cols = [c for c in all_df.columns if c not in RECORD_FIELDS and c != "_source"]
    out_rows = []
    for members in clusters.values():
        sub = all_df.loc[members]
        order = sorted(members, key=lambda i: -_completeness(all_df.loc[i]))
        best = all_df.loc[order[0]].to_dict()
        for i in order[1:]:
            for c, v in all_df.loc[i].items():
                if (not str(best.get(c, "")).strip()) and str(v).strip():
                    best[c] = v
        venues = [v for v in sub.get("venue", pd.Series(dtype=str)) if v and v.lower() != "arxiv"]
        if venues:
            best["venue"] = venues[0]
        aid = normalize_arxiv_id(best.get("id", ""))
        if aid:
            best["id"] = aid
        best["sources"] = ";".join(sorted(set(sub["_source"])))
        best["n_sources"] = len(set(sub["_source"]))
        best["dup_ids"] = ";".join(sorted(set(sub["id"]) - {best["id"]} - {""}))
        keys = set()
        for i in members:
            keys.update(_keys(all_df.loc[i]))
        best["in_seed"] = bool(keys & seed_keys)
        best.pop("_source", None)
        out_rows.append(best)

    cols = RECORD_FIELDS + [c for c in extra_cols if c in pd.DataFrame(out_rows).columns] + \
        ["sources", "n_sources", "dup_ids", "in_seed"]
    cols = list(dict.fromkeys(cols))
    out = pd.DataFrame(out_rows).reindex(columns=cols).fillna("")
    out = out.sort_values(["date", "id"] if "date" in out else ["id"]).reset_index(drop=True)
    stats = {
        "records_per_source": counts,
        "total_raw": int(n),
        "duplicates_removed": int(n - len(out)),
        "unique_records": int(len(out)),
        "unique_in_seed": int(out["in_seed"].sum()),
        "unique_not_in_seed": int((~out["in_seed"].astype(bool)).sum()),
    }
    return out, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="CSV paths, optionally name=path")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--seed", default=str(SEED_CSV), help="seed corpus CSV for the in_seed flag")
    ap.add_argument("--add-seed", action="store_true", help="also merge the seed corpus as source 'seed'")
    args = ap.parse_args(argv)

    seed_df = pd.read_csv(args.seed, dtype=str) if args.seed and Path(args.seed).exists() else None
    inputs = load_inputs(args.inputs)
    if args.add_seed and seed_df is not None:
        inputs.append(("seed", seed_df.fillna("")))
    out, stats = merge(inputs, seed_df)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    with open(f"{args.output}.counts.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    eprint(json.dumps(stats, indent=2))
    eprint(f"wrote {len(out)} unique records to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
