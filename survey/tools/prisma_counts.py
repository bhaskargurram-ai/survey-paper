#!/usr/bin/env python3
"""Compute PRISMA 2020 flow numbers from pipeline files and draw the flow diagram.

Inputs (all produced by the other tools; any can be omitted and overridden):

  --counts      ``<merged>.counts.json`` from merge_dedupe.py (records per source,
                duplicates removed, unique records)
  --merged      merged CSV from merge_dedupe.py (used for date-range removal and to
                split sources into "databases" vs "other methods")
  --screening   title/abstract screening CSV with ``id`` and a final label column
                (``--label-col``, default: final_label -> human_label -> llm_label)
  --fulltext    extracted CSV (corpus_extracted.csv) with ``id``, ``decision``
                (include/exclude/background) and ``exclusion_reason``
  --override    JSON with any count keys to set by hand (e.g. reports_not_retrieved)

Sources whose name starts with one of ``--other-prefixes`` (default: seed,
snowball, s2_snowball, manual) go to the PRISMA "identification via other
methods" column; all others are "databases and registers".

Outputs: ``<out>.json`` (all counts) and ``<out>.pdf`` / ``<out>.png`` (diagram).

Example
-------
    python tools/prisma_counts.py --counts data/merged.csv.counts.json --merged data/merged.csv \\
        --screening data/screening_final.csv --fulltext corpus/corpus_extracted.csv \\
        --date-from 2022-01-01 --date-to 2026-12-15 -o figures/prisma
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

OTHER_PREFIXES = ("seed", "snowball", "s2_snowball", "manual")


def compute(args) -> dict:
    c: dict = {}
    counts = json.load(open(args.counts)) if args.counts else {}
    per_source = counts.get("records_per_source", {})
    db = {k: v for k, v in per_source.items() if not k.startswith(tuple(args.other_prefixes))}
    other = {k: v for k, v in per_source.items() if k.startswith(tuple(args.other_prefixes))}
    c["identified_databases"] = db
    c["identified_databases_total"] = sum(db.values())
    c["identified_other"] = other
    c["identified_other_total"] = sum(other.values())
    c["duplicates_removed"] = counts.get("duplicates_removed", 0)

    merged = pd.read_csv(args.merged, dtype=str).fillna("") if args.merged else None
    out_of_range = 0
    if merged is not None and "date" in merged.columns and (args.date_from or args.date_to):
        d = merged["date"].str[:10]
        has = d != ""
        mask = pd.Series(False, index=merged.index)
        if args.date_from:
            mask |= has & (d < args.date_from[: len(args.date_from)])
        if args.date_to:
            mask |= has & (d.str[: len(args.date_to)] > args.date_to)
        out_of_range = int(mask.sum())
        merged = merged[~mask]
    c["removed_out_of_range"] = out_of_range
    unique = counts.get("unique_records", len(merged) if merged is not None else 0)
    c["records_screened"] = unique - out_of_range

    if args.screening:
        s = pd.read_csv(args.screening, dtype=str).fillna("")
        col = args.label_col
        if col not in s.columns:
            col = next((x for x in ("final_label", "human_label", "llm_label") if x in s.columns), None)
            if col is None:
                raise SystemExit("screening CSV has no label column")
        if merged is not None:
            s = s[s["id"].isin(set(merged["id"]))]
        lab = s[col].str.strip().str.lower()
        c["screening_label_column"] = col
        c["records_screened"] = int(len(s))
        c["records_excluded_title_abstract"] = int((lab == "exclude").sum())
        c["reports_sought"] = int(lab.isin(["include", "maybe"]).sum())
        code_col = next((x for x in ("final_exclusion_code", "human_exclusion_code", "llm_exclusion_code")
                         if x in s.columns), None)
        if code_col:
            c["title_abstract_exclusion_reasons"] = dict(Counter(s.loc[lab == "exclude", code_col].replace("", "unspecified")))

    c["reports_not_retrieved"] = 0
    if args.fulltext:
        f = pd.read_csv(args.fulltext, dtype=str).fillna("")
        dec = f["decision"].str.strip().str.lower() if "decision" in f.columns else pd.Series(["include"] * len(f))
        c["reports_assessed"] = int(len(f))
        c["reports_excluded_fulltext"] = int((dec == "exclude").sum())
        c["fulltext_exclusion_reasons"] = dict(Counter(
            f.loc[dec == "exclude", "exclusion_reason"].replace("", "unspecified"))) if "exclusion_reason" in f else {}
        c["studies_included"] = int((dec == "include").sum())
        c["background_only"] = int((dec == "background").sum())
        if "reports_sought" in c:
            c["reports_not_retrieved"] = max(0, c["reports_sought"] - c["reports_assessed"])
    else:
        c.setdefault("reports_sought", 0)
        c["reports_assessed"] = c["reports_sought"]
        c["reports_excluded_fulltext"] = 0
        c["fulltext_exclusion_reasons"] = {}
        c["studies_included"] = c["reports_sought"]
        c["background_only"] = 0

    if args.override:
        c.update(json.load(open(args.override)))
    return c


def _box(ax, x, y, w, h, text, fc="#ffffff", fs=7.2):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))


def _fmt_reasons(d: dict, maxn=6) -> str:
    items = sorted(d.items(), key=lambda kv: -kv[1])[:maxn]
    return "\n".join(f"{k.split('_', 1)[0] if k[:1] == 'E' else k}: n={v}" for k, v in items)


def draw(c: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    W, H = 0.40, 0.095
    xl, xr = 0.13, 0.57
    stage = "#e8eef7"

    def src_lines(d):
        return "\n".join(f"{k}: n={v}" for k, v in d.items()) or "n=0"

    # stage labels
    for y0, y1, lab in [(0.76, 0.99, "Identification"), (0.20, 0.74, "Screening"), (0.0, 0.18, "Included")]:
        ax.add_patch(plt.Rectangle((0.0, y0), 0.10, y1 - y0, fc=stage, ec="none"))
        ax.text(0.05, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=9, weight="bold")

    _box(ax, xl, 0.86, W, 0.12, f"Records identified from databases\n(n={c['identified_databases_total']})\n"
         + src_lines(c["identified_databases"]))
    _box(ax, xr, 0.86, W, 0.12, f"Records identified via other methods\n(seed corpus, snowballing)\n"
         f"(n={c['identified_other_total']})\n" + src_lines(c["identified_other"]))
    _box(ax, xr, 0.765, W, 0.075, f"Records removed before screening:\nduplicates (n={c['duplicates_removed']})\n"
         f"outside date range (n={c['removed_out_of_range']})")
    _box(ax, xl, 0.62, W, H, f"Records screened\n(title + abstract)\n(n={c['records_screened']})")
    _box(ax, xr, 0.62, W, H, f"Records excluded\n(n={c.get('records_excluded_title_abstract', 0)})")
    _box(ax, xl, 0.48, W, H, f"Reports sought for retrieval\n(n={c['reports_sought']})")
    _box(ax, xr, 0.48, W, H, f"Reports not retrieved\n(n={c['reports_not_retrieved']})")
    _box(ax, xl, 0.30, W, 0.11, f"Reports assessed for eligibility\n(full text)\n(n={c['reports_assessed']})")
    nreason = min(6, len(c.get("fulltext_exclusion_reasons", {})))
    hx = max(0.11, 0.045 + 0.022 * nreason)
    _box(ax, xr, 0.41 - hx, W, hx, f"Reports excluded (n={c['reports_excluded_fulltext']}):\n"
         + _fmt_reasons(c.get("fulltext_exclusion_reasons", {})), fs=6.8)
    _box(ax, xl, 0.04, W, 0.12, f"Studies included in review\n(n={c['studies_included']})\n"
         f"+ background (surveys) n={c.get('background_only', 0)}", fc="#eef7ee")

    cx = xl + W / 2
    _arrow(ax, cx, 0.86, cx, 0.62 + H)
    _arrow(ax, xr + W / 2, 0.86, xr + W / 2, 0.84)
    _arrow(ax, xl + W, 0.80, xr, 0.80)  # databases -> removal (other methods also feed it)
    _arrow(ax, xl + W, 0.62 + H / 2, xr, 0.62 + H / 2)
    _arrow(ax, cx, 0.62, cx, 0.48 + H)
    _arrow(ax, xl + W, 0.48 + H / 2, xr, 0.48 + H / 2)
    _arrow(ax, cx, 0.48, cx, 0.41)
    _arrow(ax, xl + W, 0.355, xr, 0.355)
    _arrow(ax, cx, 0.30, cx, 0.16)
    ax.set_title("PRISMA 2020 flow diagram", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", help="merge_dedupe.py <merged>.counts.json")
    ap.add_argument("--merged", help="merge_dedupe.py output CSV")
    ap.add_argument("--screening", help="title/abstract screening CSV")
    ap.add_argument("--label-col", default="final_label")
    ap.add_argument("--fulltext", help="full-text / extraction CSV with decision + exclusion_reason")
    ap.add_argument("--override", help="JSON of counts to override")
    ap.add_argument("--date-from", default=None)
    ap.add_argument("--date-to", default=None)
    ap.add_argument("--other-prefixes", nargs="*", default=list(OTHER_PREFIXES))
    ap.add_argument("-o", "--output", required=True, help="output stem, e.g. figures/prisma")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)

    c = compute(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".json"), "w") as fh:
        json.dump(c, fh, indent=2)
    print(json.dumps(c, indent=2))
    if not args.no_figure:
        draw(c, out)
        print(f"wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
