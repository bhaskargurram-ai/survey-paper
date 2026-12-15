#!/usr/bin/env python3
"""Consolidate the two automated screening passes and report the search flow.

Reads the merged record pool, the labels of the first LLM screener
(``screen_llm.py`` output), the labels of the second screener
(``screen_second.csv``, exported from the screening sheet), the records added
from published-venue searches, and the audit corrections. Writes:

  <out>/screening_status.csv    one row per unique record with both labels and
                                its status after the union rule
  <out>/screening_summary.json  every count used in the paper
  <out>/kappa.json              agreement on the blind sample
  <fig>.pdf / <fig>.png         search and screening flow

Rules
-----
* Residual duplicates listed in the corrections file are merged into their
  canonical record; each screener's label for the merged record is the most
  inclusive label it gave to either copy (labels coded E8 are ignored).
* A record dated outside the review window is excluded with code E6, whatever
  the screeners said.
* Union rule (PROTOCOL.md section 7): a record is retained if at least one
  screener labelled it include or maybe.

Example
-------
    python tools/screening_summary.py -o data/screen/v2 --figure paper/figures/search_flow
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kappa import bootstrap_ci, cohen_kappa  # noqa: E402

ORDER = ["include", "maybe", "exclude", ""]
KEEP = ("include", "maybe")
ROOT = Path(__file__).resolve().parents[1]


def most_inclusive(labels):
    labels = [x for x in labels if x]
    return min(labels, key=ORDER.index) if labels else ""


def out_of_range(date: str, lo: str, hi: str) -> bool:
    d = (date or "").strip()[:10]
    if not d:
        return False
    return d < lo[: len(d)] or d > hi[: len(d)]


def binary(x: str) -> str:
    return "exclude" if x == "exclude" else "include"


def kappa_report(a, b, iters):
    k3 = cohen_kappa(a, b, ["include", "maybe", "exclude"])
    a2, b2 = [binary(x) for x in a], [binary(x) for x in b]
    k2 = cohen_kappa(a2, b2, ["include", "exclude"])
    n = len(a)
    both_keep = sum(x == y == "include" for x, y in zip(a2, b2))
    both_exc = sum(x == y == "exclude" for x, y in zip(a2, b2))
    labels = ["include", "maybe", "exclude"]
    cm = [[sum(x == r and y == c for x, y in zip(a, b)) for c in labels] for r in labels]
    return {
        "n": n,
        "kappa_binary": round(k2, 4),
        "kappa_binary_ci95": [round(v, 4) for v in bootstrap_ci(a2, b2, iters)],
        "kappa_3class": round(k3, 4),
        "kappa_3class_ci95": [round(v, 4) for v in bootstrap_ci(a, b, iters)],
        "percent_agreement_binary": round((both_keep + both_exc) / n, 4),
        "percent_agreement_3class": round(sum(x == y for x, y in zip(a, b)) / n, 4),
        "positive_agreement": round(2 * both_keep / (a2.count("include") + b2.count("include")), 4),
        "negative_agreement": round(2 * both_exc / (a2.count("exclude") + b2.count("exclude")), 4),
        "retain_rate_second": round(a2.count("include") / n, 4),
        "retain_rate_llm1": round(b2.count("include") / n, 4),
        "confusion_matrix": {"rows_second": labels, "cols_llm1": labels, "counts": cm},
        "target_kappa": 0.6,
        "target_met": bool(k2 >= 0.6),
    }


def build(args):
    d = Path(args.data)
    merged = pd.read_csv(args.merged, dtype=str).fillna("")
    llm = pd.read_csv(args.llm, dtype=str).fillna("").set_index("id")
    sec = pd.read_csv(d / "screen_second.csv", dtype=str).fillna("")
    new = pd.read_csv(d / "new_published_records.csv", dtype=str).fillna("")
    cor = pd.read_csv(d / "corrections.csv", dtype=str).fillna("")
    blind_ids = set(pd.read_csv(args.blind, dtype=str)["id"])

    code_fix = {r.id: r.to for r in cor[cor.kind == "second_screener_code"].itertuples()}
    dup_of = {r.id: r.to for r in cor[cor.kind == "residual_duplicate"].itertuples()}
    sec["exclusion_code"] = [code_fix.get(i, c) for i, c in zip(sec.id, sec.exclusion_code)]
    sec_pool = sec[sec.sheet_tab.isin(["blind_sample", "remaining"])].set_index("id")
    sec_new = sec[sec.sheet_tab.isin(["new_acl", "new_openalex"])].set_index("id")

    recs = {}
    for r in merged.itertuples():
        s = sec_pool.loc[r.id] if r.id in sec_pool.index else None
        s_lab = "" if s is None or s.exclusion_code == "E8_duplicate" else s.label
        recs[r.id] = dict(id=r.id, title=r.title, date=r.date, sources=r.sources,
                          in_corpus=r.in_seed == "True", in_blind_sample=r.id in blind_ids,
                          llm1_label=llm.loc[r.id, "llm_label"], llm1_code=llm.loc[r.id, "llm_exclusion_code"],
                          second_label=s_lab, second_code="" if s is None or not s_lab else s.exclusion_code,
                          merged_ids="")
    twins_same = {"llm1": [0, 0], "second": [0, 0]}  # [pairs with a label on both copies, same binary label]
    for dup, keep in dup_of.items():
        a, b = recs.pop(dup), recs[keep]
        for who, col in (("llm1", "llm1_label"), ("second", "second_label")):
            if a[col] and b[col]:
                twins_same[who][0] += 1
                twins_same[who][1] += binary(a[col]) == binary(b[col])
        for col, code in (("llm1_label", "llm1_code"), ("second_label", "second_code")):
            best = most_inclusive([a[col], b[col]])
            if best != b[col]:
                b[col], b[code] = best, a[code]
            if b[col] in KEEP:
                b[code] = ""
        b["in_corpus"] = b["in_corpus"] or a["in_corpus"]
        b["in_blind_sample"] = b["in_blind_sample"] or a["in_blind_sample"]
        b["merged_ids"] = dup
    for r in new.itertuples():
        s = sec_new.loc[r.id]
        recs[r.id] = dict(id=r.id, title=r.title, date=r.year, sources=r.source, in_corpus=False,
                          in_blind_sample=False, llm1_label="", llm1_code="",
                          second_label=s.label, second_code=s.exclusion_code, merged_ids="")

    for r in recs.values():
        q, s = r["llm1_label"], r["second_label"]
        if out_of_range(r["date"], args.date_from, args.date_to):
            r["status"] = "excluded_date"
        elif q in KEEP or s in KEEP:
            r["status"] = ("retained_both" if q in KEEP and s in KEEP else
                           "retained_llm1_only" if q in KEEP else
                           "retained_second_only" if q else "retained_single_second")
        else:
            r["status"] = ("excluded_both" if q and s else
                           "excluded_single_llm1" if q else "excluded_single_second")
    df = pd.DataFrame(recs.values())
    return df, merged, sec_pool, llm, dup_of, twins_same


def summarise(df, args, dup_of, twins_same, kap):
    counts = json.load(open(args.counts))
    st = Counter(df.status)
    ret = df[df.status.str.startswith("retained")]
    cor = df[df.in_corpus]
    new_cand = ret[~ret.in_corpus]
    exc = df[df.status.str.startswith("excluded") & (df.status != "excluded_date")]
    codes = Counter()
    for r in exc.itertuples():
        codes[r.second_code or r.llm1_code or "unspecified"] += 1
    spot = df[(~df.in_blind_sample) & (df.llm1_label == "exclude") & (df.second_label != "") & (~df.in_corpus)]
    s = {
        "date_window": [args.date_from, args.date_to],
        "identified": {"arxiv": counts["records_per_source"]["arxiv"], "semantic_scholar": counts["records_per_source"]["s2"],
                       "acl_anthology": args.acl_hits, "openalex": args.openalex_hits,
                       "curated_corpus": counts["records_per_source"]["seed"],
                       "snowball": counts["records_per_source"]["snowball"]},
        "duplicates_removed_automatic": counts["duplicates_removed"] + (args.acl_hits - args.acl_new)
                                        + (args.openalex_hits - args.openalex_new),
        "duplicates_removed_audit": len(dup_of),
        "records_screened": len(df),
        "screened_by_both": int(((df.llm1_label != "") & (df.second_label != "")).sum()),
        "screened_by_llm1_only": int(((df.llm1_label != "") & (df.second_label == "")).sum()),
        "screened_by_second_only": int(((df.llm1_label == "") & (df.second_label != "")).sum()),
        "status": dict(st),
        "excluded_total": int(len(df) - len(ret)),
        "excluded_out_of_date_range": st["excluded_date"],
        "exclusion_codes": dict(codes.most_common()),
        "retained_total": len(ret),
        "retained_in_corpus": int(ret.in_corpus.sum()),
        "retained_new_candidates": len(new_cand),
        "new_candidates_by_second_label": dict(Counter(new_cand.second_label.replace("", "not screened"))),
        "new_candidates_by_llm1_label": dict(Counter(new_cand.llm1_label.replace("", "not screened"))),
        "corpus_size": int(len(cor)),
        "corpus_status": dict(Counter(cor.status)),
        "corpus_retained_by_llm1": int(cor.llm1_label.isin(KEEP).sum()),
        "corpus_retained_by_second": int(cor.second_label.isin(KEEP).sum()),
        "corpus_retained_by_union": int(cor.status.str.startswith("retained").sum()),
        "corpus_excluded_by_both": int((cor.status == "excluded_both").sum()),
        "spot_check_of_llm1_excludes": {"n": len(spot), "second_retained": int(spot.second_label.isin(KEEP).sum())},
        "duplicate_copies_same_binary_label": {k: {"pairs": v[0], "same": int(v[1])} for k, v in twins_same.items()},
        "kappa_blind_sample": kap,
    }
    s["identified_total"] = sum(s["identified"].values())
    assert s["identified_total"] - s["duplicates_removed_automatic"] - s["duplicates_removed_audit"] == len(df)
    return s


def draw(s, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", fs=7.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))

    for y0, y1, lab in [(0.74, 0.99, "Identification"), (0.27, 0.72, "Screening"), (0.0, 0.25, "Outcome")]:
        ax.add_patch(plt.Rectangle((0.0, y0), 0.07, y1 - y0, fc="#e8eef7", ec="none"))
        ax.text(0.035, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=9, weight="bold")
    i, st = s["identified"], s["status"]
    W, xl, xr = 0.42, 0.10, 0.56
    db = i["arxiv"] + i["semantic_scholar"] + i["acl_anthology"] + i["openalex"]
    box(xl, 0.845, W, 0.135, f"Records from databases (n={db:,})\narXiv: {i['arxiv']:,}\n"
        f"Semantic Scholar: {i['semantic_scholar']:,}\nACL Anthology: {i['acl_anthology']:,}\nOpenAlex: {i['openalex']:,}")
    box(xr, 0.845, W, 0.135, f"Records from other sources (n={i['curated_corpus'] + i['snowball']:,})\n"
        f"curated corpus: {i['curated_corpus']:,}\ncitation snowballing: {i['snowball']:,}")
    dups = s["duplicates_removed_automatic"] + s["duplicates_removed_audit"]
    box(xr, 0.745, W, 0.075, f"Duplicates removed (n={dups:,})\nautomatic: {s['duplicates_removed_automatic']:,}; "
        f"found in audit: {s['duplicates_removed_audit']:,}")
    box(xl, 0.575, W, 0.125, f"Records screened on title and abstract\n(n={s['records_screened']:,})\n"
        f"two LLM screeners: {s['screened_by_both']:,}\nfirst LLM only: {s['screened_by_llm1_only']:,}\n"
        f"second LLM only: {s['screened_by_second_only']:,}")
    box(xr, 0.575, W, 0.125, f"Records excluded (n={s['excluded_total']:,})\n"
        f"by both screeners: {st.get('excluded_both', 0):,}\n"
        f"by the only screener that saw them: {st.get('excluded_single_llm1', 0) + st.get('excluded_single_second', 0):,}\n"
        f"outside the date window: {st.get('excluded_date', 0):,}")
    box(xl, 0.40, W, 0.10, f"Retained by at least one screener\n(n={s['retained_total']:,})\n"
        f"both: {st.get('retained_both', 0):,}; one of two: "
        f"{st.get('retained_llm1_only', 0) + st.get('retained_second_only', 0):,}; "
        f"single screener: {st.get('retained_single_second', 0):,}")
    box(xr, 0.40, W, 0.10, f"New candidate records (n={s['retained_new_candidates']:,})\n"
        f"not assessed in full text;\nnot included in this version", fc="#fdf3e3")
    box(xl, 0.29, W, 0.075, f"Curated-corpus records retained\n(n={s['retained_in_corpus']:,} of {s['corpus_size']:,})")
    box(xr, 0.04, W, 0.10, f"Curated-corpus records excluded by\nboth screeners from the abstract\n"
        f"(n={s['corpus_excluded_by_both']:,}); kept, see text")
    box(xl, 0.04, W, 0.10, f"Papers reviewed in this version\n(n={s['corpus_size']:,})", fc="#eef7ee")
    cx = xl + W / 2
    arrow(cx, 0.845, cx, 0.70)
    arrow(xr + W / 2, 0.845, xr + W / 2, 0.82)
    arrow(cx, 0.7825, xr, 0.7825)
    arrow(xl + W, 0.6375, xr, 0.6375)
    arrow(cx, 0.575, cx, 0.50)
    arrow(xl + W, 0.45, xr, 0.45)
    arrow(cx, 0.40, cx, 0.365)
    arrow(cx, 0.29, cx, 0.14)
    arrow(xr, 0.09, xl + W, 0.09)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/screen/v2"))
    ap.add_argument("--merged", default=str(ROOT / "data/screen/merged_v2.csv"))
    ap.add_argument("--counts", default=str(ROOT / "data/screen/merged_v2.csv.counts.json"))
    ap.add_argument("--llm", default=str(ROOT / "data/screen/v2/screen_llm.csv"))
    ap.add_argument("--blind", default=str(ROOT / "data/screen/kappa_sample_human_v2.csv"))
    ap.add_argument("--acl-hits", type=int, default=335)
    ap.add_argument("--acl-new", type=int, default=72)
    ap.add_argument("--openalex-hits", type=int, default=251)
    ap.add_argument("--openalex-new", type=int, default=32)
    ap.add_argument("--date-from", default="2022-01-01")
    ap.add_argument("--date-to", default="2026-11-30")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("-o", "--output", default=str(ROOT / "data/screen/v2"))
    ap.add_argument("--figure", default=None, help="output stem for the flow figure")
    args = ap.parse_args(argv)

    df, merged, sec_pool, llm, dup_of, twins_same = build(args)
    # agreement on the blind sample as drawn, minus copies that are residual duplicates
    blind = [i for i in pd.read_csv(args.blind, dtype=str)["id"] if i not in dup_of]
    a = [sec_pool.loc[i, "label"] for i in blind]
    b = [llm.loc[i, "llm_label"] for i in blind]
    kap = kappa_report(a, b, args.bootstrap)
    s = summarise(df, args, dup_of, twins_same, kap)
    out = Path(args.output)
    df.sort_values(["status", "id"]).to_csv(out / "screening_status.csv", index=False)
    json.dump(s, open(out / "screening_summary.json", "w"), indent=2)
    json.dump(kap, open(out / "kappa.json", "w"), indent=2)
    print(json.dumps(s, indent=2))
    if args.figure:
        draw(s, Path(args.figure))
    return 0


if __name__ == "__main__":
    sys.exit(main())
