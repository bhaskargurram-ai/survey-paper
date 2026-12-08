#!/usr/bin/env python3
"""Inter-rater agreement between the human screener and the LLM screener.

Sub-commands (PROTOCOL.md section 7, step 4):

``sample``  Draw a random sample (default 20%, seed 13; optionally stratified by a
            column such as ``sources``) for blind human labelling. The output
            deliberately contains NO LLM columns, only
            id,title,abstract,url,human_label,human_exclusion_code,human_notes.

``score``   Join human labels with LLM labels on ``id`` and report Cohen's kappa
            (3-class include/maybe/exclude and binary include+maybe vs exclude),
            percent agreement, the confusion matrix and a bootstrap 95% CI.
            Writes JSON (``-o``) and prints a short table.

Examples
--------
    python tools/kappa.py sample data/merged.csv -o data/kappa_sample_human.csv --frac 0.2 --stratify sources
    # ... human fills human_label (include / exclude / maybe) ...
    python tools/kappa.py score data/kappa_sample_human.csv data/screen_llm.csv -o data/kappa.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

import pandas as pd

LABELS = ["include", "maybe", "exclude"]


def cohen_kappa(a: list[str], b: list[str], labels: list[str] | None = None) -> float:
    """Unweighted Cohen's kappa for two equal-length label lists."""
    if len(a) != len(b) or not a:
        raise ValueError("label lists must be non-empty and equal length")
    labels = labels or sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def bootstrap_ci(a, b, iters=1000, seed=13, alpha=0.05):
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        aa, bb = [a[i] for i in idx], [b[i] for i in idx]
        vals.append(cohen_kappa(aa, bb))
    vals.sort()
    return vals[int(alpha / 2 * iters)], vals[int((1 - alpha / 2) * iters) - 1]


def interpret(k: float) -> str:  # Landis & Koch (1977)
    for thr, name in [(0.0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                      (0.8, "substantial"), (1.01, "almost perfect")]:
        if k <= thr:
            return name
    return "almost perfect"


def norm_label(x: str) -> str:
    x = str(x).strip().lower()
    aliases = {"inc": "include", "yes": "include", "in": "include", "y": "include",
               "exc": "exclude", "no": "exclude", "out": "exclude", "n": "exclude",
               "unsure": "maybe", "?": "maybe", "m": "maybe"}
    return aliases.get(x, x)


def cmd_sample(args) -> int:
    df = pd.read_csv(args.input, dtype=str).fillna("")
    rng_state = args.seed
    if args.stratify and args.stratify in df.columns:
        parts = [g.sample(frac=args.frac, random_state=rng_state) for _, g in df.groupby(args.stratify)]
        sample = pd.concat(parts)
        # stratification on tiny groups can round to 0; top up to the target size
        target = round(len(df) * args.frac)
        if len(sample) < target:
            rest = df.drop(sample.index).sample(n=target - len(sample), random_state=rng_state)
            sample = pd.concat([sample, rest])
    else:
        sample = df.sample(frac=args.frac, random_state=rng_state)
    cols = [c for c in ["id", "title", "abstract", "url"] if c in sample.columns]
    out = sample[cols].copy().sample(frac=1.0, random_state=rng_state)  # shuffle order
    out["human_label"] = ""
    out["human_exclusion_code"] = ""
    out["human_notes"] = ""
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} / {len(df)} records ({len(out) / max(1, len(df)):.1%}) to {args.output}")
    print("Label human_label with include / maybe / exclude BEFORE looking at any LLM output.")
    return 0


def cmd_score(args) -> int:
    h = pd.read_csv(args.human, dtype=str).fillna("")
    l = pd.read_csv(args.llm, dtype=str).fillna("")
    m = h[["id", args.human_col]].merge(l[["id", args.llm_col]], on="id", how="inner")
    m["h"] = m[args.human_col].map(norm_label)
    m["l"] = m[args.llm_col].map(norm_label)
    m = m[m["h"].isin(LABELS) & m["l"].isin(LABELS)]
    if m.empty:
        print("no overlapping labelled records", file=sys.stderr)
        return 1
    a, b = m["h"].tolist(), m["l"].tolist()
    k3 = cohen_kappa(a, b, LABELS)
    ab = ["exclude" if x == "exclude" else "include" for x in a]
    bb = ["exclude" if x == "exclude" else "include" for x in b]
    k2 = cohen_kappa(ab, bb, ["include", "exclude"])
    ci3 = bootstrap_ci(a, b, args.bootstrap)
    ci2 = bootstrap_ci(ab, bb, args.bootstrap)
    cm = pd.crosstab(pd.Categorical(a, LABELS), pd.Categorical(b, LABELS),
                     rownames=["human"], colnames=["llm"], dropna=False)
    res = {
        "n": len(m),
        "n_human_rows": len(h),
        "kappa_3class": round(k3, 4), "kappa_3class_ci95": [round(x, 4) for x in ci3],
        "kappa_3class_interpretation": interpret(k3),
        "kappa_binary": round(k2, 4), "kappa_binary_ci95": [round(x, 4) for x in ci2],
        "kappa_binary_interpretation": interpret(k2),
        "percent_agreement_3class": round(sum(x == y for x, y in zip(a, b)) / len(a), 4),
        "percent_agreement_binary": round(sum(x == y for x, y in zip(ab, bb)) / len(ab), 4),
        "confusion_matrix": {"rows_human": LABELS, "cols_llm": LABELS, "counts": cm.values.tolist()},
        "llm_false_exclusions": int(sum(x != "exclude" and y == "exclude" for x, y in zip(a, b))),
        "target_met": k2 >= 0.6,
    }
    print(cm.to_string())
    print(json.dumps({k: v for k, v in res.items() if k != "confusion_matrix"}, indent=2))
    if args.output:
        with open(args.output, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.output}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw a blind random sample for human labelling")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--stratify", default=None, help="column to stratify on (e.g. sources)")
    c = sub.add_parser("score", help="Cohen's kappa between human and LLM labels")
    c.add_argument("human", help="CSV with id + human label column")
    c.add_argument("llm", help="CSV with id + LLM label column (screen_llm.py output)")
    c.add_argument("--human-col", default="human_label")
    c.add_argument("--llm-col", default="llm_label")
    c.add_argument("--bootstrap", type=int, default=1000)
    c.add_argument("-o", "--output", default=None, help="JSON report path")
    args = ap.parse_args(argv)
    return cmd_sample(args) if args.cmd == "sample" else cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
