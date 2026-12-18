"""Phase 0: re-run the repository's own analysis (wts.analysis.analyze) on the raw
per-question runs and compare the resulting aggregates with (a) the Drive summary.csv
used for v3 and (b) the numbers printed in paper_v3/tables/*.tex.
Usage: python reproduce_v3_tables.py RUNS_DIR REPO_SRC OUT_DIR DRIVE_SUMMARY"""
import sys, os, json, re
RUNS, SRC, OUT, DRIVE = sys.argv[1:5]
sys.path.insert(0, SRC)
import numpy as np, pandas as pd
from wts.analysis import analyze
os.makedirs(OUT, exist_ok=True)
res = {}
for exp in ["e1", "e3", "e4", "e5", "e5_goldrm"]:
    df, cv = analyze(RUNS, exp, os.path.join(OUT, exp), lam=0.1)
    res[exp] = df
    print(exp, df.shape)
# compare e1 with Drive summary
d = pd.read_csv(DRIVE)
key = ["model", "retriever", "dataset", "method"]
m = res["e1"].merge(d, on=key, suffixes=("_new", "_drive"), how="outer", indicator=True)
print(m["_merge"].value_counts())
both = m[m._merge == "both"]
diffs = {}
for c in ["acc", "em", "calls_per_q", "over_search", "under_search", "harm_rate", "tokens_per_correct"]:
    a, b = both[c + "_new"], both[c + "_drive"]
    dd = (a - b).abs()
    diffs[c] = {"max_abs_diff": float(np.nanmax(dd.values)), "n_rows_diff_gt_1e-9": int((dd > 1e-9).sum())}
print(json.dumps(diffs, indent=1))
bad = both[(both.acc_new - both.acc_drive).abs() > 1e-9][key + ["acc_new", "acc_drive"]]
print(bad.to_string())
json.dump(diffs, open(os.path.join(OUT, "e1_vs_drive_summary.json"), "w"), indent=1)
