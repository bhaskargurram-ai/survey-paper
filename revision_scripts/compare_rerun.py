"""Compare a fresh end-to-end rerun with the shipped revision_outputs.
usage: python compare_rerun.py SHIPPED_DIR RERUN_DIR OUT_JSON"""
import json, os, sys, glob
import numpy as np, pandas as pd
A, B, OUT = sys.argv[1:4]
res = {}
for f in sorted(glob.glob(os.path.join(B, "*.csv")) + glob.glob(os.path.join(B, "*.json"))):
    n = os.path.basename(f); g = os.path.join(A, n)
    if n.startswith("run_cpu_analyses_log") : continue
    if not os.path.exists(g): res[n] = "missing in shipped"; continue
    if n.endswith(".json"):
        res[n] = "identical" if json.load(open(f)) == json.load(open(g)) else "differs"; continue
    x, y = pd.read_csv(f), pd.read_csv(g)
    if x.shape != y.shape or list(x.columns) != list(y.columns): res[n] = f"shape/cols differ {x.shape} vs {y.shape}"; continue
    num = x.select_dtypes("number").columns
    d = float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)))) if len(num) else 0.0
    oth = [c for c in x.columns if c not in num]
    same_txt = x[oth].fillna("").astype(str).equals(y[oth].fillna("").astype(str))
    res[n] = {"max_abs_numeric_diff": d, "text_columns_identical": same_txt}
for sub in ["audits"]:
    for f in sorted(glob.glob(os.path.join(B, sub, "*.csv"))):
        n = sub + "/" + os.path.basename(f)
        res[n] = "identical" if open(f).read() == open(os.path.join(A, n)).read() else "differs"
json.dump(res, open(OUT, "w"), indent=1)
bad = {k: v for k, v in res.items() if not (v == "identical" or (isinstance(v, dict) and v["max_abs_numeric_diff"] < 1e-9 and v["text_columns_identical"]))}
print(f"{len(res)} files compared; {len(res) - len(bad)} identical"); print(json.dumps(bad, indent=1))
