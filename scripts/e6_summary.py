"""Summarise E6 runs (runs/e6/<model>/{when2call,bfcl_irrelevance}.jsonl) into
survey/paper/results/e6/summary.csv, joined with each model's E2 over-search rate.

    python scripts/e6_summary.py RUNS_E6_DIR
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wts.tools_eval import summarize_tools
from wts.utils import read_jsonl

RES = os.path.join(os.path.dirname(__file__), "..", "survey", "paper", "results")
OWN = {"qwen2.5-7b-it": "prompted_searchr1", "llama3.1-8b-it": "prompted_searchr1", "searchr1-7b": "searchr1",
       "r1searcher-7b": "r1searcher", "research-7b": "research", "asearcher-7b": "asearcher",
       "stepsearch-7b": "stepsearch", "zerosearch-7b": "zerosearch", "hiprag-7b": "hiprag"}
rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    tag = os.path.basename(d)
    for name in ("when2call", "bfcl_irrelevance"):
        f = os.path.join(d, f"{name}.jsonl")
        if os.path.exists(f):
            rows.append({"model": tag, "data": name, **summarize_tools(list(read_jsonl(f)))})
df = pd.DataFrame(rows)
e1 = pd.read_csv(os.path.join(RES, "e1", "summary.csv"))
e1 = e1[e1.retriever.isin(["e5", "none"])]
osr = {m: e1[(e1.model == m) & (e1.method == meth)].over_search.mean() for m, meth in OWN.items()}
calls = {m: e1[(e1.model == m) & (e1.method == meth)].calls_per_q.mean() for m, meth in OWN.items()}
df["e2_over_search"] = df.model.map(osr); df["e1_calls_per_q"] = df.model.map(calls)
os.makedirs(os.path.join(RES, "e6"), exist_ok=True)
df.to_csv(os.path.join(RES, "e6", "summary.csv"), index=False)
print(df.round(3).to_string())
w = df[df.data == "when2call"]
from scipy.stats import spearmanr
for x in ["e2_over_search", "e1_calls_per_q"]:
    print(x, "vs over_calling (When2Call) spearman", spearmanr(w[x], w.over_calling))
b = df[df.data == "bfcl_irrelevance"]
print("e1_calls vs bfcl over_calling", spearmanr(b.e1_calls_per_q, b.over_calling))
