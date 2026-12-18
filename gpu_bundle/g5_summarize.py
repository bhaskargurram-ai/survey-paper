"""CPU summary for G5: necessity-cell sizes and over-search rate per agent under the original (generic prompt)
and the agent-native-format labels.
usage: python g5_summarize.py --runs RUNS_E1 --new RUNS_G5 --out g5_summary.csv"""
import argparse, json, os
import pandas as pd

DATASETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
AGENTS = {"searchr1-7b": "searchr1", "r1searcher-7b": "r1searcher", "research-7b": "research", "asearcher-7b": "asearcher",
          "stepsearch-7b": "stepsearch", "zerosearch-7b": "zerosearch", "hiprag-7b": "hiprag"}


def jl(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--new", required=True); ap.add_argument("--out", default="g5_summary.csv")
a = ap.parse_args()
rows = []
for tag, meth in AGENTS.items():
    for ds in DATASETS:
        run = jl(os.path.join(a.runs, "e1", tag, "e5", ds, meth + ".jsonl"))
        for src, lab in [("generic", jl(os.path.join(a.runs, "labels", tag, ds + ".jsonl"))),
                         ("native", jl(os.path.join(a.new, "labels_native", tag, ds + ".jsonl")))]:
            if not lab or not run:
                continue
            ids = [i for i in run if i in lab]
            K = [i for i in ids if lab[i]["n_correct"] >= 6]; U = [i for i in ids if lab[i]["n_correct"] <= 2]
            searched = lambda i: run[i].get("n_calls", 0) > 0
            rows.append(dict(agent=tag, dataset=ds, labels=src, n=len(ids), K=len(K), A=len(ids) - len(K) - len(U), U=len(U),
                             OSR=sum(map(searched, K)) / max(len(K), 1), USR=sum(not searched(i) for i in U) / max(len(U), 1),
                             cb_greedy_acc=sum(bool(lab[i]["cb_greedy_correct"]) for i in ids) / max(len(ids), 1)))
df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
print(df.groupby(["agent", "labels"])[["K", "A", "U"]].sum().join(df.groupby(["agent", "labels"])[["OSR", "USR", "cb_greedy_acc"]].mean()).round(3))
