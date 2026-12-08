"""Turn cached runs into tables and figures.

* Base methods are summarised directly.
* Gates, the Adaptive-RAG router and Self-RAG thresholds are *derived* from cached runs.
  Their operating thresholds / classifiers are fitted with K-fold cross-fitting on the
  evaluation questions (fit on K-1 folds, apply to the held-out fold), so no method is
  tuned on the questions it is scored on.

CLI: ``wts-analyze --runs /content/drive/MyDrive/wts/runs --exp e1 --out results``
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from . import routers as RT
from .metrics import frontier_auc, pareto_frontier, summarize
from .utils import read_jsonl, stable_hash


def load_runs(runs_dir: str, exp: str) -> dict:
    """-> {(model, retriever, dataset, method): {id: row}}"""
    out = {}
    for p in glob.glob(os.path.join(runs_dir, exp, "*", "*", "*", "*.jsonl")):
        parts = p.split(os.sep)
        model, retr, ds, fn = parts[-4], parts[-3], parts[-2], parts[-1][: -len(".jsonl")]
        method = fn.replace("_at_", "@")
        out[(model, retr, ds, method)] = {r["id"]: r for r in read_jsonl(p)}
    return out


def load_labels(runs_dir: str, model: str, ds: str) -> dict:
    return {r["id"]: r for r in read_jsonl(os.path.join(runs_dir, "labels", model, f"{ds}.jsonl"))}


def load_scores(runs_dir: str, kind: str, model: str, ds: str) -> dict:
    return {r["id"]: r["score"] for r in read_jsonl(os.path.join(runs_dir, kind, model, f"{ds}.jsonl"))}


def folds(ids, k=5):
    f = defaultdict(list)
    for i in ids:
        f[int(stable_hash(i), 16) % k].append(i)
    return [f[j] for j in range(k)]


def _sa(rows: dict, ids) -> dict | None:
    if not any("should_abstain" in rows[i].get("_meta", {}) for i in ids):
        return None
    return {i: bool(rows[i]["_meta"].get("should_abstain")) for i in ids}


def crossfit_gate(signal, ids, cb, rag, scores, labels, lam=0.1, k=5) -> list[dict]:
    rows = []
    for j, test in enumerate(folds(ids, k)):
        if not test:
            continue
        ts = set(test)
        train = [i for i in ids if i not in ts]
        curve = RT.sweep(signal, train, cb, rag, scores, labels)
        if not curve:
            continue
        tau = RT.pick_tau(curve, lam)
        rows += RT.gate_rows(test, cb, rag, scores, tau, signal, labels)
    return rows


def crossfit_router(ids, cb, rag, ircot, questions, hops, k=5) -> list[dict]:
    lab = RT.adaptive_rag_labels(ids, cb, rag, ircot, hops)
    routes = {}
    for test in folds(ids, k):
        if not test:
            continue
        ts = set(test)
        train = [i for i in ids if i not in ts]
        if len(set(lab[i] for i in train)) < 2:
            routes.update({i: lab[train[0]] for i in test})
            continue
        clf = RT.QueryComplexityClassifier(use_e5=False).fit([questions[i] for i in train], [lab[i] for i in train])
        routes.update(dict(zip(test, clf.predict([questions[i] for i in test]))))
    return RT.route_rows(ids, routes, cb, rag, ircot)


def analyze(runs_dir: str, exp: str, out_dir: str, lam: float = 0.1):
    runs = load_runs(runs_dir, exp)
    os.makedirs(out_dir, exist_ok=True)
    summary, curves = [], []
    keys = sorted(runs)
    # 1) base methods
    for (model, retr, ds, method) in keys:
        rows = list(runs[(model, retr, ds, method)].values())
        labels = load_labels(runs_dir, model, ds)
        sa = ({r["id"]: bool(r.get("_meta", {}).get("should_abstain")) for r in rows}
              if any("should_abstain" in r.get("_meta", {}) for r in rows) else None)
        s = summarize(rows, labels or None, sa)
        s.update(model=model, retriever=retr, dataset=ds, method=method, kind="base")
        summary.append(s)
    # 2) derived methods per (model, retriever, dataset)
    triples = {(m, r, d) for (m, r, d, meth) in keys if r != "none"}
    for (model, retr, ds) in sorted(triples):
        cb = runs.get((model, "none", ds, "closed_book"))
        rag = runs.get((model, retr, ds, "single_rag"))
        labels = load_labels(runs_dir, model, ds)
        if cb and rag:
            ids = sorted(set(cb) & set(rag))
            probe = load_scores(runs_dir, "probe", model, ds)
            meta = {i: {"s_pop": cb[i].get("_meta", {}).get("s_pop")} for i in ids}
            for sig in RT.GATE_SIGNALS:
                if sig == "probe" and not probe:
                    continue
                if sig in ("consistency", "oracle") and not labels:
                    continue
                if sig == "popularity" and ds != "popqa":
                    continue
                sc = RT.signal_scores(sig, ids, cb, labels, probe, meta)
                for c in RT.sweep(sig, ids, cb, rag, sc, labels):
                    c.update(model=model, retriever=retr, dataset=ds, method=f"gate:{sig}")
                    curves.append(c)
                rows = crossfit_gate(sig, ids, cb, rag, sc, labels, lam)
                s = summarize(rows, labels or None, _sa(cb, ids))
                s.update(model=model, retriever=retr, dataset=ds, method=f"gate:{sig}", kind="gate")
                summary.append(s)
            ircot = runs.get((model, retr, ds, "ircot"))
            q = {i: cb[i].get("_question", i) for i in ids}
            hops = {i: 2 if ds in ("hotpotqa", "2wiki", "musique") else 1 for i in ids}
            rows = crossfit_router(ids, cb, rag, ircot, q, hops)
            s = summarize(rows, labels or None, _sa(cb, ids))
            s.update(model=model, retriever=retr, dataset=ds, method="adaptive_rag(router)", kind="router")
            summary.append(s)
        sr = runs.get((model, retr, ds, "selfrag"))
        if sr:
            ids = sorted(sr)
            for tau in np.linspace(0, 1, 21):
                c = summarize(RT.selfrag_rows(ids, sr, tau), labels or None)
                c.update(model=model, retriever=retr, dataset=ds, method="selfrag", tau=float(tau))
                curves.append(c)
    df, cv = pd.DataFrame(summary), pd.DataFrame(curves)
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    cv.to_csv(os.path.join(out_dir, "curves.csv"), index=False)
    # 3) Pareto AUC per (model, retriever, dataset): base points + gate curves
    aucs = []
    for (model, retr, ds), g in df[df.retriever != "none"].groupby(["model", "retriever", "dataset"]):
        cmax = 3.0
        for meth, gg in g.groupby("method"):
            pts = [(r.calls_per_q, r.acc) for r in gg.itertuples()]
            if not cv.empty:
                sub = cv[(cv.model == model) & (cv.retriever == retr) & (cv.dataset == ds) & (cv.method == meth)]
                pts += [(r.calls_per_q, r.acc) for r in sub.itertuples()]
            aucs.append({"model": model, "retriever": retr, "dataset": ds, "method": meth,
                         "frontier_auc": frontier_auc(pareto_frontier(pts), cmax)})
    pd.DataFrame(aucs).to_csv(os.path.join(out_dir, "frontier_auc.csv"), index=False)
    return df, cv


# ---------------------------------------------------------------- figures ---
def plot_pareto(df: pd.DataFrame, cv: pd.DataFrame, dataset: str, retriever: str, path: str, models=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    base = df[(df.dataset == dataset) & ((df.retriever == retriever) | (df.method == "closed_book"))]
    if models:
        base = base[base.model.isin(models)]
    for r in base[base.kind == "base"].itertuples():
        ax.scatter(r.calls_per_q, r.acc, s=28, zorder=3)
        ax.annotate(f"{r.method} ({r.model})", (r.calls_per_q, r.acc), fontsize=6, xytext=(3, 2), textcoords="offset points")
    if not cv.empty:
        sub = cv[(cv.dataset == dataset) & (cv.retriever == retriever)]
        if models:
            sub = sub[sub.model.isin(models)]
        for (m, meth), g in sub.groupby(["model", "method"]):
            front = pareto_frontier([(r.calls_per_q, r.acc) for r in g.itertuples()])
            ax.step([c for c, _ in front], [a for _, a in front], where="post", lw=1, alpha=0.8, label=f"{meth} ({m})")
    ax.set_xlabel("search calls per question")
    ax.set_ylabel("accuracy (cover match)")
    ax.set_title(f"{dataset} - {retriever}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_over_under(df: pd.DataFrame, path: str, retriever: str):
    import matplotlib.pyplot as plt

    g = df[(df.retriever.isin([retriever, "none"])) & df.over_search.notna()]
    g = g.groupby("method")[["over_search", "under_search"]].mean().sort_values("over_search")
    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.22 * len(g))))
    y = np.arange(len(g))
    ax.barh(y - 0.2, g.over_search, height=0.4, label="over-search (searched although known)")
    ax.barh(y + 0.2, g.under_search, height=0.4, label="under-search (no search although unknown)")
    ax.set_yticks(y, g.index, fontsize=7)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--lam", type=float, default=0.1)
    a = ap.parse_args(argv)
    out = os.path.join(a.out, a.exp)
    df, cv = analyze(a.runs, a.exp, out, a.lam)
    for ds in df.dataset.unique():
        for retr in df.retriever.unique():
            if retr != "none":
                plot_pareto(df, cv, ds, retr, os.path.join(out, f"pareto_{ds}_{retr}.pdf"))
    if "over_search" in df:
        for retr in df.retriever.unique():
            if retr != "none":
                plot_over_under(df, os.path.join(out, f"over_under_{retr}.pdf"), retr)
    print(df.to_string(max_rows=200))


if __name__ == "__main__":
    main()
