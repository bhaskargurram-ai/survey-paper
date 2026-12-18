"""Build per-question policy frames for E1 (all readers, gates, router, agents).
Gate and router rows are produced by the repository's own cross-fitting code
(wts.analysis.crossfit_gate / crossfit_router, 5 folds, lambda=0.1) so they are
identical to the rows behind the v3 tables.

Usage: python build_frames.py RUNS_DIR REPO_SRC OUT_PARQUET_DIR
"""
import os
import sys

import numpy as np
import pandas as pd

RUNS, SRC, OUT = sys.argv[1:4]
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))
from wts import routers as RT  # noqa: E402
from wts.analysis import crossfit_gate, crossfit_router  # noqa: E402

from searchcal_lib import AGENTS, DATASETS, READER_METHODS, READERS, Runs, policy_frame  # noqa: E402

os.makedirs(OUT, exist_ok=True)
R = Runs(RUNS)
frames = []
cbfeat = []
for model in READERS:
    labs = {ds: R.labels(model, ds) for ds in DATASETS}
    cbs = {ds: R.run("e1", model, "none", ds, "closed_book") for ds in DATASETS}
    rags = {ds: R.run("e1", model, "e5", ds, "single_rag") for ds in DATASETS}
    a1 = {ds: {i: r["acc"] for i, r in rags[ds].items()} for ds in DATASETS}
    for meth, nice in READER_METHODS.items():
        rows = {ds: (cbs[ds] if meth == "closed_book" else R.run("e1", model, "e5", ds, meth)) for ds in DATASETS}
        frames.append(policy_frame(rows, labs, a1, meth, model, {"kind": "base"}))
    # gates and router via repo code
    gate_rows = {sig: {} for sig in RT.GATE_SIGNALS}
    router_rows = {}
    for ds in DATASETS:
        cb, rag, lab = cbs[ds], rags[ds], labs[ds]
        ids = sorted(set(cb) & set(rag))
        probe = R.probe(model, ds)
        meta = {i: {"s_pop": cb[i].get("_meta", {}).get("s_pop")} for i in ids}
        for sig in RT.GATE_SIGNALS:
            if sig == "popularity":
                continue
            sc = RT.signal_scores(sig, ids, cb, lab, probe, meta)
            rows = crossfit_gate(sig, ids, cb, rag, sc, lab, 0.1)
            gate_rows[sig][ds] = {r["id"]: r for r in rows}
        ircot = R.run("e1", model, "e5", ds, "ircot")
        q = {i: cb[i].get("_question", i) for i in ids}
        hops = {i: 2 if ds in ("hotpotqa", "2wiki", "musique") else 1 for i in ids}
        router_rows[ds] = {r["id"]: r for r in crossfit_router(ids, cb, rag, ircot, q, hops)}
        for i in ids:
            c = cb[i]
            x = c.get("extra", {})
            cbfeat.append({"model": model, "dataset": ds, "id": i, "question": c.get("_question", ""),
                           "cb_answer": c.get("answer", ""), "cb_gen_tokens": c.get("gen_tokens", 0),
                           "cb_prompt_tokens": c.get("prompt_tokens", 0),
                           "mean_logprob": x.get("mean_logprob", np.nan), "min_prob": x.get("min_prob", np.nan),
                           "mean_entropy": x.get("mean_entropy", np.nan), "verbal_conf": x.get("verbal_conf", np.nan),
                           "p_need": x.get("p_need", np.nan),
                           "signal_prompt_tokens": x.get("signal_prompt_tokens", 0),
                           "signal_gen_tokens": x.get("signal_gen_tokens", 0),
                           "probe": (probe or {}).get(i, np.nan), "consistency": lab[i]["consistency"],
                           "n_correct": lab[i]["n_correct"], "a0g": float(lab[i]["cb_greedy_correct"]),
                           "cb_acc": c["acc"], "cb_em": c["em"], "rag_acc": rag[i]["acc"], "rag_em": rag[i]["em"],
                           "rag_tokens": rag[i]["prompt_tokens"] + rag[i]["gen_tokens"],
                           "cb_tokens": c["prompt_tokens"] + c["gen_tokens"],
                           "cb_abstained": float(bool(c.get("abstained"))),
                           "rag_abstained": float(bool(rag[i].get("abstained"))),
                           "cb_f1": c.get("f1", np.nan), "rag_f1": rag[i].get("f1", np.nan),
                           "rag_answer": rag[i].get("answer", ""), "gold": "|".join(c.get("_answers", []))})
    for sig, by_ds in gate_rows.items():
        if by_ds:
            frames.append(policy_frame(by_ds, labs, a1, f"gate:{sig}", model, {"kind": "gate"}))
    frames.append(policy_frame(router_rows, labs, a1, "adaptive_rag(router)", model, {"kind": "router"}))

for model, (meth, nice) in AGENTS.items():
    labs = {ds: R.labels(model, ds) for ds in DATASETS}
    rows = {ds: R.run("e1", model, "e5", ds, meth) for ds in DATASETS}
    frames.append(policy_frame(rows, labs, None, meth, model, {"kind": "agent"}))
    if model != "selfrag-7b":
        cbr = {ds: R.run("e1", model, "none", ds, "closed_book") for ds in DATASETS}
        frames.append(policy_frame(cbr, labs, None, "closed_book", model, {"kind": "agent_cb"}))

F = pd.concat(frames, ignore_index=True)
F.to_pickle(os.path.join(OUT, "e1_policy_frames.pkl"))
pd.DataFrame(cbfeat).to_pickle(os.path.join(OUT, "e1_reader_features.pkl"))
print(F.groupby(["model", "policy"]).size().to_string())
