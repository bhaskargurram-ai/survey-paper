"""G6 (GPU part) - fresh questions for a one-time held-out test of the pre-specified learned gate.

Draws 500 NEW questions per dataset (seed 1) from the same splits, excluding every E1 question (seed 0), and
runs, for both readers, exactly what the gate's features need: closed_book (greedy draft, token statistics,
verbal confidence, P(need)), single_rag (a1), necessity labels (8 samples at T=1) and the hidden-state probe.
The probe is trained on the ORIGINAL E1 questions of the same dataset (their labels) and applied to the fresh
ones, so nothing about the fresh questions is used for fitting.

Usage: python g6_heldout_questions.py --config configs/e1_main.yaml --orig-runs RUNS_E1 --out RUNS_HELDOUT [--stage all]
       then (CPU) python g6_score_heldout.py --frames revision_outputs/frames --heldout RUNS_HELDOUT --out g6_results.json
Outputs: RUNS_HELDOUT/{e1/<reader>/{none,e5}/<ds>/{closed_book,single_rag}.jsonl, labels/<reader>/<ds>.jsonl, probe/<reader>/<ds>.jsonl, heldout_ids.json}
Cost: estimate only; about the closed-book + single-call + labels part of notebooks 02-03 for 3,000 questions,
1-2 GPU-hours per reader by the repository timing table.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import yaml

from wts import prompts as P
from wts.data import load_qa
from wts.labels import necessity_labels
from wts.methods.base import Ctx
from wts.routers import train_probe
from wts.runner import build_llm, build_retriever, load_data, out_path, retr_tag, run_method
from wts.utils import append_jsonl, read_jsonl, write_jsonl

READERS = ["qwen2.5-7b-it", "llama3.1-8b-it"]


def fresh_data(cfg, n, seed):
    orig = load_data(cfg["data"])
    out = {}
    for ds, exs in orig.items():
        # load_qa matches exclude_ids against the RAW dataset id, while Example.id is "name:split:raw_id"
        raw = {e.id.split(":", 2)[2] for e in exs}
        out[ds] = load_qa(ds, split=cfg["data"].get("split"), n=n, seed=seed, cache_dir=cfg["data"].get("cache_dir"),
                          exclude_ids=raw)
        assert not ({e.id for e in out[ds]} & {e.id for e in exs}), f"{ds}: fresh questions overlap the E1 questions"
    return orig, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--orig-runs", required=True, help="the released runs/ directory (labels of the E1 questions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stage", choices=["all", "gen", "probe"], default="all")
    ap.add_argument("--only-model", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg2 = dict(cfg, out_dir=a.out, exp="e1")
    if a.only_model is None:
        for tag in READERS:
            for st in (["gen", "probe"] if a.stage == "all" else [a.stage]):
                subprocess.run([sys.executable, *sys.argv, "--stage", st, "--only-model", tag])
        sys.exit(0)
    mcfg = next(m for m in cfg["models"] if m["tag"] == a.only_model)
    orig, fresh = fresh_data(cfg, a.n, a.seed)
    os.makedirs(a.out, exist_ok=True)
    json.dump({ds: [e.id for e in exs] for ds, exs in fresh.items()}, open(os.path.join(a.out, "heldout_ids.json"), "w"))
    if a.stage == "gen":
        llm = build_llm(mcfg)
        rcfg = cfg["retriever"]
        ctx = Ctx(llm=llm, retriever=build_retriever(rcfg), seed=cfg.get("seed", 0))
        for ds, exs in fresh.items():
            for method in ["closed_book", "single_rag"]:
                run_method(method, exs, ctx, out_path(cfg2, mcfg["tag"], "none" if method == "closed_book" else retr_tag(rcfg), ds, method))
            p = os.path.join(a.out, "labels", mcfg["tag"], ds + ".jsonl")
            if not os.path.exists(p):
                lc = cfg.get("labels", {})
                append_jsonl(p, necessity_labels(llm, exs, n=lc.get("n", 8), temperature=lc.get("temperature", 1.0)))
    else:
        from wts.llm import HFBackend
        hf = HFBackend(mcfg["hf"], dtype="bfloat16")
        for ds in fresh:
            p = os.path.join(a.out, "probe", mcfg["tag"], ds + ".jsonl")
            if os.path.exists(p):
                continue
            lab = {r["id"]: r for r in read_jsonl(os.path.join(a.orig_runs, "labels", mcfg["tag"], ds + ".jsonl"))}
            def X_of(exs):
                return hf.hidden_states([hf.chat([{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": P.closed_book(e.question)}])
                                         for e in exs], layers=(-8, -16), bs=16)
            Xtr = X_of(orig[ds]); ytr = np.array([bool(lab[e.id]["cb_greedy_correct"]) for e in orig[ds]])
            clf = train_probe(Xtr, ytr)
            s = clf.predict_proba(X_of(fresh[ds]))[:, 1]
            write_jsonl(p, [{"id": e.id, "score": float(v)} for e, v in zip(fresh[ds], s)])
            print(mcfg["tag"], ds, "probe done", flush=True)
