"""G6 (CPU part) - one-time held-out test of the pre-specified learned gate on fresh questions.

Fits each gate on ALL 3,000 E1 questions of a reader (threshold chosen on 5-fold out-of-fold predictions of
those questions, maximising U_{0.1}), freezes it, and applies it once to the fresh questions written by
g6_heldout_questions.py. Primary: the pre-specified gate (gain target, gradient-boosted trees, D features).
Secondary (labelled as such): the other D-feature gates.

usage: python g6_score_heldout.py --frames revision_outputs/frames --heldout RUNS_HELDOUT \
           --lib revision_scripts --out g6_results.json
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True, help="folder with e1_reader_features.csv.gz (or .pkl)")
ap.add_argument("--heldout", required=True)
ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision_scripts"),
                help="path to revision_scripts (for an_learned.py); default: ../revision_scripts next to gpu_bundle")
ap.add_argument("--out", default="g6_results.json")
ap.add_argument("--B", type=int, default=10000)
a = ap.parse_args()
if not os.path.exists(os.path.join(a.lib, "an_learned.py")):
    sys.exit(f"an_learned.py not found in {a.lib}: pass --lib pointing to the revision_scripts folder (repo branch v5-revision or gpu_bundle zip)")
sys.path.insert(0, a.lib)
from an_learned import build_X, fit_predict, pick_tau  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

DATASETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
GATES = [("g", "hgb", True), ("g", "lr", False), ("n", "hgb", False), ("n", "lr", False)]
rng = np.random.default_rng(11)


def jl(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def fresh_features(model):
    rows = []
    for ds in DATASETS:
        cb = jl(os.path.join(a.heldout, "e1", model, "none", ds, "closed_book.jsonl"))
        rag = jl(os.path.join(a.heldout, "e1", model, "e5", ds, "single_rag.jsonl"))
        lab = jl(os.path.join(a.heldout, "labels", model, ds + ".jsonl"))
        probe = {i: r["score"] for i, r in jl(os.path.join(a.heldout, "probe", model, ds + ".jsonl")).items()}
        for i in sorted(set(cb) & set(rag) & set(lab)):
            c, x = cb[i], cb[i].get("extra", {})
            rows.append({"model": model, "dataset": ds, "id": i, "question": c.get("_question", ""), "cb_answer": c.get("answer", ""),
                         "cb_gen_tokens": c.get("gen_tokens", 0), "mean_logprob": x.get("mean_logprob", np.nan),
                         "min_prob": x.get("min_prob", np.nan), "mean_entropy": x.get("mean_entropy", np.nan),
                         "verbal_conf": x.get("verbal_conf", np.nan), "p_need": x.get("p_need", np.nan),
                         "probe": probe.get(i, np.nan), "consistency": lab[i]["consistency"], "n_correct": lab[i]["n_correct"],
                         "a0g": float(lab[i]["cb_greedy_correct"]), "cb_acc": c["acc"], "rag_acc": rag[i]["acc"],
                         "cb_abstained": float(bool(c.get("abstained")))})
    return pd.DataFrame(rows)


def boot_macro(vals, ds):
    """10,000 dataset-stratified bootstrap resamples of a macro mean of per-question values."""
    reps = np.zeros(a.B)
    for d in DATASETS:
        v = vals[ds == d]
        reps += v[rng.integers(0, len(v), (a.B, len(v)))].mean(1) / len(DATASETS)
    return float(np.quantile(reps, .025)), float(np.quantile(reps, .975))


def load_features(d):
    """Portable CSV first (pickles do not load across pandas major versions), pickle as fallback."""
    csv = os.path.join(d, "e1_reader_features.csv.gz")
    if os.path.exists(csv):
        f = pd.read_csv(csv, keep_default_na=False, na_values=[""])
        for c in f.columns:
            if f[c].dtype == object:
                f[c] = f[c].fillna("")
        return f
    return pd.read_pickle(os.path.join(d, "e1_reader_features.pkl"))


F = load_features(a.frames)
res = {"note": "one-time test on fresh questions; gates fitted on all 3,000 E1 questions and frozen", "readers": {}}
for model in ["qwen2.5-7b-it", "llama3.1-8b-it"]:
    tr = F[F.model == model].reset_index(drop=True)
    te = fresh_features(model)
    if te.empty:
        print("no held-out files for", model); continue
    Xtr, Xte = build_X(tr)["D"], build_X(te)["D"][build_X(tr)["D"].columns]
    strata = tr.dataset.astype(str).values + "_" + np.where(tr.n_correct >= 6, "K", np.where(tr.n_correct <= 2, "U", "A"))
    ds = te.dataset.values
    out = {"n_fresh": int(len(te)), "per_dataset_n": te.dataset.value_counts().to_dict()}
    macro = lambda v: float(np.mean([v[ds == d].mean() for d in DATASETS]))
    out["closed_book_acc"], out["always_acc"] = macro(te.cb_acc.values), macro(te.rag_acc.values)
    for target, kind, pre in GATES:
        y = (tr.n_correct.values < 6).astype(int) if target == "n" else (tr.rag_acc.values - tr.a0g.values)
        oof = np.full(len(tr), np.nan)
        for itr, ite in StratifiedKFold(5, shuffle=True, random_state=0).split(Xtr.values, strata):
            oof[ite] = fit_predict(kind, target, Xtr.values[itr], y[itr], Xtr.values[ite], 0)
        tau = pick_tau(oof, tr.cb_acc.values, tr.rag_acc.values, 0.1)
        s = fit_predict(kind, target, Xtr.values, y, Xte.values, 0)
        r = s > tau
        acc = np.where(r, te.rag_acc.values, te.cb_acc.values)
        rate = {d: r[ds == d].mean() for d in DATASETS}
        rnd = np.array([(1 - rate[d]) * c + rate[d] * g for d, c, g in zip(ds, te.cb_acc.values, te.rag_acc.values)])
        name = f"learned:{target}:{kind}:D"
        out[name] = {"pre_specified": pre, "tau": float(tau), "acc": macro(acc), "acc_ci": boot_macro(acc, ds),
                     "calls": macro(r.astype(float)), "diff_vs_always": macro(acc - te.rag_acc.values),
                     "diff_vs_always_ci": boot_macro(acc - te.rag_acc.values, ds),
                     "random_matched_exact": macro(rnd), "diff_vs_random": macro(acc - rnd), "diff_vs_random_ci": boot_macro(acc - rnd, ds)}
        print(model, name, "PRIMARY" if pre else "secondary", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items()})
    res["readers"][model] = out
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
