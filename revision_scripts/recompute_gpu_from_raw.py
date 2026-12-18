"""Recompute the GPU-side tables (G3 label stability, G4 = E6 rerun, G5 native-format agent labels, G6 held-out gate test)
from the raw per-question JSONL files, and compare every value with the tables imported from the author's GPU summary
(revision_outputs/gpu_v5/*.csv, written by import_gpu_results.py).

G1 (balanced E5) is not covered: its raw archive (raw_g1_e5_abst2x2.tgz) was not available to the revision.

usage: python recompute_gpu_from_raw.py RAW_G6 RAW_E6 FRAMES GPU_V5 LIB OUT_DIR
  RAW_G6  folder holding heldout/ (unpacked raw_g6_heldout.tgz)
  RAW_E6  folder holding e6/, labels_m16_T0.7/, labels_m16_T1.0/, labels_native/ (unpacked raw_e6_labels.tgz)
  FRAMES  revision_outputs/frames (E1 per-question frames)
  GPU_V5  revision_outputs/gpu_v5 (imported tables)
  LIB     revision_scripts (for an_learned.py; G6 is scored by gpu_bundle/g6_score_heldout.py)
writes OUT_DIR/{g3,g4,g5}_recomputed.csv, g4_spearman_recomputed.json, g6_recomputed.json, recomputed_vs_imported.csv

Bootstrap intervals for G4 use their own resampling stream (10,000 resamples, seed 0), so an interval end can differ
from the author's in the last printed digit; point estimates do not depend on resampling.
"""
import itertools, json, os, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import cohen_kappa_score

RAW6, RAWE, FR, GP, LIB, OUT = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
DS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
READERS = ["qwen2.5-7b-it", "llama3.1-8b-it"]
F = pd.read_csv(f"{FR}/e1_reader_features.csv.gz", keep_default_na=False, na_values=[""])
P = pd.read_csv(f"{FR}/e1_policy_frames.csv.gz", keep_default_na=False, na_values=[""])
lab8 = lambda k: np.where(k >= 6, "K", np.where(k <= 2, "U", "A"))
labsh = lambda c, m: np.where(c / m >= 0.75, "K", np.where(c / m <= 0.25, "U", "A"))
kau = lambda v: "/".join(str(int((v == L).sum())) for L in "KAU")

# ---------------- G3: label stability (paper m=8 labels vs 16 fresh samples at T=1 and T=0.7; split halves of the T=1 draw)
g3 = []
for m in READERS:
    f = F[F.model == m].set_index("id")
    per = []
    for d in DS:
        a = pd.read_json(f"{RAWE}/labels_m16_T1.0/{m}/{d}.jsonl", lines=True).set_index("id")
        b = pd.read_json(f"{RAWE}/labels_m16_T0.7/{m}/{d}.jsonl", lines=True).set_index("id")
        assert len(a) == 500 and set(a.index) == set(b.index) and set(a.index) <= set(f.index), (m, d)
        ca, cb = np.array(a.correct.tolist(), bool), np.array(b.loc[a.index].correct.tolist(), bool)
        assert ca.shape == (500, 16) and cb.shape == (500, 16)
        per.append(pd.DataFrame({"ds": d, "m8": lab8(f.loc[a.index].n_correct.values), "t1": labsh(ca.sum(1), 16),
                                 "t07": labsh(cb.sum(1), 16), "h1": lab8(ca[:, :8].sum(1)), "h2": lab8(ca[:, 8:].sum(1))}))
    x = pd.concat(per)
    kap = lambda u, v: [cohen_kappa_score(x[x.ds == d][u], x[x.ds == d][v]) for d in DS]
    kk = kap("m8", "t1")
    g3.append(dict(reader=m, m8=kau(x.m8), m16_T1=kau(x.t1), m16_T07=kau(x.t07), agree_m8_m16_T1=(x.m8 == x.t1).mean(),
                   kappa_m8_m16_T1=np.mean(kk), kappa_min=min(kk), kappa_max=max(kk), kappa_m8_m16_T07=np.mean(kap("m8", "t07")),
                   kappa_split_half_T1=np.mean(kap("h1", "h2")), kappa_T07_vs_T1=np.mean(kap("t07", "t1"))))
G3R = pd.DataFrame(g3); G3R.to_csv(f"{OUT}/g3_recomputed.csv", index=False)

# ---------------- G5: agent labels in each agent's own trained format; OSR from the agent's E1 run
AG = {"searchr1-7b": "Search-R1", "r1searcher-7b": "R1-Searcher", "research-7b": "ReSearch", "asearcher-7b": "ASearcher",
      "stepsearch-7b": "StepSearch", "zerosearch-7b": "ZeroSearch", "hiprag-7b": "HiPRAG"}
g5 = []
for am, name in AG.items():
    e = P[(P.model == am) & (P.policy == am.replace("-7b", ""))].set_index("id")
    nat = pd.concat([pd.read_json(f"{RAWE}/labels_native/{am}/{d}.jsonl", lines=True) for d in DS]).set_index("id")
    assert len(nat) == 3000 and set(nat.index) == set(e.index), am
    nl, ol = lab8(nat.n_correct.values), lab8(e.loc[nat.index].n_correct.values)
    sr = e.loc[nat.index].searched.astype(float).values
    g5.append(dict(agent=name, KAU_orig=kau(ol), KAU_native=kau(nl), greedy_orig=e.loc[nat.index].a0g.astype(float).mean(),
                   greedy_native=nat.cb_greedy_correct.astype(float).mean(), osr_orig=sr[ol == "K"].mean(), osr_native=sr[nl == "K"].mean()))
G5R = pd.DataFrame(g5); G5R.to_csv(f"{OUT}/g5_recomputed.csv", index=False)


# ---------------- G4: E6 rerun from per-request records
def auroc(s, y):  # ties count one half
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def f1(pred, y):
    tp = (pred & y).sum(); return 2 * tp / (pred.sum() + y.sum()) if pred.sum() + y.sum() else 0.0


def own_policy(m):
    return "prompted_searchr1" if m in READERS else m.replace("-7b", "")


def osr_macro(m):  # E2 OSR as in the paper: mean over datasets with at least one known question
    e = P[(P.model == m) & (P.policy == own_policy(m))]
    return np.nanmean([g.searched[g.n_correct >= 6].astype(float).mean() if (g.n_correct >= 6).any() else np.nan for _, g in e.groupby("dataset")])


rng, B, rows = np.random.default_rng(0), 10000, []
for m in READERS + list(AG):
    w = pd.read_json(f"{RAWE}/e6/{m}/when2call.jsonl", lines=True); b = pd.read_json(f"{RAWE}/e6/{m}/bfcl_irrelevance.jsonl", lines=True)
    assert len(w) == 1000 and len(b) == 240, m
    y, c = w.should_call.values.astype(bool), w.called.values.astype(bool)
    oc, uc = c[~y].mean(), (~c[y]).mean()
    idx = rng.integers(0, 1000, (B, 1000))
    bal_b = np.array([1 - ((c[i][~y[i]]).mean() + (~c[i][y[i]]).mean()) / 2 for i in idx])
    au_b = np.array([auroc(w.p_need.values[i], y[i].astype(int)) for i in idx])
    rows.append(dict(model=m, call_rate=c.mean(), over_call=oc, under_call=uc, dec_acc=(c == y).mean(), bal_acc=1 - (oc + uc) / 2,
                     bal_lo=np.quantile(bal_b, .025), bal_hi=np.quantile(bal_b, .975), macro_f1=(f1(c, y) + f1(~c, ~y)) / 2,
                     call_f1=f1(c, y), bfcl_over_call=b.called.astype(bool).mean(), auroc_pneed=auroc(w.p_need.values, y.astype(int)),
                     au_lo=np.quantile(au_b, .025), au_hi=np.quantile(au_b, .975),
                     auroc_verbal=auroc(-w.verbal_conf_no_tool.values, y.astype(int)),  # lower confidence without a tool = more need
                     e2_osr=osr_macro(m), e1_calls=P[(P.model == m) & (P.policy == own_policy(m))].calls.astype(float).mean()))
G4R = pd.DataFrame(rows); G4R.to_csv(f"{OUT}/g4_recomputed.csv", index=False)


def exact_perm(x, z):  # two-sided exact permutation test of Spearman's rho over all n! orderings
    r0 = spearmanr(x, z).correlation; xr, zr = rankdata(x), rankdata(z)
    n = sum(abs(np.corrcoef(xr, zr[list(p)])[0, 1]) >= abs(r0) - 1e-12 for p in itertools.permutations(range(len(x))))
    return float(r0), n / float(np.prod(range(1, len(x) + 1)))


sp = {"osr": exact_perm(G4R.e2_osr.values, G4R.over_call.values), "calls": exact_perm(G4R.e1_calls.values, G4R.over_call.values)}
json.dump(sp, open(f"{OUT}/g4_spearman_recomputed.json", "w"), indent=1)

# ---------------- G6: score the held-out questions with the released scorer
bundle = os.path.join(os.path.dirname(os.path.abspath(LIB)), "gpu_bundle", "g6_score_heldout.py")
r = subprocess.run([sys.executable, bundle, "--frames", FR, "--heldout", f"{RAW6}/heldout", "--lib", LIB, "--out", f"{OUT}/g6_recomputed.json"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr
g6 = json.load(open(f"{OUT}/g6_recomputed.json"))["readers"]
for m in READERS:
    assert g6[m]["n_fresh"] == 3000 and set(g6[m]["per_dataset_n"].values()) == {500}
    ids = set().union(*[set(pd.read_json(f"{RAW6}/heldout/e1/{m}/none/{d}/closed_book.jsonl", lines=True).id) for d in DS])
    assert not ids & set(F[F.model == m].id), f"{m}: held-out questions overlap E1"

# ---------------- compare with the imported tables
cmp = []
add = lambda task, item, imp, rec: cmp.append(dict(task=task, item=item, imported=float(imp), recomputed=float(rec)))
RM = {"Qwen2.5-7B-It": "qwen2.5-7b-it", "Llama-3.1-8B-It": "llama3.1-8b-it"}
GM = {"Gain target, boosted trees (pre-specified)": "learned:g:hgb:D", "Gain target, logistic": "learned:g:lr:D",
      "Need target, boosted trees": "learned:n:hgb:D", "Need target, logistic": "learned:n:lr:D"}
for t in pd.read_csv(f"{GP}/g6.csv").itertuples():
    o = g6[RM[t.reader]]; g = o[GM[t.gate]]; k = f"{t.reader} {GM[t.gate]}"
    for a, v in [("acc", g["acc"]), ("acc_lo", g["acc_ci"][0]), ("acc_hi", g["acc_ci"][1]), ("calls", g["calls"]),
                 ("diff_vs_always", g["diff_vs_always"]), ("diff_vs_always_lo", g["diff_vs_always_ci"][0]), ("diff_vs_always_hi", g["diff_vs_always_ci"][1]),
                 ("random_matched", g["random_matched_exact"]), ("diff_vs_random", g["diff_vs_random"]), ("diff_vs_random_lo", g["diff_vs_random_ci"][0]),
                 ("diff_vs_random_hi", g["diff_vs_random_ci"][1]), ("closed_book_acc", o["closed_book_acc"]), ("always_acc", o["always_acc"])]:
        add("G6", f"{k} {a}", getattr(t, a), v)
R4 = G4R.set_index("model")
NM = lambda s: RM.get(s, s.lower().replace("-", "") + "-7b")
for t in pd.read_csv(f"{GP}/g4.csv").itertuples():
    x = R4.loc[NM(t.model)]
    for a, b in [("call_rate", "call_rate"), ("over_call", "over_call"), ("under_call", "under_call"), ("decision_acc", "dec_acc"),
                 ("balanced_acc", "bal_acc"), ("balanced_acc_lo", "bal_lo"), ("balanced_acc_hi", "bal_hi"), ("macro_f1", "macro_f1"),
                 ("call_f1", "call_f1"), ("bfcl_over_call", "bfcl_over_call"), ("auroc_pneed", "auroc_pneed"), ("auroc_pneed_lo", "au_lo"),
                 ("auroc_pneed_hi", "au_hi"), ("auroc_verbal", "auroc_verbal"), ("e2_osr", "e2_osr")]:
        add("G4", f"{t.model} {a}", getattr(t, a), x[b])
S = json.load(open(f"{GP}/g4_spearman.json"))
for a, v in [("rho_osr", sp["osr"][0]), ("p_osr", sp["osr"][1]), ("rho_calls", sp["calls"][0]), ("p_calls", sp["calls"][1])]:
    add("G4", a, S[a], v)
R3 = G3R.set_index("reader")
for t in pd.read_csv(f"{GP}/g3.csv").itertuples():
    x = R3.loc[RM[t.reader]]
    for a, b in [("agreement_m8_m16_T1", "agree_m8_m16_T1"), ("kappa_m8_m16_T1", "kappa_m8_m16_T1"), ("kappa_m8_m16_T07", "kappa_m8_m16_T07"),
                 ("kappa_split_half", "kappa_split_half_T1"), ("kappa_T07_vs_T1", "kappa_T07_vs_T1")]:
        add("G3", f"{t.reader} {a}", getattr(t, a), x[b])
    for c, col in [("m8_T1", "m8"), ("m16_T1", "m16_T1"), ("m16_T07", "m16_T07")]:
        for L, v in zip("KAU", map(int, x[col].split("/"))):
            add("G3", f"{t.reader} {L}_{c}", getattr(t, f"{L}_{c}"), v)
R5 = G5R.set_index("agent")
for t in pd.read_csv(f"{GP}/g5.csv").itertuples():
    x = R5.loc[t.agent]
    for kind, col in [("original", "KAU_orig"), ("native", "KAU_native")]:
        for L, v in zip("KAU", map(int, x[col].split("/"))):
            add("G5", f"{t.agent} {L}_{kind}", getattr(t, f"{L}_{kind}"), v)
    for a, b in [("greedy_acc_original", "greedy_orig"), ("greedy_acc_native", "greedy_native"), ("osr_original", "osr_orig"), ("osr_native", "osr_native")]:
        add("G5", f"{t.agent} {a}", getattr(t, a), x[b])
CMP = pd.DataFrame(cmp)
prec = CMP.imported.map(lambda v: 0 if v == int(v) else min(3, len(repr(v).split(".")[1])))
CMP["abs_diff"] = (CMP.imported - CMP.recomputed).abs()
CMP["within_rounding"] = CMP.abs_diff <= 0.5 * 10.0 ** (-prec) + 1e-9
CMP["bootstrap_interval_end"] = CMP.item.str.contains(r"_lo$|_hi$")
CMP.to_csv(f"{OUT}/recomputed_vs_imported.csv", index=False)
print(CMP.groupby("task").agg(values=("within_rounding", "size"), within_rounding=("within_rounding", "sum")).to_string())
print(CMP[~CMP.within_rounding].to_string() if (~CMP.within_rounding).any() else "every value within rounding")
