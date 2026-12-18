"""Collect every headline number used in the v4 manuscript into one JSON
(revision_outputs/headline_numbers.json). verify_claims.py checks the manuscript against it.
Usage: summarize_headlines.py RUNS_DIR FRAMES_DIR OUT_DIR"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from searchcal_lib import (AGENTS, DATASETS, MULTI, READERS, SINGLE, Runs, ci, macro_rate_boot, point_metrics,  # noqa
                           strat_weights)

RUNS, FR, OUT = sys.argv[1:4]
F = pd.read_pickle(os.path.join(FR, "e1_policy_frames.pkl"))
FE = pd.read_pickle(os.path.join(FR, "e1_reader_features.pkl"))
M = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
T = pd.read_csv(os.path.join(OUT, "s3_tost_accuracy_vs_matched_random.csv"))
RM = pd.read_csv(os.path.join(OUT, "s3_random_matched_10seeds.csv"))
AU = pd.read_csv(os.path.join(OUT, "s3_frontier_auc.csv"))
C = pd.read_csv(os.path.join(OUT, "s4_calibration_metrics.csv"))
P = pd.read_csv(os.path.join(OUT, "s1_partition_kfh.csv"))
O = pd.read_csv(os.path.join(OUT, "s1_oracle_ceilings.csv"))
SW = pd.read_csv(os.path.join(OUT, "s5_lambda_mu_sweep.csv"))
L = pd.read_csv(os.path.join(OUT, "s6_answer_length_match.csv"))
E6 = json.load(open(os.path.join(OUT, "s8_e6_exact_stats.json")))
E6d = pd.read_csv(os.path.join(OUT, "s8_e6_derived_metrics.csv"))
LGS = pd.read_csv(os.path.join(OUT, "s2_learned_gates_summary.csv"))
LGL = pd.read_csv(os.path.join(OUT, "s2_learned_gates_lodo.csv"))
H = {}
HEAD = "learned:g:hgb:D"
GATES = ["gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need", "gate:consistency", "gate:probe"]


def mrow(model, pol):
    return M[(M.model == model) & (M.policy == pol)].iloc[0]


for model in READERS:
    k = "qwen" if model.startswith("qwen") else "llama"
    cb, al, orc = mrow(model, "closed_book"), mrow(model, "single_rag"), mrow(model, "gate:oracle")
    H[k] = {"closed_book_acc": cb.acc, "always_acc": al.acc, "always_acc_ci": [al.acc_lo, al.acc_hi],
            "oracle_v3_acc": orc.acc, "oracle_v3_calls": orc.calls, "oracle_v3_acc_ci": [orc.acc_lo, orc.acc_hi],
            "oracle_gain_over_always_pts": 100 * (orc.acc - al.acc),
            "oracle_call_saving_vs_always": 1 - orc.calls}
    o = O[O.model == model].iloc[0]
    H[k].update(ceiling_greedy_acc=o.oracle_greedy_acc, ceiling_greedy_calls=o.oracle_greedy_calls,
                ceiling_mincall_acc=o.oracle_mincall_acc, ceiling_mincall_calls=o.oracle_mincall_calls)
    g = M[(M.model == model) & M.policy.isin(GATES)]
    H[k]["unc_gates_acc_range"] = [g.acc.min(), g.acc.max()]
    H[k]["unc_gates_calls_range"] = [g.calls.min(), g.calls.max()]
    t = T[(T.model == model) & T.gate.isin(GATES) & (T.delta == 0.02)]
    H[k]["unc_gates_diff_vs_matched_random_pts_range"] = [100 * t["diff"].min(), 100 * t["diff"].max()]
    H[k]["unc_gates_p_tost_range_delta002"] = [t.p_tost.min(), t.p_tost.max()]
    H[k]["unc_gates_p_sup_holm_min"] = t.p_sup_holm_primary.min()
    H[k]["unc_gates_p_sup_unadj_min"] = t.p_superiority_two_sided.min()
    for pol in [HEAD, "learned:n:lr:D", "learned:n:hgb:D"]:
        r = mrow(model, pol)
        tt = T[(T.model == model) & (T.gate == pol) & (T.delta == 0.02)].iloc[0]
        rnd = RM[(RM.model == model) & (RM.matched_to == pol)].iloc[0]
        d = {"acc": r.acc, "acc_ci": [r.acc_lo, r.acc_hi], "em": r.em, "calls": r.calls, "osr": r.osr, "usr": r.usr, "rh": r.rh,
             "diff_vs_matched_random_pts": 100 * tt["diff"], "diff_ci95_pts": [100 * tt.diff_boot_lo95, 100 * tt.diff_boot_hi95],
             "p_superiority": tt.p_superiority_two_sided, "random_matched_acc_mean": rnd.acc_mean, "random_matched_acc_sd": rnd.acc_sd,
             "gap_closed_vs_always_pct": 100 * (r.acc - al.acc) / (orc.acc - al.acc),
             "gap_closed_vs_matched_random_pct": 100 * (r.acc - rnd.acc_expected) / (orc.acc - rnd.acc_expected),
             "call_saving_vs_always": 1 - r.calls}
        lo = LGL[(LGL.model == model) & (LGL.policy == pol)].iloc[0]
        d["lodo_acc"], d["lodo_calls"] = lo.lodo_acc, lo.lodo_calls
        H[k][pol] = d
    seeds = LGS[(LGS.model == model) & LGS.policy.str.startswith(HEAD + ":cvseed")]
    H[k][HEAD]["cvseed_acc_range"] = [min(seeds.acc.min(), H[k][HEAD]["acc"]), max(seeds.acc.max(), H[k][HEAD]["acc"])]
    # random v3 gate and matched random to oracle
    r3 = mrow(model, "gate:random")
    H[k]["random_v3_acc"], H[k]["random_v3_calls"] = r3.acc, r3.calls
    # HR(theta) with bootstrap CI
    X = FE[FE.model == model].sort_values(["dataset", "id"])
    ds_codes = X.dataset.values
    W = strat_weights(ds_codes, 10000, seed=99).astype(np.float32)
    Kv = (X.n_correct.values >= 6).astype(float)
    Km = Kv * (X.rag_acc.values == 0)
    hr_b = macro_rate_boot(W, ds_codes, Km, Kv)
    pr = P[(P.model == model) & (P.dataset == "ALL")].iloc[0]
    H[k]["HR_theta_pooled"] = pr.HR_theta
    hr_macro = np.mean([P[(P.model == model) & (P.dataset == d)].HR_theta.iloc[0] for d in DATASETS])
    H[k]["HR_theta_macro"] = hr_macro
    H[k]["HR_theta_macro_ci"] = list(ci(hr_b))
    H[k]["p_K"], H[k]["p_U"], H[k]["p_A"], H[k]["p_F"], H[k]["p_H"] = pr.p_K, pr.p_U, pr.p_A, pr.p_F, pr.p_H
    # calibration
    cn = C[(C.model == model) & (C.target == "n(x)=1[not K]")]
    cg = C[(C.model == model) & (C.target.str.startswith("gain"))]
    unc = ["verbal_conf", "p_need", "probe", "consistency", "mean_logprob", "min_prob", "neg_entropy"]
    H[k]["calib_n_auroc_unc_range"] = [cn[cn.score.isin(unc)].auroc.min(), cn[cn.score.isin(unc)].auroc.max()]
    H[k]["calib_n_auroc_learned_D"] = cn[cn.score.isin(["learned:n:lr:D", "learned:n:hgb:D"])].auroc.max()
    H[k]["calib_n_ece_raw_range"] = [cn.ece_uniform10_raw.min(), cn.ece_uniform10_raw.max()]
    H[k]["calib_n_ece_iso_range"] = [cn.ece_uniform10_isotonic.min(), cn.ece_uniform10_isotonic.max()]
    H[k]["calib_n_brier_iso_range"] = [cn.brier_isotonic.min(), cn.brier_isotonic.max()]
    H[k]["calib_n_brier_base"] = cn.brier_base_rate.iloc[0]
    H[k]["calib_gain_auroc_unc_range"] = [cg[cg.score.isin(unc)].auroc.min(), cg[cg.score.isin(unc)].auroc.max()]
    H[k]["calib_gain_auroc_learned_g_range"] = [cg[cg.score.str.startswith("learned:g")].auroc.min(), cg[cg.score.str.startswith("learned:g")].auroc.max()]
    H[k]["calib_gain_base_rate"] = cg.base_rate.iloc[0]
    # AUC
    a3 = AU[(AU.model == model) & (AU.cmax == 3.0) & AU.policy.isin(GATES)]
    a1 = AU[(AU.model == model) & (AU.cmax == 1.0) & AU.policy.isin(GATES)]
    H[k]["auc3_unc_diff_vs_random_range"] = [a3.diff_vs_random.min(), a3.diff_vs_random.max()]
    H[k]["auc1_unc_diff_vs_random_range"] = [a1.diff_vs_random.min(), a1.diff_vs_random.max()]
    # sweep at lambda 0.1, mu 0
    s = SW[(SW.model == model) & (SW.lam == 0.1) & (SW.mu == 0)].set_index("policy")
    H[k]["U_l01"] = {p: float(s.loc[p, "U"]) for p in s.index}

# agents (E1/E2)
ag = M[0:0]
AG = []
for model, (meth, nice) in AGENTS.items():
    m = point_metrics(F[(F.model == model) & (F.policy == meth)])
    AG.append(dict(model=model, name=nice, **m))
AG = pd.DataFrame(AG).set_index("model")
H["agents"] = AG[["name", "acc", "em", "single", "multi", "calls", "osr", "usr", "rh", "hr_v3", "words_mean"]].to_dict(orient="index")
rl = AG.drop(index=["selfrag-7b"])
q_al = mrow("qwen2.5-7b-it", "single_rag")
qwen_single = point_metrics(F[(F.model == "qwen2.5-7b-it") & (F.policy == "single_rag")])
mh = rl.drop(index=["zerosearch-7b", "hiprag-7b"])
H["agents_summary"] = {
    "multi_range_excl_zero_hiprag": [mh.multi.min(), mh.multi.max()], "qwen_always_multi": qwen_single["multi"],
    "multi_gain_pts_range": [100 * (mh.multi.min() - qwen_single["multi"]), 100 * (mh.multi.max() - qwen_single["multi"])],
    "single_range_excl_hiprag": [rl.drop(index=["hiprag-7b"]).single.min(), rl.drop(index=["hiprag-7b"]).single.max()],
    "qwen_always_single": qwen_single["single"],
    "osr_range_rl": [rl.osr.min(), rl.osr.max()], "rh_range_rl": [rl.rh.min(), rl.rh.max()],
    "hr_v3_range_rl": [rl.hr_v3.min(), rl.hr_v3.max()], "calls_range_rl": [rl.calls.min(), rl.calls.max()],
    "best_qwen_family_agent_acc_excl_hiprag": rl.drop(index=["hiprag-7b"]).acc.max(),
}
# paired bootstrap: Search-R1 vs Qwen single-call on single-hop and multi-hop (same questions)
s1 = F[(F.model == "searchr1-7b") & (F.policy == "searchr1")].sort_values(["dataset", "id"])
q1 = F[(F.model == "qwen2.5-7b-it") & (F.policy == "single_rag")].sort_values(["dataset", "id"])
assert (s1.id.values == q1.id.values).all()
d = s1.acc.values - q1.acc.values
dc = s1.dataset.values
W = strat_weights(dc, 10000, seed=5).astype(np.float32)
for name, dss in [("single", SINGLE), ("multi", MULTI), ("nq", ["nq"]), ("hotpotqa", ["hotpotqa"])]:
    msk = np.isin(dc, dss)
    b = macro_rate_boot(W[:, msk], dc[msk], d[msk], np.ones(msk.sum()))
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    H.setdefault("searchr1_vs_qwen_always", {})[name] = {"diff": float(np.mean([d[dc == x].mean() for x in dss])),
                                                       "ci": list(ci(b)), "p_boot": float(max(p, 1 / len(b)))}
# answer length
Lq = L.set_index(["model", "policy"])
H["length"] = {"hiprag_words_mean": Lq.loc[("hiprag-7b", "hiprag"), "words_mean"], "hiprag_em": Lq.loc[("hiprag-7b", "hiprag"), "em"],
               "selfrag_em": Lq.loc[("selfrag-7b", "selfrag"), "em"], "selfrag_words_mean": Lq.loc[("selfrag-7b", "selfrag"), "words_mean"],
               "other_agents_words_range": [L[L.policy.isin(["searchr1", "r1searcher", "research", "asearcher", "stepsearch", "zerosearch"])].words_mean.min(),
                                            L[L.policy.isin(["searchr1", "r1searcher", "research", "asearcher", "stepsearch", "zerosearch"])].words_mean.max()],
               "hiprag_frac_cover1_em0": Lq.loc[("hiprag-7b", "hiprag"), "frac_cover1_em0"]}
H["e6"] = E6["spearman"]
H["e6_derived"] = E6d[["model", "balanced_acc", "macro_f1", "call_f1", "dec_acc"]].set_index("model").to_dict(orient="index")
# E4 with bootstrap CIs (per method, per cap, macro over nq/hotpotqa/musique)
R = Runs(RUNS)
e4 = []
for model, meth in [("searchr1-7b", "searchr1"), ("r1searcher-7b", "r1searcher"), ("research-7b", "research"), ("stepsearch-7b", "stepsearch"),
                    ("hiprag-7b", "hiprag"), ("qwen2.5-7b-it", "prompted_searchr1"), ("qwen2.5-7b-it", "ircot")]:
    for cap in [0, 1, 2, 4]:
        rows = []
        for ds in ["nq", "hotpotqa", "musique"]:
            run = R.run("e4", model, "e5", ds, f"{meth}_cap{cap}")
            rows += [(ds, i, r["acc"], r["n_calls"]) for i, r in sorted(run.items())]
        X = pd.DataFrame(rows, columns=["dataset", "id", "acc", "calls"])
        Wc = strat_weights(X.dataset.values, 10000, seed=11).astype(np.float32)
        b = macro_rate_boot(Wc, X.dataset.values, X.acc.values.astype(float), np.ones(len(X)))
        e4.append(dict(model=model, method=meth, cap=cap, acc=X.groupby("dataset").acc.mean().mean(), acc_lo=ci(b)[0], acc_hi=ci(b)[1],
                       calls=X.groupby("dataset").calls.mean().mean(), max_calls=int(X.calls.max())))
E4 = pd.DataFrame(e4)
E4.to_csv(os.path.join(OUT, "e4_budget_with_ci.csv"), index=False)
H["e4_cap_respected"] = bool((E4.max_calls <= E4.cap.where(E4.cap > 0, 0)).all())
p = E4.pivot_table(index=["model", "method"], columns="cap", values="acc")
H["e4_acc2_over_acc4_range_pct"] = [100 * (p[2] / p[4]).min(), 100 * (p[2] / p[4]).max()]
H["e4_max_ci_halfwidth"] = float(((E4.acc_hi - E4.acc_lo) / 2).max())
json.dump(H, open(os.path.join(OUT, "headline_numbers.json"), "w"), indent=1, default=float)
print(json.dumps({k: H[k] for k in ["qwen", "llama"]}, indent=1, default=float)[:6000])
print(json.dumps({k: H[k] for k in ["agents_summary", "searchr1_vs_qwen_always", "length", "e4_cap_respected", "e4_acc2_over_acc4_range_pct", "e4_max_ci_halfwidth"]}, indent=1, default=float))

# Holm across the 24 learned-gate configurations (superiority vs matched random, delta-independent)
sys.path.insert(0, os.path.dirname(__file__))
from an_stats import holm  # noqa: E402
TL = T[(T.delta == 0.02) & T.gate.str.startswith("learned:")].copy()
TL["p_sup_holm_learned24"] = holm(TL.p_superiority_two_sided.values)
TL[["model", "gate", "diff", "p_superiority_two_sided", "p_sup_holm_learned24"]].to_csv(os.path.join(OUT, "s3_learned_superiority_holm.csv"), index=False)
for model in READERS:
    k = "qwen" if model.startswith("qwen") else "llama"
    for pol in [HEAD, "learned:n:lr:D", "learned:n:hgb:D"]:
        H[k][pol]["p_sup_holm_learned24"] = float(TL[(TL.model == model) & (TL.gate == pol)].p_sup_holm_learned24.iloc[0])
json.dump(H, open(os.path.join(OUT, "headline_numbers.json"), "w"), indent=1, default=float)
print(TL.round(4).to_string())
