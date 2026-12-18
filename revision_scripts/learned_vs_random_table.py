"""Rate-matched random baseline for every learned gate, per-dataset gate-vs-random, and TOST power.

usage: python learned_vs_random_table.py OUT_DIR
reads  OUT/s3_main_metrics_with_ci.csv, OUT/s3_random_matched_10seeds.csv, OUT/s3_tost_accuracy_vs_matched_random.csv,
       OUT/s3_learned_superiority_holm.csv, OUT/s2_learned_gate_oof.pkl, OUT/frames/e1_policy_frames.pkl
writes OUT/s10_learned_vs_matched_random.csv, OUT/s10_per_dataset_gate_vs_random.csv, OUT/s10_tost_power.csv

Definitions (all macro over the six datasets, equal weights):
  matched random (exact) = mean_d [ (1-r_d) * acc(closed book)_d + r_d * acc(always)_d ], r_d = gate's call rate on dataset d
  gap closure = (gate - matched random) / (oracle - matched random), oracle = privileged oracle gate (Table e1-main)
  diff vs always: paired difference with 10,000 dataset-stratified bootstrap resamples; TOST vs always at +/-2 points (paired t)
  TOST power (true difference 0): Phi((delta - z.95 se)/se) - Phi(-(delta - z.95 se)/se), se = macro paired SE
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

OUT = sys.argv[1]
M = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
RM = pd.read_csv(os.path.join(OUT, "s3_random_matched_10seeds.csv"))
T = pd.read_csv(os.path.join(OUT, "s3_tost_accuracy_vs_matched_random.csv"))
HO = pd.read_csv(os.path.join(OUT, "s3_learned_superiority_holm.csv"))
LF = pd.read_pickle(os.path.join(OUT, "s2_learned_gate_oof.pkl"))["frames"]
F = pd.read_pickle(os.path.join(OUT, "frames", "e1_policy_frames.pkl"))
DS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
rng = np.random.default_rng(7)
B = 10000
z95 = stats.norm.ppf(0.95)


def per_q(frame, model, pol):
    x = frame[(frame.model == model) & (frame.policy == pol)].set_index(["dataset", "id"]).sort_index()
    return x


def boot_macro_diff(d_by_ds):
    """d_by_ds: dict dataset -> per-question differences; stratified bootstrap of the macro mean."""
    reps = np.zeros(B)
    for ds, v in d_by_ds.items():
        n = len(v); idx = rng.integers(0, n, (B, n))
        reps += v[idx].mean(1) / len(d_by_ds)
    return reps


rows, pdrows = [], []
for model in ["qwen2.5-7b-it", "llama3.1-8b-it"]:
    al = per_q(F, model, "single_rag"); cb = per_q(F, model, "closed_book")
    orc = M[(M.model == model) & (M.policy == "gate:oracle")].iloc[0]
    al_m = M[(M.model == model) & (M.policy == "single_rag")].iloc[0]
    for pol in sorted(p for p in M.policy.unique() if p.startswith("learned:")):
        g = per_q(LF, model, pol)
        m = M[(M.model == model) & (M.policy == pol)].iloc[0]
        rm = RM[(RM.model == model) & (RM.matched_to == pol)].iloc[0]
        t = T[(T.model == model) & (T.gate == pol) & (T.delta == 0.02)].iloc[0]
        h = HO[(HO.model == model) & (HO.gate == pol)].iloc[0]
        # vs always: paired per-question differences
        dd = {ds: (g.loc[ds].acc.values - al.loc[ds].acc.values).astype(float) for ds in DS}
        reps = boot_macro_diff(dd)
        diff_al = float(np.mean([v.mean() for v in dd.values()]))
        se_al = float(np.sqrt(sum(v.var(ddof=1) / len(v) for v in dd.values())) / len(DS))
        n_tot = sum(len(v) for v in dd.values())
        p_lo = 1 - stats.t.cdf((diff_al + 0.02) / se_al, n_tot - 1); p_hi = stats.t.cdf((diff_al - 0.02) / se_al, n_tot - 1)
        rows.append(dict(model=model, gate=pol, target=pol.split(":")[1], learner=pol.split(":")[2], features=pol.split(":")[3],
                         pre_specified=(pol == "learned:g:hgb:D"), acc=m.acc, acc_lo=m.acc_lo, acc_hi=m.acc_hi, calls=m.calls,
                         call_saving_vs_always=1 - m.calls,
                         random_matched_exact=rm.acc_expected, random_matched_10seed_mean=rm.acc_mean, random_matched_10seed_sd=rm.acc_sd,
                         diff_vs_random=t["diff"], diff_vs_random_lo=t.diff_boot_lo95, diff_vs_random_hi=t.diff_boot_hi95,
                         p_vs_random=h.p_superiority_two_sided, p_vs_random_holm24=h.p_sup_holm_learned24,
                         oracle_acc=orc.acc, oracle_calls=orc.calls,
                         gap_closure_pct=100 * (m.acc - rm.acc_expected) / (orc.acc - rm.acc_expected),
                         gap_closure_pct_10seed=100 * (m.acc - rm.acc_mean) / (orc.acc - rm.acc_mean),
                         always_acc=al_m.acc, diff_vs_always=diff_al, diff_vs_always_lo=float(np.quantile(reps, .025)),
                         diff_vs_always_hi=float(np.quantile(reps, .975)), p_tost_vs_always_2pt=max(p_lo, p_hi)))
        # per-dataset gate vs matched random (exact expectation at the gate's own rate on that dataset)
        for ds in DS:
            gd, ad, cd = g.loc[ds], al.loc[ds], cb.loc[ds]
            r = gd.searched.mean()
            exp_q = (1 - r) * cd.acc.values + r * ad.acc.values      # per-question expected accuracy of the random gate
            dq = gd.acc.values - exp_q
            idx = rng.integers(0, len(dq), (B, len(dq))); rep = dq[idx].mean(1)
            pdrows.append(dict(model=model, gate=pol, dataset=ds, gate_acc=gd.acc.mean(), random_matched_exact=exp_q.mean(),
                               always_acc=ad.acc.mean(), call_rate=r, diff=dq.mean(), diff_lo=float(np.quantile(rep, .025)),
                               diff_hi=float(np.quantile(rep, .975))))

L = pd.DataFrame(rows); P = pd.DataFrame(pdrows)
# TOST power for the 14 uncertainty-gate comparisons and the learned gates
U = T[(T.metric == "accuracy") & (T.delta == 0.02)][["model", "gate", "se", "diff"]].copy()
for d in [0.01, 0.02, 0.03]:
    a = (d - z95 * U.se) / U.se
    U[f"power_tost_{int(d * 100)}pt_if_true_diff_0"] = np.clip(stats.norm.cdf(a) - stats.norm.cdf(-a), 0, 1)
U["mde_superiority_80pct_pts"] = 100 * (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * U.se
U["se_pts"] = 100 * U.se
L.to_csv(os.path.join(OUT, "s10_learned_vs_matched_random.csv"), index=False)
P.to_csv(os.path.join(OUT, "s10_per_dataset_gate_vs_random.csv"), index=False)
U.to_csv(os.path.join(OUT, "s10_tost_power.csv"), index=False)
pd.set_option("display.width", 250)
print(L[["model", "gate", "acc", "calls", "random_matched_exact", "random_matched_10seed_mean", "diff_vs_random", "p_vs_random_holm24",
         "gap_closure_pct", "gap_closure_pct_10seed", "diff_vs_always", "diff_vs_always_lo", "diff_vs_always_hi", "p_tost_vs_always_2pt"]].round(3).to_string())
uu = U[U.gate.str.startswith("gate:")]
print("uncertainty gates: se_pts", uu.se_pts.min().round(2), uu.se_pts.max().round(2), "power2", uu.power_tost_2pt_if_true_diff_0.min().round(2),
      uu.power_tost_2pt_if_true_diff_0.max().round(2), "power3", uu.power_tost_3pt_if_true_diff_0.min().round(2), uu.power_tost_3pt_if_true_diff_0.max().round(2),
      "mde", uu.mde_superiority_80pct_pts.min().round(2), uu.mde_superiority_80pct_pts.max().round(2))
print(P[P.gate.isin(["learned:g:hgb:D", "learned:n:lr:D", "learned:n:hgb:D"])].round(3).to_string())
