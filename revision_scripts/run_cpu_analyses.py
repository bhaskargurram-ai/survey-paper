"""SEARCHCAL v4 revision: all CPU-only analyses from the released per-question runs.

Usage:
  python run_cpu_analyses.py --runs RUNS_DIR --frames FRAMES_DIR --out OUT_DIR [--only s1,s2,...] [--boot 10000]
Sections:
  s1 partition/sensitivity/HR-RH/decomposition   s2 learned gates (nested CV, LODO)
  s3 random matched + bootstrap + TOST/Holm + AUC s4 calibration
  s5 lambda/mu sweeps                            s6 lengths, per-dataset, subsample stability
  s7 E3 stratified by K/F/H                      s8 E6 exact statistics (from reported values)
  s9 audit templates
Deterministic seeds throughout. Headline learned gate fixed a priori: target g, HGB, features D.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from searchcal_lib import (AGENTS, DATASETS, MULTI, READERS, READER_METHODS, SINGLE, Runs, ci, frontier_auc,  # noqa
                           macro_rate_boot, point_metrics, policy_frame, strat_weights)
import an_kfh, an_learned, an_stats, an_calib  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--frames", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--only", default="s1,s2,s3,s4,s5,s6,s7,s8,s9")
ap.add_argument("--boot", type=int, default=10000)
A = ap.parse_args()
SEC = set(A.only.split(","))
OUT = A.out
os.makedirs(OUT, exist_ok=True)
F = pd.read_pickle(os.path.join(A.frames, "e1_policy_frames.pkl"))
FE = pd.read_pickle(os.path.join(A.frames, "e1_reader_features.pkl"))
# canonical order: dataset, id
FE = FE.sort_values(["model", "dataset", "id"]).reset_index(drop=True)
F = F.sort_values(["model", "policy", "dataset", "id"]).reset_index(drop=True)
LAM = 0.1
HEAD = ("g", "hgb", "D")
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def save(obj, name):
    p = os.path.join(OUT, name)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False)
    else:
        json.dump(obj, open(p, "w"), indent=1, default=float)


def learned_frame(feats_m, decision, name, model, featset):
    d = decision.astype(bool)
    df = pd.DataFrame({
        "policy": name, "model": model, "dataset": feats_m.dataset.values, "id": feats_m.id.values,
        "acc": np.where(d, feats_m.rag_acc, feats_m.cb_acc), "em": np.where(d, feats_m.rag_em, feats_m.cb_em),
        "f1": np.where(d, feats_m.rag_f1, feats_m.cb_f1), "calls": d.astype(float), "searched": d.astype(float),
        "tokens": an_learned.gate_tokens(feats_m, d, featset).astype(float),
        "abstained": np.where(d, feats_m.rag_abstained, feats_m.cb_abstained),
        "answer": np.where(d, feats_m.rag_answer, feats_m.cb_answer), "n_correct": feats_m.n_correct.values,
        "a0g": feats_m.a0g.values, "a1": feats_m.rag_acc.values, "kind": "learned"})
    df["label"] = np.where(df.n_correct >= 6, "K", np.where(df.n_correct <= 2, "U", "A"))
    df["words"] = df.answer.map(lambda s: len(str(s).split()))
    df["chars"] = df.answer.map(lambda s: len(str(s)))
    return df


# ======================================================================= s1
if "s1" in SEC:
    t0 = time.time()
    P = an_kfh.partition_table(F, FE)
    save(P, "s1_partition_kfh.csv")
    pols = ["single_rag", "ircot", "prompted_searchr1", "gate:random", "gate:verbal_conf", "gate:mean_logprob",
            "gate:consistency", "gate:probe", "gate:oracle", "adaptive_rag(router)"]
    S = an_kfh.sensitivity(F, FE, pols)
    save(S, "s1_label_sensitivity.csv")
    O = an_kfh.oracle_ceilings(FE)
    save(O, "s1_oracle_ceilings.csv")
    D = an_kfh.decomposition(F, FE)
    save(D, "s1_remark1_decomposition.csv")
    log("s1: partition ALL rows\n", P[P.dataset == "ALL"][["model", "n", "p_K", "p_U", "p_A", "p_F", "p_H", "HR_theta"]].round(3).to_string())
    log("s1: oracle ceilings\n", O.round(3).to_string())
    log("s1: max identity error", D.abs_identity_error.max(), "per-dataset max", D.max_abs_identity_error_per_dataset.max())
    log("s1 done %.1fs" % (time.time() - t0))

# ======================================================================= s2
LG = {}
if "s2" in SEC or "s3" in SEC or "s4" in SEC or "s5" in SEC or "s6" in SEC:
    lg_path = os.path.join(OUT, "s2_learned_gate_oof.pkl")
    if "s2" in SEC or not os.path.exists(lg_path):
        t0 = time.time()
        store, rows, folds_info, lodo_rows, frames = {}, [], [], [], []
        for model in READERS:
            fm = FE[FE.model == model].reset_index(drop=True)
            Xs = an_learned.build_X(fm)
            for target, kind, fs in itertools.product(["n", "g"], ["lr", "hgb"], ["Q", "D", "DSC"]):
                sc, dec, fid, info, inner = an_learned.nested_cv(fm, Xs[fs], target, kind, LAM, seed=0)
                name = f"learned:{target}:{kind}:{fs}"
                store[(model, name)] = dict(score=sc, decision=dec, fold=fid, inner=inner)
                info["model"], info["policy"] = model, name
                folds_info.append(info)
                fr = learned_frame(fm, dec, name, model, fs)
                frames.append(fr)
                m = point_metrics(fr)
                ls, ldec = an_learned.lodo(fm, Xs[fs], target, kind, LAM, seed=0)
                lf = learned_frame(fm, ldec, name + ":LODO", model, fs)
                lm = point_metrics(lf)
                store[(model, name + ":LODO")] = dict(score=ls, decision=ldec)
                frames.append(lf)
                rows.append(dict(model=model, policy=name, target=target, kind=kind, features=fs, **m))
                lodo_rows.append(dict(model=model, policy=name, **{"lodo_" + k: v for k, v in lm.items()}))
                log(f"s2 {model} {name}: acc={m['acc']:.4f} calls={m['calls']:.3f} | LODO acc={lm['acc']:.4f} calls={lm['calls']:.3f}")
            # CV-seed robustness of the headline gate (5 outer-CV seeds)
            for seed in range(1, 5):
                sc, dec, fid, info, inner = an_learned.nested_cv(fm, Xs[HEAD[2]], HEAD[0], HEAD[1], LAM, seed=seed)
                m = point_metrics(learned_frame(fm, dec, "h", model, HEAD[2]))
                rows.append(dict(model=model, policy=f"learned:{':'.join(HEAD)}:cvseed{seed}", target=HEAD[0], kind=HEAD[1], features=HEAD[2], **m))
        pd.to_pickle(dict(store=store, frames=pd.concat(frames, ignore_index=True)), lg_path)
        save(pd.DataFrame(rows), "s2_learned_gates_summary.csv")
        save(pd.DataFrame(lodo_rows), "s2_learned_gates_lodo.csv")
        save(pd.concat(folds_info), "s2_learned_gates_fold_thresholds.csv")
        log("s2 done %.1fs" % (time.time() - t0))
    LG = pd.read_pickle(lg_path)

# ======================================================================= s3
if "s3" in SEC:
    t0 = time.time()
    LF = LG["frames"]
    head_name = "learned:" + ":".join(HEAD)
    gates = ["gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need",
             "gate:consistency", "gate:probe"]
    main_rows, tost_rows, rnd_rows, auc_rows = [], [], [], []
    B = A.boot
    for model in READERS:
        fm = FE[FE.model == model].reset_index(drop=True)
        ds_codes = fm.dataset.values
        W = strat_weights(ds_codes, B, seed=12345).astype(np.float32)
        never = fm.cb_acc.values
        always = fm.rag_acc.values

        def pol_frame(p):
            if p.startswith("learned:"):
                g = LF[(LF.model == model) & (LF.policy == p)]
            else:
                g = F[(F.model == model) & (F.policy == p)]
            return g.set_index(["dataset", "id"]).loc[list(zip(fm.dataset, fm.id))].reset_index()

        policies = list(READER_METHODS) + ["adaptive_rag(router)", "gate:random"] + gates + \
            [p for p in LF[LF.model == model].policy.unique() if not p.endswith("LODO")] + ["gate:oracle"]
        an = point_metrics(pol_frame("closed_book"))["acc"]
        aa = point_metrics(pol_frame("single_rag"))["acc"]
        for p in policies:
            g = pol_frame(p)
            m = point_metrics(g, an, aa)
            c = an_stats.boot_policy(g, W, ds_codes, never_vec=never, always_vec=always)
            row = dict(model=model, policy=p, **m)
            for k, (lo, hi) in c.items():
                row[k + "_lo"], row[k + "_hi"] = lo, hi
            main_rows.append(row)
        # random gates matched to each gate's realised per-dataset call rate, 10 seeds
        targets = gates + ["gate:random", "gate:oracle", head_name] + \
            [p for p in LF[LF.model == model].policy.unique() if not p.endswith("LODO") and p != head_name]
        for p in targets:
            g = pol_frame(p)
            rate = g.groupby("dataset").searched.mean().to_dict()
            R, exp_acc = an_stats.random_matched(fm, rate)
            rnd_rows.append(dict(model=model, matched_to=p, rate=float(np.mean(list(rate.values()))),
                                 acc_mean=R.acc.mean(), acc_sd=R.acc.std(ddof=1), acc_lo=R.acc.quantile(0.025), acc_hi=R.acc.quantile(0.975),
                                 em_mean=R.em.mean(), em_sd=R.em.std(ddof=1), single_mean=R.single.mean(), multi_mean=R.multi.mean(),
                                 acc_expected=float(exp_acc.mean()), gate_acc=float(g.acc.mean())))
            d = g.acc.values - exp_acc
            sup = an_stats.stats.ttest_1samp(d, 0.0)
            bd = macro_rate_boot(W, ds_codes, d, np.ones(len(d)))
            for delta in (0.01, 0.02, 0.03):
                t = an_stats.tost_paired(d, delta)
                tost_rows.append(dict(model=model, gate=p, metric="accuracy", delta=delta, rate=float(np.mean(list(rate.values()))),
                                      diff_boot_lo95=ci(bd)[0], diff_boot_hi95=ci(bd)[1], p_superiority_two_sided=float(sup.pvalue), **t))
        # frontier AUC (cmax=3 as in v3 and cmax=1) for gates vs the expected random line
        Wd = {ds: W[:, ds_codes == ds] for ds in DATASETS}
        cb_ds = {ds: fm[fm.dataset == ds].cb_acc.values for ds in DATASETS}
        rag_ds = {ds: fm[fm.dataset == ds].rag_acc.values for ds in DATASETS}
        skip_scores = {"gate:verbal_conf": fm.verbal_conf, "gate:mean_logprob": fm.mean_logprob, "gate:min_prob": fm.min_prob,
                       "gate:neg_entropy": -fm.mean_entropy, "gate:no_need": 1 - fm.p_need, "gate:consistency": fm.consistency,
                       "gate:probe": fm.probe, "gate:oracle": fm.a0g}
        for p in LF[LF.model == model].policy.unique():
            if p.endswith("LODO"):
                continue
            sc = LG["store"][(model, p)]["score"]
            skip_scores[p] = pd.Series(-sc)
        nB = B
        Wd_small = {ds: w[:nB] for ds, w in Wd.items()}
        for cmax in (3.0, 1.0):
            rl = np.mean([an_stats.random_line_auc(cb_ds[ds].mean(), rag_ds[ds].mean(), cmax, 21) for ds in DATASETS])
            rl_b = np.zeros(nB)
            for ds in DATASETS:
                n = len(cb_ds[ds])
                cbm = (Wd_small[ds] @ cb_ds[ds]) / n
                ragm = (Wd_small[ds] @ rag_ds[ds]) / n
                rl_b += np.array([an_stats.random_line_auc(cbm[b], ragm[b], cmax, 21) for b in range(nB)])
            rl_b /= len(DATASETS)
            auc_rows.append(dict(model=model, policy="random (expected line)", cmax=cmax, auc=rl, lo=ci(rl_b)[0], hi=ci(rl_b)[1]))
            for p, s in skip_scores.items():
                s = np.asarray(s, float)
                mats = an_stats.gate_curve_matrix({ds: np.nan_to_num(s[ds_codes == ds], nan=0.0) for ds in DATASETS})
                a = an_stats.auc_point(mats, cb_ds, rag_ds, cmax)
                ab = an_stats.auc_boot(mats, cb_ds, rag_ds, Wd_small, cmax)
                diff_b = ab - rl_b
                row = dict(model=model, policy=p, cmax=cmax, auc=a, lo=ci(ab)[0], hi=ci(ab)[1],
                           diff_vs_random=a - rl, diff_lo=ci(diff_b)[0], diff_hi=ci(diff_b)[1])
                t = an_stats.tost_from_boot(a - rl, diff_b, 0.02)
                row.update({"tost_" + k: v for k, v in t.items()})
                auc_rows.append(row)
        log(f"s3 {model} done {time.time() - t0:.1f}s")
    M = pd.DataFrame(main_rows)
    T = pd.DataFrame(tost_rows)
    # Holm-Bonferroni across the 14 primary comparisons (7 uncertainty gates x 2 readers) per delta,
    # and separately across all comparisons per delta
    T["family"] = np.where(T.gate.isin(gates), "uncertainty_gates", "other")
    T["p_tost_holm_primary"] = np.nan
    T["p_tost_holm_all"] = np.nan
    for delta, g in T.groupby("delta"):
        prim = g[g.family == "uncertainty_gates"]
        T.loc[prim.index, "p_tost_holm_primary"] = an_stats.holm(prim.p_tost.values)
        T.loc[g.index, "p_tost_holm_all"] = an_stats.holm(g.p_tost.values)
    T["p_sup_holm_primary"] = np.nan
    for delta, g in T.groupby("delta"):
        prim = g[g.family == "uncertainty_gates"]
        T.loc[prim.index, "p_sup_holm_primary"] = an_stats.holm(prim.p_superiority_two_sided.values)
    AU = pd.DataFrame(auc_rows)
    au_prim = AU[AU.policy.isin(gates) & (AU.cmax == 3.0)]
    AU["tost_p_holm_primary"] = np.nan
    AU.loc[au_prim.index, "tost_p_holm_primary"] = an_stats.holm(au_prim.tost_p_tost.values)
    au_prim1 = AU[AU.policy.isin(gates) & (AU.cmax == 1.0)]
    AU.loc[au_prim1.index, "tost_p_holm_primary"] = an_stats.holm(au_prim1.tost_p_tost.values)
    save(M, "s3_main_metrics_with_ci.csv")
    save(T, "s3_tost_accuracy_vs_matched_random.csv")
    save(pd.DataFrame(rnd_rows), "s3_random_matched_10seeds.csv")
    save(AU, "s3_frontier_auc.csv")
    # random-gate curve (10 seeds) over a rate grid for figures
    curve = []
    for model in READERS:
        fm = FE[FE.model == model].reset_index(drop=True)
        for rho in np.linspace(0, 1, 21):
            R, _ = an_stats.random_matched(fm, {ds: rho for ds in DATASETS})
            curve.append(dict(model=model, rate=rho, acc_mean=R.acc.mean(), acc_sd=R.acc.std(ddof=1),
                              acc_lo=R.acc.min(), acc_hi=R.acc.max()))
    save(pd.DataFrame(curve), "s3_random_curve_10seeds.csv")
    log("s3 TOST delta=0.02 primary:\n", T[(T.delta == 0.02) & (T.family == "uncertainty_gates")][["model", "gate", "diff", "ci90_lo", "ci90_hi", "p_tost", "p_tost_holm_primary"]].round(4).to_string())
    log("s3 done %.1fs" % (time.time() - t0))

# ======================================================================= s4
if "s4" in SEC:
    t0 = time.time()
    extra = {}
    for (model, p), v in LG["store"].items():
        if p.endswith("LODO"):
            continue
        tgt = p.split(":")[1]
        sc = v["score"]
        if tgt == "n":
            extra[(model, p)] = (sc, sc)            # P(n=1) is already a probability
        else:
            extra[(model, p)] = (sc, None)          # expected gain: not a probability
    fe_sorted = FE.sort_values(["model", "dataset", "id"]).reset_index(drop=True)
    C, REL = an_calib.calibration_table(fe_sorted, extra)
    save(C, "s4_calibration_metrics.csv")
    save(REL, "s4_reliability_bins.csv")
    log("s4 n(x):\n", C[C.target == "n(x)=1[not K]"][["model", "score", "base_rate", "auroc", "auprc", "brier_raw", "ece_uniform10_raw",
                                                     "brier_isotonic", "ece_uniform10_isotonic", "ece_adaptive10_isotonic", "brier_base_rate"]].round(3).to_string())
    log("s4 done %.1fs" % (time.time() - t0))

# ======================================================================= s5
if "s5" in SEC:
    t0 = time.time()
    sys.path.insert(0, os.environ.get("WTS_SRC", ""))
    from wts.analysis import folds as repo_folds  # noqa
    LAMS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    MUS = [0, 0.5, 1.0, 2.0, 5.0]
    skipcols = {"verbal_conf": lambda f: f.verbal_conf.values, "mean_logprob": lambda f: f.mean_logprob.values,
                "consistency": lambda f: f.consistency.values, "probe": lambda f: f.probe.values,
                "no_need": lambda f: 1 - f.p_need.values}
    rows = []
    for model in READERS:
        fm = FE[FE.model == model].reset_index(drop=True)
        cb, rag = fm.cb_acc.values, fm.rag_acc.values
        cab, rab = fm.cb_abstained.values, fm.rag_abstained.values
        fold_of = np.zeros(len(fm), int)
        for ds in DATASETS:
            idx = np.where(fm.dataset.values == ds)[0]
            ids = list(fm.id.values[idx])
            for j, test in enumerate(repo_folds(ids, 5)):
                ts = set(test)
                for k in idx:
                    if fm.id.values[k] in ts:
                        fold_of[k] = j
        for lam, mu in itertools.product(LAMS, MUS):
            def U(acc, calls, ab):
                return acc - lam * calls - mu * (1 - acc) * (1 - ab)
            # fixed policies
            for p in ["closed_book", "single_rag", "ircot", "prompted_searchr1", "adaptive_rag(router)"]:
                g = F[(F.model == model) & (F.policy == p)]
                u = np.mean([U(x.acc.values, x.calls.values, x.abstained.values).mean() for _, x in g.groupby("dataset")])
                rows.append(dict(model=model, lam=lam, mu=mu, policy=p, U=u, call_rate=g.searched.mean(), abst_rate=g.abstained.mean(), tau_sd=np.nan))
            # oracle (privileged)
            # privileged Proposition-1 oracle: retrieve iff (1+mu)(a1-a0) > lam (uses both a0 and a1)
            r = (1 + mu) * (rag - cb) > lam
            if lam == 0 and mu == 0:
                r = rag > cb
            acc = np.where(r, rag, cb)
            rows.append(dict(model=model, lam=lam, mu=mu, policy="oracle (privileged)", U=U(acc, r, np.where(r, rab, cab)).mean(),
                             call_rate=r.mean(), abst_rate=np.where(r, rab, cab).mean(), tau_sd=np.nan))
            # uncertainty gates and learned headline: threshold cross-fitted per (lam, mu) with repo folds
            scores = {k: -f(fm) for k, f in skipcols.items()}      # retrieve iff need-score > tau
            scores["learned:" + ":".join(HEAD)] = LG["store"][(model, "learned:" + ":".join(HEAD))]["score"]
            for name, s in scores.items():
                s = np.nan_to_num(np.asarray(s, float), nan=np.nanmedian(s))
                dec = np.zeros(len(fm), bool)
                taus = []
                sd_ds = []
                for ds in DATASETS:
                    dmask = fm.dataset.values == ds
                    t_ds = []
                    for j in range(5):
                        te = dmask & (fold_of == j)
                        tr = dmask & (fold_of != j)
                        tau = an_learned.pick_tau(s[tr], cb[tr], rag[tr], lam, mu, cab[tr], rab[tr], 21)
                        taus.append(np.mean(s[tr] > tau))     # implied training call rate (scale-free)
                        t_ds.append(taus[-1])
                        dec[te] = s[te] > tau
                    sd_ds.append(np.std(t_ds, ddof=1))
                acc = np.where(dec, rag, cb)
                ab = np.where(dec, rab, cab)
                rows.append(dict(model=model, lam=lam, mu=mu, policy=name if name.startswith("learned") else "gate:" + name,
                                 U=U(acc, dec, ab).mean(), call_rate=dec.mean(), abst_rate=ab.mean(),
                                 tau_sd=float(np.mean(sd_ds)), acc=acc.mean()))
            # random gate: best constant rate chosen by cross-fitting (expected value)
            dec_rate = []
            uu = []
            sd_ds = []
            for ds in DATASETS:
                dmask = fm.dataset.values == ds
                n0 = len(dec_rate)
                for j in range(5):
                    te = dmask & (fold_of == j)
                    tr = dmask & (fold_of != j)
                    best = max(np.linspace(0, 1, 21), key=lambda q: (U((1 - q) * cb[tr] + q * rag[tr], q, 0 * cb[tr])).mean() if mu == 0
                               else (U((1 - q) * cb[tr] + q * rag[tr], q, (1 - q) * cab[tr] + q * rab[tr])).mean())
                    dec_rate.append(best)
                    uu.append(U((1 - best) * cb[te] + best * rag[te], best, (1 - best) * cab[te] + best * rab[te]))
                sd_ds.append(np.std(dec_rate[n0:], ddof=1))
            rows.append(dict(model=model, lam=lam, mu=mu, policy="random (expected, cross-fitted rate)", U=float(np.mean(np.concatenate(uu))),
                             call_rate=float(np.mean(dec_rate)), abst_rate=np.nan, tau_sd=float(np.mean(sd_ds))))
        log(f"s5 {model} {time.time() - t0:.1f}s")
    save(pd.DataFrame(rows), "s5_lambda_mu_sweep.csv")
    log("s5 done")

# ======================================================================= s6
if "s6" in SEC:
    t0 = time.time()
    LF = LG["frames"]
    ALLF = pd.concat([F, LF[~LF.policy.str.endswith("LODO")]], ignore_index=True)
    rows, pd_rows, stab = [], [], []
    for (model, p), g in ALLF.groupby(["model", "policy"]):
        cover_not_em = ((g.acc == 1) & (g.em == 0)).mean()
        rows.append(dict(model=model, policy=p, words_mean=g.words.mean(), words_median=g.words.median(), words_p95=g.words.quantile(0.95),
                         chars_mean=g.chars.mean(), chars_median=g.chars.median(), chars_p95=g.chars.quantile(0.95),
                         cover=point_metrics(g)["acc"], em=point_metrics(g)["em"], f1=g.groupby("dataset").f1.mean().mean(),
                         cover_minus_em=point_metrics(g)["acc"] - point_metrics(g)["em"], frac_cover1_em0=cover_not_em,
                         tokens_per_correct=point_metrics(g)["tokens_per_correct"]))
        for ds, gg in g.groupby("dataset"):
            K = gg.n_correct >= 6
            U = gg.n_correct <= 2
            pd_rows.append(dict(model=model, policy=p, dataset=ds, acc=gg.acc.mean(), em=gg.em.mean(), calls=gg.calls.mean(),
                                osr=gg.searched[K].mean() if K.any() else np.nan,
                                usr=((gg.searched == 0) & (gg.abstained == 0))[U].mean() if U.any() else np.nan,
                                rh=((gg.searched == 1) & (gg.acc == 0))[K].mean() if K.any() else np.nan,
                                words=gg.words.mean()))
        # subsample stability: 5 disjoint 100-question folds per dataset (seed 0)
        rng = np.random.default_rng(0)
        fold_acc = np.zeros(5)
        n_ds = g.dataset.nunique()
        for ds, gg in g.groupby("dataset"):
            perm = rng.permutation(len(gg))
            for j in range(5):
                fold_acc[j] += gg.acc.values[perm[j::5]].mean() / n_ds
        stab.append(dict(model=model, policy=p, acc_full=point_metrics(g)["acc"], fold_acc_mean=fold_acc.mean(),
                         fold_acc_sd=fold_acc.std(ddof=1), fold_acc_min=fold_acc.min(), fold_acc_max=fold_acc.max()))
    save(pd.DataFrame(rows), "s6_answer_length_match.csv")
    save(pd.DataFrame(pd_rows), "s6_per_dataset.csv")
    save(pd.DataFrame(stab), "s6_subsample_stability.csv")
    log("s6 done %.1fs" % (time.time() - t0))

# ======================================================================= s7
if "s7" in SEC:
    t0 = time.time()
    R = Runs(A.runs)
    e3ds = ["nq", "popqa", "hotpotqa", "musique"]
    retrs = ["bm25", "bm25_e5rerank", "e5", "e5+deg0.5"]
    pol = [("qwen2.5-7b-it", m) for m in ["single_rag", "ircot", "flare@0.5", "prompted_searchr1"]] + \
          [("searchr1-7b", "searchr1"), ("r1searcher-7b", "r1searcher"), ("hiprag-7b", "hiprag")]
    fq = FE[FE.model == "qwen2.5-7b-it"].set_index("id")
    rows = []
    for model, meth in pol:
        per = {}
        for rt in retrs:
            recs = []
            for ds in e3ds:
                run = R.run("e3", model, rt, ds, meth)
                lab = R.labels(model, ds)
                for i, r in run.items():
                    nc = lab[i]["n_correct"]
                    if model == "qwen2.5-7b-it":
                        a1 = fq.loc[i, "rag_acc"]
                        cell = "K" if nc >= 6 else ("A" if nc > 2 else ("F" if a1 == 1 else "H"))
                    else:
                        cell = "K" if nc >= 6 else ("A" if nc > 2 else "U")
                    recs.append(dict(dataset=ds, id=i, cell=cell, acc=r["acc"], calls=r["n_calls"]))
            per[rt] = pd.DataFrame(recs).set_index(["dataset", "id"]).sort_index()
        base = per["e5"]
        for rt in retrs:
            X = per[rt].loc[base.index]
            for cell in sorted(base.cell.unique()) + ["ALL"]:
                m = np.ones(len(base), bool) if cell == "ALL" else (base.cell.values == cell)
                da = X.acc.values[m] - base.acc.values[m]
                dc = X.calls.values[m] - base.calls.values[m]
                ds_codes = np.asarray(base.index.get_level_values(0))[m]
                W = strat_weights(ds_codes, 10000, seed=7).astype(np.float32)
                # pooled mean over the stratum (same estimator as the point value), resampling within dataset
                bda = (W @ da.astype(np.float32)) / W.sum(1) if rt != "e5" else np.zeros(2)
                bdc = (W @ dc.astype(np.float32)) / W.sum(1) if rt != "e5" else np.zeros(2)
                rows.append(dict(model=model, method=meth, retriever=rt, cell=cell, n=int(m.sum()),
                                 acc=X.acc.values[m].mean(), calls=X.calls.values[m].mean(),
                                 d_acc=da.mean(), d_acc_lo=ci(bda)[0], d_acc_hi=ci(bda)[1],
                                 d_calls=dc.mean(), d_calls_lo=ci(bdc)[0], d_calls_hi=ci(bdc)[1]))
    save(pd.DataFrame(rows), "s7_e3_stratified_kfh.csv")
    log("s7 done %.1fs" % (time.time() - t0))

# ======================================================================= s8
if "s8" in SEC:
    from scipy.stats import spearmanr, rankdata
    # E6 per-request runs are NOT in the release; we use the values printed in v3 Table e6
    # (rounded to 2 decimals) for over-calling/call rates and recompute E2 OSR and E1 calls/q exactly
    # from the per-question runs (prompted agent for the two readers, own method for agents).
    E6 = pd.DataFrame([
        ("r1searcher-7b", 0.17, 0.17, 0.83, 0.59, 0.21, 0.71, 0.49, 0.99), ("asearcher-7b", 0.29, 0.26, 0.66, 0.59, 0.39, 0.72, 0.53, 1.00),
        ("stepsearch-7b", 0.30, 0.28, 0.65, 0.59, 0.19, 0.73, 0.47, 1.00), ("zerosearch-7b", 0.34, 0.29, 0.58, 0.61, 0.40, 0.70, 0.49, 0.99),
        ("searchr1-7b", 0.35, 0.33, 0.61, 0.57, 0.40, 0.67, 0.48, 1.00), ("qwen2.5-7b-it", 0.70, 0.56, 0.03, 0.63, 0.27, 0.79, 0.47, 0.81),
        ("hiprag-7b", 0.75, 0.62, 0.02, 0.59, 0.37, 0.79, 0.49, 1.00), ("research-7b", 0.75, 0.62, 0.02, 0.59, 0.35, 0.79, 0.49, 1.00),
        ("llama3.1-8b-it", 1.00, 1.00, 0.00, 0.36, 1.00, 0.79, 0.50, 1.00)],
        columns=["model", "call_rate", "over_call", "under_call", "dec_acc", "bfcl_over_call", "auroc_pneed", "auroc_verbal", "osr_table"])
    own = {"qwen2.5-7b-it": "prompted_searchr1", "llama3.1-8b-it": "prompted_searchr1", **{m: v[0] for m, v in AGENTS.items()}}
    E6["osr_exact"] = [point_metrics(F[(F.model == m) & (F.policy == own[m])])["osr"] for m in E6.model]
    E6["calls_exact"] = [point_metrics(F[(F.model == m) & (F.policy == own[m])])["calls"] for m in E6.model]
    E6["osr_matches_table"] = (E6.osr_exact.round(2) == E6.osr_table)
    base = 0.36   # When2Call share of requests where a call is correct (as reported, rounded)
    tpr = 1 - E6.under_call
    fpr = E6.over_call
    E6["balanced_acc"] = (tpr + (1 - fpr)) / 2
    E6["dec_acc_recomputed"] = base * tpr + (1 - base) * (1 - fpr)
    prec = base * tpr / (base * tpr + (1 - base) * fpr)
    E6["call_precision"] = prec
    E6["call_recall"] = tpr
    E6["call_f1"] = 2 * prec * tpr / (prec + tpr)
    npv = (1 - base) * (1 - fpr) / ((1 - base) * (1 - fpr) + base * (1 - tpr))
    nf1 = 2 * npv * (1 - fpr) / (npv + (1 - fpr))
    E6["macro_f1"] = (E6.call_f1.fillna(0) + nf1.fillna(0)) / 2
    E6["beats_never_call_0.64"] = E6.dec_acc > 0.64
    E6["beats_always_call_0.36"] = E6.dec_acc > 0.36

    def exact_perm_spearman(x, y):
        rx, ry = rankdata(x), rankdata(y)
        r0 = np.corrcoef(rx, ry)[0, 1]
        cnt = tot = 0
        for perm in itertools.permutations(range(len(y))):
            r = np.corrcoef(rx, ry[list(perm)])[0, 1]
            tot += 1
            if abs(r) >= abs(r0) - 1e-12:
                cnt += 1
        return r0, cnt / tot
    res = {}
    for x in ["osr_exact", "calls_exact", "osr_table"]:
        rho_t, p_t = spearmanr(E6[x], E6.over_call)
        rho_e, p_e = exact_perm_spearman(E6[x].values, E6.over_call.values)
        res[x] = dict(rho=float(rho_e), p_exact_perm_two_sided=float(p_e), rho_scipy=float(rho_t), p_t_approx=float(p_t), n=9)
    save(E6, "s8_e6_derived_metrics.csv")
    save(dict(spearman=res, note="Over-call/under-call/decision accuracy are the rounded values printed in v3 Table e6; E6 per-request "
              "outputs are not in the release, so balanced accuracy, precision/recall/F1 and macro-F1 are derived from rounded rates "
              "with base rate 0.36 and are approximate. OSR and calls/q are recomputed exactly from E1 per-question runs. Exact "
              "two-sided permutation p-values enumerate all 9! = 362,880 permutations with average ranks for ties."), "s8_e6_exact_stats.json")
    log("s8:", json.dumps(res, indent=1))
    log(E6[["model", "osr_exact", "osr_table", "osr_matches_table", "balanced_acc", "macro_f1", "dec_acc", "dec_acc_recomputed"]].round(3).to_string())

# ======================================================================= s9
if "s9" in SEC:
    os.makedirs(os.path.join(OUT, "audits"), exist_ok=True)
    R = Runs(A.runs)
    rng = np.random.default_rng(2026)
    gold = FE.set_index(["model", "dataset", "id"])

    def runrow(exp, model, retr, ds, meth, i):
        r = R.run(exp, model, retr, ds, meth)[i]
        return r

    # (a) HR flips: K question (own labels) answered correctly closed-book (greedy) but wrong after searching
    pools = []
    for model, meth in [("qwen2.5-7b-it", "single_rag"), ("llama3.1-8b-it", "single_rag"), ("qwen2.5-7b-it", "prompted_searchr1"),
                        ("searchr1-7b", "searchr1"), ("r1searcher-7b", "r1searcher"), ("research-7b", "research"),
                        ("stepsearch-7b", "stepsearch"), ("asearcher-7b", "asearcher"), ("zerosearch-7b", "zerosearch")]:
        g = F[(F.model == model) & (F.policy == meth) & (F.label == "K") & (F.a0g == 1) & (F.searched == 1) & (F.acc == 0)]
        g = g.assign(src_model=model, src_method=meth)
        pools.append(g)
    P = pd.concat(pools)
    per = max(1, 180 // (P.groupby(["src_model", "dataset"]).ngroups))
    parts = []
    for k_, x in P.groupby(["src_model", "dataset"]):
        parts.append(x.sample(min(len(x), per), random_state=1))
    S = pd.concat(parts)
    if len(S) < 180:
        rest = P.drop(S.index)
        S = pd.concat([S, rest.sample(min(len(rest), 180 - len(S)), random_state=2)])
    S = S.sample(frac=1, random_state=3).head(180)
    out = []
    for k, r in enumerate(S.itertuples()):
        run = runrow("e1", r.src_model, "e5", r.dataset, r.src_method, r.id)
        cbr = runrow("e1", r.src_model, "none", r.dataset, "closed_book", r.id)
        out.append(dict(audit_id=f"HR{k + 1:03d}", question_id=r.id, dataset=r.dataset, model=r.src_model, method=r.src_method,
                        question=run.get("_question", ""), gold_answers="|".join(run.get("_answers", [])),
                        closed_book_answer=cbr.get("answer", ""), search_answer=run.get("answer", ""),
                        closed_book_cover=cbr.get("acc"), closed_book_em=cbr.get("em"), search_cover=run.get("acc"), search_em=run.get("em"),
                        n_calls=run.get("n_calls"), cb_words=len(str(cbr.get("answer", "")).split()), search_words=len(str(run.get("answer", "")).split()),
                        retrieved_passage_ids=json.dumps(run.get("doc_ids", [])), queries=json.dumps(run.get("queries", [])),
                        label_class="", notes=""))
    H = pd.DataFrame(out)
    save(H, "audits/audit_hr_flips_sample.csv")
    # (b) match disagreements: cover=1 & EM=0 (incl. HiPRAG and Self-RAG), plus random 1/1 and 0/0
    allp = F[F.kind.isin(["base", "agent"]) & (F.policy != "closed_book")]
    c10 = allp[(allp.acc == 1) & (allp.em == 0)]
    s1 = pd.concat([c10[c10.model == "hiprag-7b"].sample(30, random_state=4), c10[c10.model == "selfrag-7b"].sample(30, random_state=5),
                    c10[~c10.model.isin(["hiprag-7b", "selfrag-7b"])].sample(80, random_state=6)])
    s2 = allp[(allp.acc == 1) & (allp.em == 1)].sample(30, random_state=7)
    s3 = allp[(allp.acc == 0) & (allp.em == 0)].sample(30, random_state=8)
    MS = pd.concat([s1.assign(stratum="cover1_em0"), s2.assign(stratum="cover1_em1"), s3.assign(stratum="cover0_em0")]).sample(frac=1, random_state=9)
    out = []
    for k, r in enumerate(MS.itertuples()):
        run = runrow("e1", r.model, "e5", r.dataset, r.policy, r.id)
        out.append(dict(audit_id=f"MD{k + 1:03d}", question_id=r.id, dataset=r.dataset, model=r.model, method=r.policy, stratum=r.stratum,
                        question=run.get("_question", ""), gold_answers="|".join(run.get("_answers", [])), answer=run.get("answer", ""),
                        cover_match=run.get("acc"), em=run.get("em"), answer_words=len(str(run.get("answer", "")).split()),
                        human_judgement_correct_YES_NO_UNSURE="", failure_mode_substring_fp_alias_numeric_format_other="", notes=""))
    save(pd.DataFrame(out), "audits/audit_match_disagreements_sample.csv")
    # (c) E5 gold-removed: do paraphrased or duplicate gold answers remain in the retrieved passages?
    out = []
    pool = []
    for model, meth in [("qwen2.5-7b-it", "single_rag"), ("searchr1-7b", "searchr1"), ("r1searcher-7b", "r1searcher"), ("stepsearch-7b", "stepsearch")]:
        for ds in ["nq", "popqa"]:
            run = R.run("e5_goldrm", model, "e5+goldrm", ds, meth)
            for i, r in run.items():
                pool.append((model, meth, ds, i, r))
    idx = rng.choice(len(pool), 60, replace=False)
    for k, j in enumerate(sorted(idx)):
        model, meth, ds, i, r = pool[j]
        out.append(dict(audit_id=f"GR{k + 1:03d}", question_id=i, dataset=ds, model=model, method=meth, question=r.get("_question", ""),
                        gold_answers="|".join(r.get("_answers", [])), answer=r.get("answer", ""), cover_match=r.get("acc"), em=r.get("em"),
                        n_calls=r.get("n_calls"), retrieved_passage_ids=json.dumps(r.get("doc_ids", [])),
                        gold_or_paraphrase_still_in_passages_YES_NO="", passage_id_with_answer="", notes=""))
    save(pd.DataFrame(out), "audits/audit_e5_gold_removed_sample.csv")
    log("s9 audits:", len(H), len(MS), len(out))

save({"log": LOG}, "run_cpu_analyses_log_%s.json" % "_".join(sorted(SEC)))
