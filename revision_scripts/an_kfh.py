"""Sections 1 and 5: K/F/H/ambiguous partition, label-threshold sensitivity,
HR(theta) vs RH(pi), and the exact Remark-1 accuracy decomposition."""
import numpy as np
import pandas as pd

from searchcal_lib import DATASETS, READERS, AGENTS


def partition_table(F, feats):
    """Counts and proportions of K, U(F,H), A (and K-) per model x dataset."""
    rows = []
    # readers: a1 from single_rag
    for model in READERS:
        X = feats[feats.model == model]
        for ds in DATASETS + ["ALL"]:
            g = X if ds == "ALL" else X[X.dataset == ds]
            nc, a1 = g.n_correct.values, g.rag_acc.values
            K, U = nc >= 6, nc <= 2
            A = ~K & ~U
            r = dict(model=model, dataset=ds, n=len(g), K=int(K.sum()), U=int(U.sum()), A=int(A.sum()),
                     F=int((U & (a1 == 1)).sum()), H=int((U & (a1 == 0)).sum()),
                     A_pos=int((A & (a1 == 1)).sum()), A_neg=int((A & (a1 == 0)).sum()),
                     K_minus=int((K & (a1 == 0)).sum()))
            r["HR_theta"] = r["K_minus"] / r["K"] if r["K"] else np.nan
            # same partition with the greedy closed-book answer as a0 (diagnostic)
            a0g = g.a0g.values
            r["K_greedy"] = int(a0g.sum())
            r["HR_theta_greedy"] = float(((a0g == 1) & (a1 == 0)).sum() / max(a0g.sum(), 1))
            for k in ["K", "U", "A", "F", "H", "K_minus"]:
                r["p_" + k] = r[k] / r["n"]
            rows.append(r)
    # agents on their own checkpoint: K/U/A only (no single-call run on that checkpoint)
    for model in AGENTS:
        G = F[(F.model == model) & (F.policy == AGENTS[model][0])]
        for ds in DATASETS + ["ALL"]:
            g = G if ds == "ALL" else G[G.dataset == ds]
            nc = g.n_correct.values
            K, U = nc >= 6, nc <= 2
            A = ~K & ~U
            r = dict(model=model, dataset=ds, n=len(g), K=int(K.sum()), U=int(U.sum()), A=int(A.sum()),
                     F=np.nan, H=np.nan, A_pos=np.nan, A_neg=np.nan, K_minus=np.nan, HR_theta=np.nan,
                     K_greedy=int(np.nansum(g.a0g.values)), HR_theta_greedy=np.nan)
            for k in ["K", "U", "A"]:
                r["p_" + k] = r[k] / r["n"]
            rows.append(r)
    return pd.DataFrame(rows)


VARIANTS = [  # (name, k_thr, ambiguous handling)
    ("K>=6, A excluded (protocol)", 6, "exclude"),
    ("K>=6, A as unknown", 6, "unknown"),
    ("K>=3, A as known", 3, "known"),
    ("K>=4 (majority), rest unknown", 4, "unknown"),
    ("K>=5, rest unknown", 5, "unknown"),
    ("K>=7, rest unknown", 7, "unknown"),
    ("K>=8 (unanimous), rest unknown", 8, "unknown"),
]


def relabel(nc, k_thr, mode):
    K = nc >= k_thr
    if mode == "exclude":
        U = nc <= 2
    else:
        U = ~K
    return K, U


def sensitivity(F, feats, policies):
    """OSR, USR, RH and oracle ceilings under each labelling variant (macro over datasets)."""
    out = []
    for name, k_thr, mode in VARIANTS:
        for model in READERS:
            X = feats[feats.model == model].set_index(["dataset", "id"])
            for pol in policies:
                G = F[(F.model == model) & (F.policy == pol)]
                if not len(G):
                    continue
                osr, usr, rh = [], [], []
                for ds, g in G.groupby("dataset"):
                    K, U = relabel(g.n_correct.values, k_thr, mode)
                    s, a, ab = g.searched.values, g.acc.values, g.abstained.values
                    osr.append(s[K].mean() if K.any() else np.nan)
                    usr.append(((s == 0) & (ab == 0))[U].mean() if U.any() else np.nan)
                    rh.append(((s == 1) & (a == 0))[K].mean() if K.any() else np.nan)
                out.append(dict(variant=name, model=model, policy=pol, OSR=np.nanmean(osr), USR=np.nanmean(usr),
                                RH=np.nanmean(rh)))
            # HR(theta) and oracle ceilings under the variant
            hr, orc_lab, orc_calls, pK = [], [], [], []
            for ds in DATASETS:
                g = X.loc[ds]
                K, U = relabel(g.n_correct.values, k_thr, mode)
                a1, cb = g.rag_acc.values, g.cb_acc.values
                hr.append(((K) & (a1 == 0)).sum() / max(K.sum(), 1))
                orc_lab.append(np.where(K, cb, a1).mean())
                orc_calls.append((~K).mean())
                pK.append(K.mean())
            out.append(dict(variant=name, model=model, policy="__config__", HR_theta=float(np.mean(hr)),
                            oracle_label_acc=float(np.mean(orc_lab)), oracle_label_calls=float(np.mean(orc_calls)),
                            p_K=float(np.mean(pK))))
    return pd.DataFrame(out)


def oracle_ceilings(feats):
    """Privileged ceilings per reader (macro): v3 greedy oracle and the minimal-call ceiling."""
    rows = []
    for model in READERS:
        X = feats[feats.model == model]
        acc_g, calls_g, acc_min, calls_min = [], [], [], []
        for ds, g in X.groupby("dataset"):
            a0, a1, cb = g.a0g.values, g.rag_acc.values, g.cb_acc.values
            acc_g.append(np.where(a0 == 1, cb, a1).mean())
            calls_g.append((a0 == 0).mean())
            acc_min.append(np.maximum(cb, a1).mean())
            calls_min.append(((cb == 0) & (a1 == 1)).mean())
        rows.append(dict(model=model, oracle_greedy_acc=np.mean(acc_g), oracle_greedy_calls=np.mean(calls_g),
                         oracle_mincall_acc=np.mean(acc_min), oracle_mincall_calls=np.mean(calls_min)))
    return pd.DataFrame(rows)


def decomposition(F, feats):
    """Exact Remark-1 identity per policy, macro over datasets.

    Reader policies (cells K, F, H, A from the reader's labels and greedy single-call a1):
      Acc = P[K](1-RH) - P[K,S=0,wrong] + P[F] P[S=1|F] pbar1^F + P[F,S=0,correct] + P[H,correct] + P[A,correct]
    Agents (no single-call run on their checkpoint): F and H are merged into U."""
    rows = []
    for (model, pol), G in F.groupby(["model", "policy"]):
        is_reader = model in READERS
        if not is_reader and pol == "closed_book":
            continue
        X = feats[feats.model == model].set_index("id") if is_reader else None
        terms = []
        for ds, g in G.groupby("dataset"):
            n = len(g)
            nc, s, a = g.n_correct.values, g.searched.values, g.acc.values
            K, U = nc >= 6, nc <= 2
            A = ~K & ~U
            pK = K.mean()
            RH = ((s == 1) & (a == 0))[K].mean() if K.any() else 0.0
            t = {"acc": a.mean(), "P_K": pK, "RH": RH, "T_K": pK * (1 - RH),
                 "T_K_unsearched_wrong": -((K) & (s == 0) & (a == 0)).mean(), "T_A": ((A) & (a == 1)).mean()}
            if is_reader:
                a1 = X.loc[g.id.values, "rag_acc"].values
                Fm, Hm = U & (a1 == 1), U & (a1 == 0)
                pF = Fm.mean()
                pS_F = s[Fm].mean() if Fm.any() else 0.0
                p1F = a[Fm & (s == 1)].mean() if (Fm & (s == 1)).any() else 0.0
                t.update(P_F=pF, P_S_given_F=pS_F, pbar1_F=p1F, T_F=pF * pS_F * p1F,
                         T_F_lucky_no_search=((Fm) & (s == 0) & (a == 1)).mean(), T_H=((Hm) & (a == 1)).mean(), T_U=np.nan)
            else:
                t.update(P_F=np.nan, P_S_given_F=np.nan, pbar1_F=np.nan, T_F=np.nan, T_F_lucky_no_search=np.nan,
                         T_H=np.nan, T_U=((U) & (a == 1)).mean())
            parts = [t["T_K"], t["T_K_unsearched_wrong"], t["T_A"]] + (
                [t["T_F"], t["T_F_lucky_no_search"], t["T_H"]] if is_reader else [t["T_U"]])
            t["sum_terms"] = float(np.sum(parts))
            t["epsilon"] = t["sum_terms"] - t["T_K"] - (t["T_F"] if is_reader else 0.0)
            t["dataset"] = ds
            terms.append(t)
        T = pd.DataFrame(terms)
        r = T.drop(columns="dataset").mean(numeric_only=True).to_dict()
        r.update(model=model, policy=pol, abs_identity_error=float(abs(r["sum_terms"] - r["acc"])),
                 max_abs_identity_error_per_dataset=float((T.sum_terms - T.acc).abs().max()))
        rows.append(r)
    return pd.DataFrame(rows)
