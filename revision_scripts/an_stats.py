"""Section 3/6 statistics: random gates at matched call rates (10 seeds), stratified paired
bootstrap CIs (10,000 resamples), TOST equivalence with Holm-Bonferroni, frontier AUC."""
import numpy as np
import pandas as pd
from scipy import stats

from searchcal_lib import DATASETS, SINGLE, MULTI, frontier_auc, strat_weights, macro_rate_boot, ci


def random_matched(feats_m, rate_by_ds, seeds=range(10)):
    """Random gate that retrieves on exactly round(rate_d * n_d) uniformly chosen questions per
    dataset. Returns per-seed macro metrics and per-question expected correctness."""
    res = []
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        accs, ems, calls = [], [], []
        for ds in DATASETS:
            g = feats_m[feats_m.dataset == ds]
            n = len(g)
            k = int(round(rate_by_ds[ds] * n))
            r = np.zeros(n, bool)
            r[rng.choice(n, k, replace=False)] = True
            accs.append(np.where(r, g.rag_acc.values, g.cb_acc.values).mean())
            ems.append(np.where(r, g.rag_em.values, g.cb_em.values).mean())
            calls.append(r.mean())
        res.append({"seed": s, "acc": np.mean(accs), "em": np.mean(ems), "calls": np.mean(calls),
                    "single": np.mean(accs[:3]), "multi": np.mean(accs[3:])})
    R = pd.DataFrame(res)
    exp_acc = np.concatenate([(1 - rate_by_ds[ds]) * feats_m[feats_m.dataset == ds].cb_acc.values
                              + rate_by_ds[ds] * feats_m[feats_m.dataset == ds].rag_acc.values for ds in DATASETS])
    return R, exp_acc


def tost_paired(d, delta, alpha=0.05):
    """Paired TOST on mean(d) with margin +-delta (t-test, df=n-1)."""
    d = np.asarray(d, float)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t_low = (m + delta) / se
    t_up = (m - delta) / se
    p_low = 1 - stats.t.cdf(t_low, n - 1)   # H0: mean <= -delta
    p_up = stats.t.cdf(t_up, n - 1)          # H0: mean >= +delta
    tq = stats.t.ppf(1 - alpha, n - 1)
    return {"diff": m, "se": se, "p_lower": p_low, "p_upper": p_up, "p_tost": max(p_low, p_up),
            "ci90_lo": m - tq * se, "ci90_hi": m + tq * se}


def tost_from_boot(diff_point, boot, delta, alpha=0.05):
    se = np.nanstd(boot, ddof=1)
    p_low = 1 - stats.norm.cdf((diff_point + delta) / se)
    p_up = stats.norm.cdf((diff_point - delta) / se)
    lo, hi = np.nanquantile(boot, [alpha, 1 - alpha])
    return {"diff": diff_point, "se": se, "p_lower": p_low, "p_upper": p_up, "p_tost": max(p_low, p_up),
            "ci90_lo": lo, "ci90_hi": hi}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_policy(g, W, ds_codes, acc_never=None, acc_always=None, never_vec=None, always_vec=None):
    """Bootstrap CIs of macro metrics for one per-question policy frame (aligned to W)."""
    out = {}
    one = np.ones(len(g))
    for name, num, den in [("acc", g.acc.values, one), ("em", g.em.values, one), ("calls", g.calls.values, one),
                           ("search_rate", g.searched.values, one)]:
        b = macro_rate_boot(W, ds_codes, num.astype(float), den)
        out[name] = ci(b)
    K = (g.n_correct.values >= 6).astype(float)
    U = (g.n_correct.values <= 2).astype(float)
    s, a, ab = g.searched.values, g.acc.values, g.abstained.values
    out["osr"] = ci(macro_rate_boot(W, ds_codes, s * K, K))
    out["usr"] = ci(macro_rate_boot(W, ds_codes, ((s == 0) & (ab == 0)) * U, U))
    out["rh"] = ci(macro_rate_boot(W, ds_codes, ((s == 1) & (a == 0)) * K, K))
    if never_vec is not None and always_vec is not None:
        bp = macro_rate_boot(W, ds_codes, a.astype(float), one)
        bn = macro_rate_boot(W, ds_codes, never_vec.astype(float), one)
        ba = macro_rate_boot(W, ds_codes, always_vec.astype(float), one)
        out["rng"] = ci((bp - bn) / (ba - bn))
    return out


def gate_curve_matrix(score_by_ds, n_q=21):
    """Per-dataset threshold decision matrices (retrieve iff score < tau, i.e. low confidence),
    using quantile thresholds of the score as in wts.routers.sweep. score: higher = skip."""
    mats = {}
    for ds, s in score_by_ds.items():
        taus = np.unique(np.concatenate([np.quantile(s, np.linspace(0, 1, n_q)), [-np.inf, np.inf]]))
        mats[ds] = np.vstack([(s < t) for t in taus]).astype(float)   # retrieve if score < tau
    return mats


def auc_point(mats, cb_by_ds, rag_by_ds, cmax):
    out = []
    for ds in mats:
        D = mats[ds]
        acc = (D * rag_by_ds[ds] + (1 - D) * cb_by_ds[ds]).mean(1)
        calls = D.mean(1)
        out.append(frontier_auc(list(zip(calls.tolist(), acc.tolist())), cmax))
    return float(np.mean(out))


def auc_boot(mats, cb_by_ds, rag_by_ds, W_by_ds, cmax):
    """Bootstrap AUC (macro over datasets). W_by_ds: ds -> (B, n_ds) counts."""
    B = next(iter(W_by_ds.values())).shape[0]
    res = np.zeros(B)
    for ds in mats:
        D = mats[ds]
        Wd = W_by_ds[ds]
        n = Wd.shape[1]
        acc = (Wd @ (D * rag_by_ds[ds] + (1 - D) * cb_by_ds[ds]).T) / n   # (B, T)
        calls = (Wd @ D.T) / n
        res += np.array([frontier_auc(list(zip(calls[b].tolist(), acc[b].tolist())), cmax) for b in range(B)])
    return res / len(mats)


def random_line_auc(cb_mean, rag_mean, cmax, n_pts=101):
    rho = np.linspace(0, 1, n_pts)
    pts = list(zip(rho.tolist(), ((1 - rho) * cb_mean + rho * rag_mean).tolist()))
    return frontier_auc(pts, cmax)
