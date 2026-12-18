"""Section 4: direct probability-calibration metrics of gate scores against n(x) and g(x).

For each score we report threshold-free discrimination (AUROC, AUPRC) and, where the score is
a probability or after cross-validated recalibration (Platt / isotonic, 5 folds stratified by
dataset x label, fitted on training folds only), Brier score and ECE (10 uniform bins and
10 equal-mass bins) with reliability-diagram data."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from searchcal_lib import ece

# raw score -> P(retrieval needed); None means no natural probability
RAW_PROB = {
    "verbal_conf": lambda f: 1 - f.verbal_conf.values,
    "p_need": lambda f: f.p_need.values,
    "probe": lambda f: 1 - f.probe.values,
    "consistency": lambda f: 1 - f.consistency.values,
    "mean_logprob": lambda f: 1 - np.exp(f.mean_logprob.values),
    "min_prob": lambda f: 1 - f.min_prob.values,
    "neg_entropy": None,
}
# monotone "need" score (higher = more likely to need retrieval) for AUROC and recalibration
NEED_SCORE = {
    "verbal_conf": lambda f: -f.verbal_conf.values, "p_need": lambda f: f.p_need.values,
    "probe": lambda f: -f.probe.values, "consistency": lambda f: -f.consistency.values,
    "mean_logprob": lambda f: -f.mean_logprob.values, "min_prob": lambda f: -f.min_prob.values,
    "neg_entropy": lambda f: f.mean_entropy.values,
}


def recalibrate_cv(s, y, strata, method, seed=0):
    p = np.full(len(s), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s.reshape(-1, 1), strata):
        if method == "platt":
            m = LogisticRegression(C=1e6, max_iter=2000).fit(s[tr].reshape(-1, 1), y[tr])
            p[te] = m.predict_proba(s[te].reshape(-1, 1))[:, 1]
        else:
            m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[tr], y[tr])
            p[te] = m.predict(s[te])
    return p


def metrics_row(y, p):
    e_u, rel_u = ece(y, p, 10, False)
    e_a, rel_a = ece(y, p, 10, True)
    return {"brier": float(brier_score_loss(y, np.clip(p, 0, 1))), "ece_uniform10": e_u, "ece_adaptive10": e_a}, rel_u


def calibration_table(feats, extra_scores=None):
    """extra_scores: {(model, name): (need_score_array, prob_array_or_None)} aligned with feats rows of model."""
    rows, rel_rows = [], []
    for model, F in feats.groupby("model"):
        F = F.reset_index(drop=True)
        strata = F.dataset.astype(str).values + "_" + np.where(F.n_correct >= 6, "K", np.where(F.n_correct <= 2, "U", "A"))
        targets = {"n(x)=1[not K]": (F.n_correct.values < 6).astype(int),
                   "n(x), ambiguous excluded": None,
                   "gain g(x)=1[a1>a0]": ((F.rag_acc.values == 1) & (F.a0g.values == 0)).astype(int)}
        scores = {k: (NEED_SCORE[k](F), RAW_PROB[k](F) if RAW_PROB[k] else None) for k in NEED_SCORE}
        for (m2, name), v in (extra_scores or {}).items():
            if m2 == model:
                scores[name] = v
        for tname, y in targets.items():
            mask = np.ones(len(F), bool)
            if y is None:
                mask = (F.n_correct.values >= 6) | (F.n_correct.values <= 2)
                y = (F.n_correct.values < 6).astype(int)
            yy = y[mask]
            for sname, (s, praw) in scores.items():
                ss = np.nan_to_num(np.asarray(s, float)[mask], nan=np.nanmedian(s))
                r = {"model": model, "target": tname, "score": sname, "n": int(mask.sum()), "base_rate": float(yy.mean()),
                     "auroc": float(roc_auc_score(yy, ss)), "auprc": float(average_precision_score(yy, ss))}
                if praw is not None:
                    pr = np.clip(np.nan_to_num(np.asarray(praw, float)[mask], nan=0.5), 0, 1)
                    mr, rel = metrics_row(yy, pr)
                    r.update({k + "_raw": v for k, v in mr.items()})
                    if tname.startswith("n(x)=1"):
                        rel_rows += [dict(model=model, score=sname, calib="raw", bin=b, n=n, mean_p=mp, frac_pos=fp) for b, n, mp, fp in rel]
                for meth in ["platt", "isotonic"]:
                    p = recalibrate_cv(ss, yy, strata[mask], meth)
                    mr, rel = metrics_row(yy, p)
                    r.update({k + "_" + meth: v for k, v in mr.items()})
                    if tname.startswith("n(x)=1") and meth == "isotonic":
                        rel_rows += [dict(model=model, score=sname, calib=meth, bin=b, n=n, mean_p=mp, frac_pos=fp) for b, n, mp, fp in rel]
                r["brier_base_rate"] = float(yy.mean() * (1 - yy.mean()))
                rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(rel_rows)
