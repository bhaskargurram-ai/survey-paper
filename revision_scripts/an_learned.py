"""Section 2: realisable (non-privileged) learned gates.

Features are available at decision time only:
  Q   : query-only text features (no model call before the decision);
  D   : Q + the reader's greedy closed-book draft (mean log-prob, min token prob, mean entropy,
        draft length) + verbal confidence + "need search?" P(yes) + the cross-fitted hidden-state
        probe score (the probe released in runs/probe was itself trained out-of-fold, 5 folds);
  DSC : D + self-consistency over the 8 closed-book samples (top-answer share; no gold used).
Targets:
  n(x) = 1[x not in K]   (classification; ambiguous counted as not-K)
  g(x) = a1(x) - a0(x)    greedy single-call RAG minus greedy closed-book correctness, in {-1,0,1}
                          (regression; Proposition 1's p1 - p0)
Decision: retrieve once iff score > tau. tau is chosen on inner out-of-fold predictions of the
outer-training part only (5x5 nested CV, stratified by dataset x label), maximising
U = acc - lambda * calls. No outer-test label is used for fitting or thresholding.
"""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WH = ["who", "what", "when", "where", "which", "how", "why"]
AUX = {"is", "was", "are", "were", "did", "does", "do", "has", "have", "had", "can", "could", "will", "would"}


def query_features(q: str) -> dict:
    t = str(q).strip()
    toks = t.split()
    low = [w.lower().strip("?,.\"'") for w in toks]
    f = {"q_chars": len(t), "q_words": len(toks), "q_digits": int(bool(re.search(r"\d", t))),
         "q_caps": sum(1 for w in toks[1:] if w[:1].isupper()), "q_commas": t.count(","),
         "q_and": low.count("and"), "q_of": low.count("of"), "q_quotes": t.count('"') + t.count("'"),
         "q_qmark": int(t.endswith("?")), "q_aux_first": int(bool(low) and low[0] in AUX),
         "q_rel": sum(low[1:].count(w) for w in ("that", "which", "who", "whose", "where", "when"))}
    first = next((w for w in low if w in WH), "other")
    for w in WH + ["other"]:
        f["wh_" + w] = int(first == w)
    return f


def build_X(feats: pd.DataFrame):
    Q = pd.DataFrame([query_features(q) for q in feats.question.values], index=feats.index)
    D = pd.DataFrame({"mean_logprob": feats.mean_logprob, "min_prob": feats.min_prob,
                      "mean_entropy": feats.mean_entropy, "verbal_conf": feats.verbal_conf, "p_need": feats.p_need,
                      "draft_gen_tokens": feats.cb_gen_tokens, "draft_words": feats.cb_answer.map(lambda s: len(str(s).split())),
                      "draft_digit": feats.cb_answer.map(lambda s: int(bool(re.search(r"\d", str(s))))),
                      "draft_abstained": feats.cb_abstained, "probe": feats.probe}, index=feats.index)
    return {"Q": Q, "D": pd.concat([Q, D], axis=1),
            "DSC": pd.concat([Q, D, feats[["consistency"]]], axis=1)}


def make_model(kind, target, seed):
    if target == "n":
        if kind == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=seed)
    if kind == "lr":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=seed)


def fit_predict(kind, target, Xtr, ytr, Xte, seed):
    m = make_model(kind, target, seed)
    Xtr = np.nan_to_num(Xtr, nan=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1] if target == "n" else m.predict(Xte)


def utility_vec(score, tau, cb, rag, lam, mu=0.0, cb_ab=None, rag_ab=None):
    r = score > tau
    acc = np.where(r, rag, cb)
    wrong_answered = 0.0
    if mu:
        ab = np.where(r, rag_ab, cb_ab)
        wrong_answered = (1 - acc) * (1 - ab)
    return acc - lam * r - mu * wrong_answered


def pick_tau(score, cb, rag, lam, mu=0.0, cb_ab=None, rag_ab=None, n_q=41):
    taus = np.unique(np.concatenate([np.quantile(score, np.linspace(0, 1, n_q)), [-np.inf, np.inf]]))
    best, bt = -np.inf, np.inf
    for t in taus:
        u = utility_vec(score, t, cb, rag, lam, mu, cb_ab, rag_ab).mean()
        if u > best + 1e-12:
            best, bt = u, t
    return bt


def nested_cv(feats, X, target, kind, lam=0.1, seed=0, k_out=5, k_in=5):
    """Returns per-question OOF score, decision and per-fold info; also inner OOF scores per
    outer fold (for re-thresholding under other lambda/mu without refitting)."""
    y = (feats.n_correct.values < 6).astype(int) if target == "n" else (feats.rag_acc.values - feats.a0g.values)
    strata = feats.dataset.astype(str).values + "_" + np.where(feats.n_correct >= 6, "K", np.where(feats.n_correct <= 2, "U", "A"))
    cb, rag = feats.cb_acc.values, feats.rag_acc.values
    Xv = X.values.astype(float)
    score = np.full(len(feats), np.nan)
    decision = np.zeros(len(feats), bool)
    fold_id = np.full(len(feats), -1)
    info, inner_store = [], []
    outer = StratifiedKFold(k_out, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(outer.split(Xv, strata)):
        inner = StratifiedKFold(k_in, shuffle=True, random_state=seed + 100 + f)
        inner_oof = np.full(len(tr), np.nan)
        for itr, ite in inner.split(Xv[tr], strata[tr]):
            inner_oof[ite] = fit_predict(kind, target, Xv[tr][itr], y[tr][itr], Xv[tr][ite], seed)
        tau = pick_tau(inner_oof, cb[tr], rag[tr], lam)
        s_te = fit_predict(kind, target, Xv[tr], y[tr], Xv[te], seed)
        score[te] = s_te
        decision[te] = s_te > tau
        fold_id[te] = f
        info.append({"fold": f, "tau": float(tau), "inner_call_rate": float((inner_oof > tau).mean()),
                     "test_call_rate": float((s_te > tau).mean())})
        inner_store.append((tr, te, inner_oof, s_te))
    return score, decision, fold_id, pd.DataFrame(info), inner_store


def lodo(feats, X, target, kind, lam=0.1, seed=0, k_in=5):
    """Leave-one-dataset-out: train (and pick tau by inner CV) on five datasets, test on the sixth."""
    y = (feats.n_correct.values < 6).astype(int) if target == "n" else (feats.rag_acc.values - feats.a0g.values)
    strata = feats.dataset.astype(str).values + "_" + np.where(feats.n_correct >= 6, "K", np.where(feats.n_correct <= 2, "U", "A"))
    cb, rag = feats.cb_acc.values, feats.rag_acc.values
    Xv = X.values.astype(float)
    score = np.full(len(feats), np.nan)
    decision = np.zeros(len(feats), bool)
    for ds in feats.dataset.unique():
        te = np.where(feats.dataset.values == ds)[0]
        tr = np.where(feats.dataset.values != ds)[0]
        inner = StratifiedKFold(k_in, shuffle=True, random_state=seed + 7)
        inner_oof = np.full(len(tr), np.nan)
        for itr, ite in inner.split(Xv[tr], strata[tr]):
            inner_oof[ite] = fit_predict(kind, target, Xv[tr][itr], y[tr][itr], Xv[tr][ite], seed)
        tau = pick_tau(inner_oof, cb[tr], rag[tr], lam)
        s = fit_predict(kind, target, Xv[tr], y[tr], Xv[te], seed)
        score[te] = s
        decision[te] = s > tau
    return score, decision


def gate_tokens(feats, decision, featset):
    """Token cost of a learned gate. Q-only: the branch taken. D/DSC: the closed-book draft is
    always generated (+ confidence and need-search prompts), plus the RAG branch if retrieving;
    DSC also pays the 8 closed-book samples."""
    cbt, ragt = feats.cb_tokens.values, feats.rag_tokens.values
    if featset == "Q":
        return np.where(decision, ragt, cbt)
    t = cbt + np.where(decision, ragt, 0) + feats.signal_prompt_tokens.values + feats.signal_gen_tokens.values
    if featset == "DSC":
        t = t + 8 * feats.cb_gen_tokens.values
    return t
