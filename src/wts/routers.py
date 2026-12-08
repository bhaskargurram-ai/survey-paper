"""Post-hoc gates and routers (taxonomy A1, signals B1-B4), computed from cached base runs.

Running a gate does not need new LLM calls: a gate only decides, per question, whether
to use the closed-book answer or the single-RAG answer (or IRCoT for the Adaptive-RAG
router). Because both branches are cached, a whole threshold sweep, and therefore an
accuracy-vs-cost curve, costs nothing. Cost is charged honestly per signal:

=================  ==========================================================
signal             cost charged on top of the branch taken
=================  ==========================================================
mean_logprob,      closed-book generation always (the signal *is* that answer)
min_prob, entropy
verbal_conf        closed-book generation + confidence prompt
p_need (SKR)       the yes/no prompt
consistency        n closed-book samples (from the labelling run)
probe              one prefill of the closed-book prompt (no generation)
adaptive_rag       none (a small external classifier)
popularity         none (PopQA metadata, the PopQA paper's gate)
oracle             none (upper bound using the necessity label)
random             none
=================  ==========================================================
"""
from __future__ import annotations

import numpy as np

from .metrics import summarize

GATE_SIGNALS = ["mean_logprob", "min_prob", "neg_entropy", "verbal_conf", "no_need", "consistency",
                "probe", "popularity", "oracle", "random"]


def _cost(r):
    return r["prompt_tokens"], r["gen_tokens"]


def gate_rows(ids, cb, rag, scores: dict, tau: float, signal: str, labels=None, n_samples: int = 8) -> list[dict]:
    """Rows for "answer closed-book if score >= tau else retrieve once"."""
    rows = []
    for i in ids:
        c, r, s = cb[i], rag[i], scores.get(i, -np.inf)
        use_cb = s >= tau
        br = c if use_cb else r
        pt, gt = _cost(br)
        cbp, cbg = _cost(c)
        if signal in ("mean_logprob", "min_prob", "neg_entropy"):
            if not use_cb:
                pt, gt = pt + cbp, gt + cbg
        elif signal == "verbal_conf":
            if not use_cb:
                pt, gt = pt + cbp, gt + cbg
            pt += c["extra"].get("signal_prompt_tokens", 0) // 2
            gt += c["extra"].get("signal_gen_tokens", 0) // 2
        elif signal == "no_need":
            pt += c["extra"].get("signal_prompt_tokens", 0) // 2
            gt += 1
        elif signal == "consistency":
            pt, gt = pt + cbp, gt + n_samples * cbg
        elif signal == "probe":
            if not use_cb:
                pt += cbp
        row = {"id": i, "answer": br["answer"], "n_calls": 0 if use_cb else r["n_calls"],
               "prompt_tokens": pt, "gen_tokens": gt, "forced": False}
        row.update({k: br[k] for k in ("em", "f1", "acc", "abstained") if k in br})
        rows.append(row)
    return rows


def signal_scores(signal: str, ids, cb, labels=None, probe=None, meta=None, seed: int = 0) -> dict:
    """Higher score = more confident the closed-book answer is right (= skip retrieval)."""
    if signal in ("mean_logprob", "min_prob", "verbal_conf"):
        return {i: cb[i]["extra"].get(signal, 0.0) for i in ids}
    if signal == "neg_entropy":
        return {i: -cb[i]["extra"].get("mean_entropy", 0.0) for i in ids}
    if signal == "no_need":
        return {i: 1.0 - cb[i]["extra"].get("p_need", 0.5) for i in ids}
    if signal == "consistency":
        return {i: (labels or {}).get(i, {}).get("consistency", 0.0) for i in ids}
    if signal == "probe":
        return {i: (probe or {}).get(i, 0.0) for i in ids}
    if signal == "popularity":
        return {i: float(np.log1p((meta or {}).get(i, {}).get("s_pop", 0) or 0)) for i in ids}
    if signal == "oracle":
        return {i: 1.0 if (labels or {}).get(i, {}).get("cb_greedy_correct") else 0.0 for i in ids}
    if signal == "random":
        rng = np.random.default_rng(seed)
        return {i: float(rng.random()) for i in ids}
    raise KeyError(signal)


def sweep(signal: str, ids, cb, rag, scores, labels=None, should_abstain=None, n_points: int = 21) -> list[dict]:
    vals = np.array([scores[i] for i in ids if np.isfinite(scores.get(i, np.nan))])
    if len(vals) == 0:
        return []
    taus = sorted(set(np.quantile(vals, np.linspace(0, 1, n_points)).tolist()) | {np.inf, -np.inf})
    out = []
    for t in taus:
        rows = gate_rows(ids, cb, rag, scores, t, signal, labels)
        s = summarize(rows, labels, should_abstain)
        s.update(signal=signal, tau=float(t))
        out.append(s)
    return out


def pick_tau(dev_curve: list[dict], lam: float = 0.1, key: str = "acc") -> float:
    """Threshold maximising U = acc - lam * calls_per_q on a dev split."""
    best = max(dev_curve, key=lambda s: s[key] - lam * s["calls_per_q"])
    return best["tau"]


# ------------------------------------------------------------------ probe ---
def train_probe(X_train: np.ndarray, y_train: np.ndarray, C: float = 0.1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    clf.fit(X_train, y_train)
    return clf


# ------------------------------------------------------- Adaptive-RAG router ---
def adaptive_rag_labels(ids, cb, rag, ircot, hops: dict) -> dict:
    """Jeong et al. (NAACL 2024) silver labels: simplest strategy that answers correctly;
    otherwise fall back to dataset bias (single-hop -> B, multi-hop -> C)."""
    lab = {}
    for i in ids:
        if cb[i]["acc"]:
            lab[i] = "A"
        elif rag[i]["acc"]:
            lab[i] = "B"
        elif ircot is not None and ircot[i]["acc"]:
            lab[i] = "C"
        else:
            lab[i] = "B" if hops.get(i, 1) == 1 else "C"
    return lab


class QueryComplexityClassifier:
    """Small external classifier on question text (e5 embeddings if available, else TF-IDF)."""

    def __init__(self, use_e5: bool = True):
        self.use_e5 = use_e5
        self.enc = None

    def _feats(self, qs, fit=False):
        if self.use_e5:
            try:
                if self.enc is None:
                    from .retrieval import E5Encoder

                    self.enc = E5Encoder()
                return self.enc.queries(qs)
            except Exception:
                self.use_e5 = False
        from sklearn.feature_extraction.text import TfidfVectorizer

        if fit:
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            return self.vec.fit_transform(qs)
        return self.vec.transform(qs)

    def fit(self, questions, labels):
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.clf.fit(self._feats(questions, fit=True), labels)
        return self

    def predict(self, questions):
        return list(self.clf.predict(self._feats(questions)))


def route_rows(ids, routes: dict, cb, rag, ircot) -> list[dict]:
    rows = []
    for i in ids:
        br = {"A": cb, "B": rag, "C": ircot if ircot is not None else rag}[routes[i]][i]
        row = {"id": i, "answer": br["answer"], "n_calls": br["n_calls"], "prompt_tokens": br["prompt_tokens"],
               "gen_tokens": br["gen_tokens"], "forced": br.get("forced", False)}
        row.update({k: br[k] for k in ("em", "f1", "acc", "abstained") if k in br})
        rows.append(row)
    return rows


def selfrag_rows(ids, sr: dict, tau: float) -> list[dict]:
    """Re-threshold cached Self-RAG runs (both branches were generated)."""
    from .utils import cover_match, exact_match, f1_score, is_abstention

    rows = []
    for i in ids:
        r = sr[i]
        x = r["extra"]
        ret = x["p_ret"] > tau
        a = x["ans_ret"] if ret else x["ans_noret"]
        cost = x["cost_ret"] if ret else x["cost_noret"]
        golds = r["_answers"]
        rows.append({"id": i, "answer": a, "n_calls": int(ret), "prompt_tokens": cost[0] + x.get("first_prompt_tokens", 0), "gen_tokens": cost[1] + 1, "forced": False,
                     "em": exact_match(a, golds), "f1": f1_score(a, golds), "acc": cover_match(a, golds),
                     "abstained": is_abstention(a)})
    return rows
