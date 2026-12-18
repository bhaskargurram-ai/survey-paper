"""Shared loaders and metrics for the SEARCHCAL v4 revision analyses.

Everything here reads the released per-question run files
(runs/{e1,e3,e4,e5,e5_goldrm,labels,probe}/...) and never invents values.

Conventions (match the repository's wts.metrics / wts.analysis code that produced v3):
  * correctness  = cover match ("acc" field), EM reported alongside;
  * label K      = n_correct >= 6 of 8 closed-book samples at T=1.0;
    label U      = n_correct <= 2; label A (ambiguous) = 3..5;
  * a0g          = greedy closed-book correctness of the reader (labels.cb_greedy_correct);
  * a1           = greedy single-call RAG correctness of the reader (single_rag "acc");
  * F = U & a1==1, H = U & a1==0, K- = K & a1==0, HR(theta) = |K-|/|K|;
  * RH(pi) = P[S_pi=1 and final wrong | K];
  * macro averages = mean over the six datasets of per-dataset values (each dataset n=500).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

DATASETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
SINGLE = ["nq", "triviaqa", "popqa"]
MULTI = ["hotpotqa", "2wiki", "musique"]
READERS = {"qwen2.5-7b-it": "Qwen2.5-7B-It", "llama3.1-8b-it": "Llama-3.1-8B-It"}
AGENTS = {"searchr1-7b": ("searchr1", "Search-R1"), "r1searcher-7b": ("r1searcher", "R1-Searcher"),
          "research-7b": ("research", "ReSearch"), "asearcher-7b": ("asearcher", "ASearcher"),
          "stepsearch-7b": ("stepsearch", "StepSearch"), "zerosearch-7b": ("zerosearch", "ZeroSearch"),
          "hiprag-7b": ("hiprag", "HiPRAG"), "selfrag-7b": ("selfrag", "Self-RAG")}
# backbone of each released agent (from model cards / configs/e1_main.yaml hf ids)
AGENT_BACKBONE = {"searchr1-7b": "Qwen2.5-7B (base, PPO)", "r1searcher-7b": "Qwen2.5-7B (base)",
                  "research-7b": "Qwen2.5-7B-Instruct", "asearcher-7b": "Qwen2.5-7B",
                  "stepsearch-7b": "Qwen2.5-7B (base)", "zerosearch-7b": "Qwen2.5-7B",
                  "hiprag-7b": "Qwen2.5-7B-Instruct", "selfrag-7b": "Llama-2-7B"}
READER_METHODS = {"closed_book": "Closed book", "single_rag": "Always retrieve (1 call)", "ircot": "IRCoT",
                  "flare@0.5": "FLARE", "dragin_lite@1.0": "DRAGIN-lite", "prompted_searchr1": "Prompted agent",
                  "flare@0.3": "FLARE (0.3)", "dragin_lite@1.5": "DRAGIN-lite (1.5)"}
GATE_NAMES = {"random": "Random gate (v3, seed 0)", "verbal_conf": "Verbal-confidence gate",
              "mean_logprob": "Mean-logprob gate", "min_prob": "Min-prob gate", "neg_entropy": "Entropy gate",
              "no_need": "``Need search?'' gate", "consistency": "Self-consistency gate", "probe": "Probe gate",
              "oracle": "Oracle gate"}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


class Runs:
    """Lazy access to the released run tree."""

    def __init__(self, root):
        self.root = root
        self._cache = {}

    def run(self, exp, model, retr, ds, method):
        fn = method.replace("@", "_at_")
        p = os.path.join(self.root, exp, model, retr, ds, fn + ".jsonl")
        if p not in self._cache:
            self._cache[p] = {r["id"]: r for r in read_jsonl(p)} if os.path.exists(p) else None
        return self._cache[p]

    def labels(self, model, ds):
        p = os.path.join(self.root, "labels", model, ds + ".jsonl")
        if p not in self._cache:
            self._cache[p] = {r["id"]: r for r in read_jsonl(p)} if os.path.exists(p) else None
        return self._cache[p]

    def probe(self, model, ds):
        p = os.path.join(self.root, "probe", model, ds + ".jsonl")
        if p not in self._cache:
            self._cache[p] = {r["id"]: r["score"] for r in read_jsonl(p)} if os.path.exists(p) else None
        return self._cache[p]


def label_of(n_correct, k_thr=6, u_thr=2):
    if n_correct >= k_thr:
        return "K"
    if n_correct <= u_thr:
        return "U"
    return "A"


def words(s):
    return len(str(s).split())


def policy_frame(rows_by_ds: dict, labels_by_ds: dict, a1_by_ds: dict | None, name: str, model: str,
                 extra: dict | None = None) -> pd.DataFrame:
    """Per-question frame for one policy.

    rows_by_ds: ds -> {id: row with acc, em, f1, n_calls, prompt_tokens, gen_tokens, answer}
    labels_by_ds: ds -> label records of the model whose knowledge defines K (own checkpoint)
    a1_by_ds: ds -> {id: a1} for the reader (None for agents)."""
    out = []
    for ds in DATASETS:
        rows = rows_by_ds.get(ds)
        if not rows:
            continue
        lab = labels_by_ds.get(ds) or {}
        a1 = (a1_by_ds or {}).get(ds) or {}
        for i, r in rows.items():
            L = lab.get(i, {})
            nc = L.get("n_correct", np.nan)
            out.append({
                "policy": name, "model": model, "dataset": ds, "id": i,
                "acc": float(r.get("acc", 0)), "em": float(r.get("em", 0)), "f1": float(r.get("f1", np.nan)),
                "calls": float(r.get("n_calls", 0)), "searched": float(r.get("n_calls", 0) > 0),
                "tokens": float(r.get("prompt_tokens", 0) + r.get("gen_tokens", 0)),
                "abstained": float(bool(r.get("abstained", False))),
                "answer": r.get("answer", ""), "n_correct": nc,
                "a0g": float(bool(L.get("cb_greedy_correct"))) if L else np.nan,
                "a1": float(a1[i]) if i in a1 else np.nan,
            })
    df = pd.DataFrame(out)
    if len(df):
        df["label"] = [label_of(n) if not np.isnan(n) else "?" for n in df.n_correct]
        df["words"] = df.answer.map(words)
        df["chars"] = df.answer.map(lambda s: len(str(s)))
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


# ---------------------------------------------------------------- metrics
def _macro(df, f):
    vals = [f(g) for _, g in df.groupby("dataset")]
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else np.nan


def point_metrics(df: pd.DataFrame, acc_never=None, acc_always=None) -> dict:
    """Macro-averaged metrics over datasets (each dataset weighted equally)."""
    m = {}
    m["acc"] = _macro(df, lambda g: g.acc.mean())
    m["em"] = _macro(df, lambda g: g.em.mean())
    m["calls"] = _macro(df, lambda g: g.calls.mean())
    m["search_rate"] = _macro(df, lambda g: g.searched.mean())
    m["single"] = float(np.mean([df[df.dataset == d].acc.mean() for d in SINGLE if (df.dataset == d).any()])) if df.dataset.isin(SINGLE).any() else np.nan
    m["multi"] = float(np.mean([df[df.dataset == d].acc.mean() for d in MULTI if (df.dataset == d).any()])) if df.dataset.isin(MULTI).any() else np.nan
    m["osr"] = _macro(df, lambda g: g[g.label == "K"].searched.mean() if (g.label == "K").any() else np.nan)
    m["usr"] = _macro(df, lambda g: ((g.searched == 0) & (g.abstained == 0))[g.label == "U"].mean() if (g.label == "U").any() else np.nan)
    m["rh"] = _macro(df, lambda g: ((g.searched == 1) & (g.acc == 0))[g.label == "K"].mean() if (g.label == "K").any() else np.nan)
    # legacy v3 column: P[wrong | greedy-CB correct and searched]
    m["hr_v3"] = _macro(df, lambda g: (g.acc[(g.a0g == 1) & (g.searched == 1)] == 0).mean() if ((g.a0g == 1) & (g.searched == 1)).any() else np.nan)
    m["tokens_per_correct"] = _macro(df, lambda g: g.tokens.sum() / max(g.acc.sum(), 1))
    m["words_mean"] = _macro(df, lambda g: g.words.mean())
    if acc_never is not None and acc_always is not None and acc_always != acc_never:
        m["rng"] = (m["acc"] - acc_never) / (acc_always - acc_never)
    return m


def frontier_auc(points, cmax):
    pts = sorted(set(points), key=lambda x: (x[0], -x[1]))
    front, best = [], -1.0
    for c, a in pts:
        if a > best:
            front.append((c, a))
            best = a
    area, pc, pa = 0.0, 0.0, 0.0
    for c, a in front:
        c = min(c, cmax)
        area += (c - pc) * pa
        pc, pa = c, a
    area += (cmax - pc) * pa
    return area / cmax


# ---------------------------------------------------------------- bootstrap
def strat_weights(datasets: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Multinomial resampling counts stratified by dataset: (n_boot, n) int16."""
    rng = np.random.default_rng(seed)
    n = len(datasets)
    W = np.zeros((n_boot, n), dtype=np.int16)
    for d in np.unique(datasets):
        idx = np.where(datasets == d)[0]
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for b in range(n_boot):
            W[b, idx] = np.bincount(draws[b], minlength=len(idx))
    return W


def macro_rate_boot(W, ds_codes, num, den):
    """Bootstrap macro average over datasets of sum(w*num)/sum(w*den)."""
    out = []
    for d in np.unique(ds_codes):
        mask = ds_codes == d
        Wm = W[:, mask]
        nn = Wm @ num[mask].astype(Wm.dtype)
        dd = Wm @ den[mask].astype(Wm.dtype)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(nn / dd)
    return np.nanmean(np.vstack(out), axis=0)


def ci(x, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    return float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))


# ---------------------------------------------------------------- calibration
def ece(y, p, bins=10, adaptive=False):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
        edges[0], edges[-1] = -1e-9, 1 + 1e-9
    else:
        edges = np.linspace(0, 1, bins + 1)
        edges[0], edges[-1] = -1e-9, 1 + 1e-9
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    e, rel = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
            rel.append((b, int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return float(e), rel
