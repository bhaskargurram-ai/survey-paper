"""Metrics: accuracy, cost, over/under-search, harm, abstention, Pareto frontiers, bootstrap CIs."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .utils import cover_match, exact_match, f1_score, is_abstention


def score_row(traj: dict, answers: list[str]) -> dict:
    a = traj.get("answer", "")
    return {"em": exact_match(a, answers), "f1": f1_score(a, answers), "acc": cover_match(a, answers),
            "abstained": is_abstention(a)}


def summarize(rows: list[dict], label_by_id: dict | None = None, should_abstain: dict | None = None,
              correct_key: str = "acc") -> dict:
    """Aggregate one method on one dataset.

    ``rows``: dicts with keys from Trajectory + ``score_row``.
    ``label_by_id``: id -> necessity record (labels.necessity_labels).
    ``should_abstain``: id -> bool (OverSearchQA).
    """
    n = len(rows)
    if n == 0:
        return {}
    c = np.array([r[correct_key] for r in rows], dtype=float)
    calls = np.array([r["n_calls"] for r in rows], dtype=float)
    pt = np.array([r["prompt_tokens"] for r in rows], dtype=float)
    gt = np.array([r["gen_tokens"] for r in rows], dtype=float)
    out = {
        "n": n, "em": float(np.mean([r["em"] for r in rows])), "f1": float(np.mean([r["f1"] for r in rows])),
        "acc": float(np.mean([r["acc"] for r in rows])),
        "calls_per_q": float(calls.mean()), "searched_frac": float((calls > 0).mean()),
        "gen_tokens_per_q": float(gt.mean()), "total_tokens_per_q": float((pt + gt).mean()),
        "tokens_per_correct": float((pt + gt).sum() / max(c.sum(), 1)),
        "calls_per_correct": float(calls.sum() / max(c.sum(), 1)),
        "forced_frac": float(np.mean([r.get("forced", False) for r in rows])),
    }
    if label_by_id:
        lab = [label_by_id.get(r["id"], {}) for r in rows]
        known = np.array([l.get("label") == "known" for l in lab])
        unknown = np.array([l.get("label") == "unknown" for l in lab])
        cbc = np.array([bool(l.get("cb_greedy_correct")) for l in lab])
        if known.any():
            out["over_search"] = float((calls[known] > 0).mean())            # searched although known
            out["excess_calls_known"] = float(calls[known].mean())
            out["acc_known"] = float(c[known].mean())
        if unknown.any():
            out["under_search"] = float((calls[unknown] == 0).mean())        # answered unknown w/o search
            out["acc_unknown"] = float(c[unknown].mean())
        m = cbc & (calls > 0)
        if m.any():
            out["harm_rate"] = float((c[m] == 0).mean())                      # correct closed-book -> wrong after search
        if cbc.any():
            out["realized_harm"] = float(((c == 0) & cbc & (calls > 0)).sum() / cbc.sum())
        out["frac_known"], out["frac_unknown"] = float(known.mean()), float(unknown.mean())
    if should_abstain:
        y = np.array([bool(should_abstain.get(r["id"])) for r in rows])
        a = np.array([bool(r["abstained"]) for r in rows])
        tp = (a & y).sum()
        out["abstain_rate"] = float(a.mean())
        out["abstain_precision"] = float(tp / a.sum()) if a.sum() else float("nan")
        out["abstain_recall"] = float(tp / y.sum()) if y.sum() else float("nan")
        p, r_ = out["abstain_precision"], out["abstain_recall"]
        out["abstain_f1"] = float(2 * p * r_ / (p + r_)) if p and r_ and not math.isnan(p) else 0.0
        if y.any():
            out["calls_on_unanswerable"] = float(calls[y].mean())
        if (~y).any():
            out["acc_answerable"] = float(c[~y].mean())
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    bs = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference mean(a)-mean(b) on the same questions, 95% CI and two-sided p-value."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
            "p": float(min(1.0, p))}


def pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points (cost, acc); keep those not dominated (lower cost and higher acc)."""
    pts = sorted(set(points), key=lambda x: (x[0], -x[1]))
    front, best = [], -1.0
    for c, a in pts:
        if a > best:
            front.append((c, a))
            best = a
    return front


def frontier_auc(front: list[tuple[float, float]], cmax: float) -> float:
    """Area under the step-wise accuracy-vs-cost frontier on [0, cmax], normalised by cmax.

    Interpreted as the mean accuracy achievable over budgets uniformly drawn from [0, cmax].
    """
    if not front or cmax <= 0:
        return 0.0
    area, prev_c, prev_a = 0.0, 0.0, 0.0
    for c, a in front:
        c = min(c, cmax)
        area += (c - prev_c) * prev_a
        prev_c, prev_a = c, a
    area += (cmax - prev_c) * prev_a
    return area / cmax


def utility(acc: float, calls: float, wrong_confident: float = 0.0, lam: float = 0.1, mu: float = 0.0) -> float:
    """U = acc - lam * calls_per_q - mu * confident-wrong rate (Section 2 of the paper)."""
    return acc - lam * calls - mu * wrong_confident
