import numpy as np

from wts.metrics import frontier_auc, paired_bootstrap, pareto_frontier, summarize
from wts.utils import cover_match, exact_match, f1_score, is_abstention


def test_answer_metrics():
    assert exact_match("The Paris.", ["paris"]) == 1
    assert cover_match("It is Paris, France", ["Paris"]) == 1
    assert 0 < f1_score("Paris France", ["Paris"]) < 1
    assert is_abstention("I don't know") and not is_abstention("Paris")


def test_pareto_and_auc():
    f = pareto_frontier([(0, 0.3), (1, 0.5), (1, 0.4), (2, 0.45), (3, 0.6)])
    assert f == [(0, 0.3), (1, 0.5), (3, 0.6)]
    auc = frontier_auc(f, 3.0)
    assert abs(auc - (0.3 * 1 + 0.5 * 2) / 3) < 1e-9


def test_over_under_harm():
    rows = [
        {"id": "a", "em": 1, "f1": 1, "acc": 1, "abstained": False, "n_calls": 1, "prompt_tokens": 10, "gen_tokens": 2},
        {"id": "b", "em": 0, "f1": 0, "acc": 0, "abstained": False, "n_calls": 0, "prompt_tokens": 10, "gen_tokens": 2},
        {"id": "c", "em": 0, "f1": 0, "acc": 0, "abstained": False, "n_calls": 2, "prompt_tokens": 10, "gen_tokens": 2},
    ]
    labels = {"a": {"label": "known", "cb_greedy_correct": True},
              "b": {"label": "unknown", "cb_greedy_correct": False},
              "c": {"label": "known", "cb_greedy_correct": True}}
    s = summarize(rows, labels)
    assert s["over_search"] == 1.0          # both known questions searched
    assert s["under_search"] == 1.0         # the unknown one did not
    assert s["harm_rate"] == 0.5            # c was right closed-book, wrong after search
    assert abs(s["calls_per_q"] - 1.0) < 1e-9


def test_paired_bootstrap():
    r = paired_bootstrap(np.ones(50), np.zeros(50))
    assert r["diff"] == 1 and r["p"] < 0.01
