"""End-to-end: runner -> labels -> analysis (gates, router, Self-RAG sweep) on the toy set."""
import os

import pandas as pd

from wts.analysis import analyze, plot_over_under, plot_pareto
from wts.runner import run_config


def test_end_to_end(tmp_path, mock_llm, toy_retriever):
    cfg = {
        "exp": "toy",
        "out_dir": str(tmp_path / "runs"),
        "data": {"datasets": ["toy"]},
        "retriever": {"kind": "toy"},
        "models": [{"tag": "mock", "hf": "mock",
                    "methods": ["closed_book", "single_rag", "ircot", "flare@0.5", "selfrag", "searchr1"]}],
        "_llm_override": mock_llm,
        "_retriever_override": toy_retriever,
        "batch": 3,
    }
    logs = []
    run_config(cfg, labels=True, log=logs.append)
    run_config(cfg, log=logs.append)
    # resume: second run skips everything
    logs2 = []
    run_config(cfg, log=logs2.append)
    assert all("[skip]" in l for l in logs2 if l.strip().startswith("[skip]") or "/" in l)
    df, cv = analyze(str(tmp_path / "runs"), "toy", str(tmp_path / "res"))
    methods = set(df.method)
    assert {"closed_book", "single_rag", "searchr1", "gate:oracle", "gate:mean_logprob", "adaptive_rag(router)"} <= methods
    sr = df[(df.method == "searchr1")].iloc[0]
    assert sr.calls_per_q > 0 and 0 <= sr.over_search <= 1
    assert (cv.method == "selfrag").any()
    plot_pareto(df, cv, "toy", "toy", str(tmp_path / "p.pdf"))
    plot_over_under(df, str(tmp_path / "o.pdf"), "toy")
    assert os.path.exists(tmp_path / "p.pdf")
    assert os.path.exists(tmp_path / "res" / "frontier_auc.csv")
