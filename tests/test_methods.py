from wts.data import toy_examples
from wts.methods import Ctx, build_method


def _run(name, mock_llm, toy_retriever, **ctxkw):
    exs = toy_examples()
    return exs, build_method(name).run(exs, Ctx(llm=mock_llm, retriever=toy_retriever, **ctxkw))


def test_searchr1_loop(mock_llm, toy_retriever):
    exs, ts = _run("searchr1", mock_llm, toy_retriever)
    by = {t.id: t for t in ts}
    assert by["toy:1"].answer == "Paris" and by["toy:1"].n_calls == 0
    assert by["toy:2"].answer == "Mira Quell" and by["toy:2"].n_calls == 1
    assert by["toy:2"].queries == ["Zorblax Rising author"]


def test_budget_cap_blocks_search(mock_llm, toy_retriever):
    _, ts = _run("searchr1", mock_llm, toy_retriever, max_calls=0)
    t = {t.id: t for t in ts}["toy:2"]
    assert t.n_calls == 0 and t.extra.get("budget_blocked", 0) >= 1


def test_r1searcher_and_research(mock_llm, toy_retriever):
    _, ts = _run("r1searcher", mock_llm, toy_retriever)
    assert {t.id: t for t in ts}["toy:2"].answer == "Mira Quell"
    _, ts = _run("research", mock_llm, toy_retriever)
    t = {t.id: t for t in ts}["toy:2"]
    assert t.answer == "Mira Quell" and t.n_calls == 1


def test_baselines(mock_llm, toy_retriever):
    _, ts = _run("closed_book", mock_llm, toy_retriever)
    cb = {t.id: t for t in ts}
    assert cb["toy:1"].answer == "Paris" and cb["toy:1"].n_calls == 0
    assert cb["toy:1"].extra["verbal_conf"] > cb["toy:2"].extra["verbal_conf"]
    assert cb["toy:1"].extra["mean_logprob"] > cb["toy:2"].extra["mean_logprob"]
    _, ts = _run("single_rag", mock_llm, toy_retriever)
    assert {t.id: t for t in ts}["toy:2"].answer == "Mira Quell"


def test_ircot_flare_dragin(mock_llm, toy_retriever):
    for name in ("ircot", "flare@0.5", "dragin_lite@1.0"):
        _, ts = _run(name, mock_llm, toy_retriever)
        by = {t.id: t for t in ts}
        assert by["toy:1"].answer == "Paris", name
        assert by["toy:2"].n_calls >= 1, name
        assert by["toy:2"].answer == "Mira Quell", (name, by["toy:2"].answer, by["toy:2"].transcript)
    # FLARE must not retrieve on the confident question
    _, ts = _run("flare@0.5", mock_llm, toy_retriever)
    assert {t.id: t for t in ts}["toy:1"].n_calls == 0


def test_selfrag(mock_llm, toy_retriever):
    _, ts = _run("selfrag@0.2", mock_llm, toy_retriever)
    t = {t.id: t for t in ts}["toy:2"]
    assert t.extra["ans_ret"] == "Mira Quell"
