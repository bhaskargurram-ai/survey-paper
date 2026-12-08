import re

import pytest

from wts.llm import MockBackend


def toy_policy(prompt: str) -> str:
    """A scripted 'model' that behaves sensibly on the toy set."""
    p = prompt
    # --- tag agents (Search-R1 family / R1-Searcher / ReSearch) ---
    if "<search> query </search>" in p or "search engine by" in p:
        if "Zorblax" in p and "<information>Doc" not in p:
            return "<think>I do not know the author.</think>\n<search> Zorblax Rising author </search>"
        if "Zorblax" in p and "Mira Quell" in p:
            return "<think>Doc says Mira Quell.</think>\n<answer> Mira Quell </answer>"
        return "<think>I know this.</think>\n<answer> Paris </answer>"
    if "<|begin_of_query|>" in p:
        if "<|begin_of_documents|>" not in p:
            return " need info <|begin_of_query|> Zorblax Rising author <|end_of_query|>"
        return " found </think>\n\n<answer> Mira Quell </answer>"
    if "wikipedia search tool" in p:
        if "<result>\n" not in p:
            return "<think>search</think> <search> Zorblax Rising </search>"
        return "<think>ok</think> <answer> The final answer is \\[ \\boxed{Mira Quell} \\] </answer>"
    # --- Self-RAG ---
    if p.startswith("### Instruction:"):
        if p.endswith("### Response:\n"):
            return "[Retrieval]"
        if "<paragraph>" in p:
            return "[Relevant]Mira Quell[Fully supported][Utility:5]" if "Mira Quell" in p else "[Irrelevant]Unknown[Utility:1]"
        return "Paris" if "France" in p else "Bob"
    # --- prompted baselines ---
    if "Reply with only a number" in p:
        return "90" if "France" in p else "20"
    if "Reply with only Yes or No" in p:
        return "No" if "France" in p else "Yes"
    if "Next sentence:" in p or "Continue with the next sentence only:" in p:
        if "Mira Quell" in p and "Documents" in p and "(none" not in p.split("Documents:")[1][:20]:
            return "The novel was written by Mira Quell. So the answer is: Mira Quell."
        if "France" in p:
            return "So the answer is: Paris."
        return "The author of the book is someone."
    if "Documents:" in p:
        m = re.search(r"written by ([A-Z][a-z]+ [A-Z][a-z]+)", p)
        if "Zorblax" in p and m:
            return m.group(1)
        if "France" in p:
            return "Paris"
        return "I don't know"
    if "France" in p:
        return "Paris"
    return "Bob Smith"


def toy_conf(prompt: str) -> float:
    return -0.05 if "France" in prompt else -2.0


@pytest.fixture
def mock_llm():
    return MockBackend(toy_policy, toy_conf)


@pytest.fixture
def toy_retriever():
    from wts.data import toy_corpus
    from wts.retrieval import BM25sRetriever

    return BM25sRetriever(toy_corpus(), name="toy")
