"""Dataset loaders. Every loader returns a list of :class:`Example`.

Sources (verified Dec 2026):
* FlashRAG benchmark files: HF dataset ``RUC-NLPIR/FlashRAG_datasets``, files
  ``<config>/<split>.jsonl`` with fields ``id, question, golden_answers, metadata``.
  PopQA metadata carries ``s_pop``/``o_pop`` popularity.
* OverSearchQA (Apple, arXiv 2601.05503): github.com/apple/ml-over-searching,
  ``data/{AU,FP,UC}.json`` (JSON lines) with ``should_abstain``.
* When2Call (NVIDIA): HF ``nvidia/When2Call``; see :mod:`wts.tools_eval`.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field

FLASHRAG_REPO = "RUC-NLPIR/FlashRAG_datasets"
QA_DATASETS = {
    # name: (config, default eval split, hops)
    "nq": ("nq", "test", 1),
    "triviaqa": ("triviaqa", "test", 1),
    "popqa": ("popqa", "test", 1),
    "hotpotqa": ("hotpotqa", "dev", 2),
    "2wiki": ("2wikimultihopqa", "dev", 2),
    "musique": ("musique", "dev", 2),
}
OVERSEARCH_URL = "https://raw.githubusercontent.com/apple/ml-over-searching/main/data/{cat}.json"


@dataclass
class Example:
    id: str
    question: str
    answers: list[str]
    dataset: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Example":
        return Example(**d)


def _hf_jsonl(config: str, split: str, cache_dir: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        FLASHRAG_REPO, f"{config}/{split}.jsonl", repo_type="dataset", cache_dir=cache_dir
    )


def load_qa(
    name: str,
    split: str | None = None,
    n: int | None = 500,
    seed: int = 0,
    cache_dir: str | None = None,
    exclude_ids: set[str] | None = None,
) -> list[Example]:
    """Load a FlashRAG QA dataset and take a fixed random subset of ``n`` questions.

    The subset is deterministic in (name, split, n, seed) so every method sees the
    same questions. ``exclude_ids`` lets you draw a disjoint *train* pool for the
    probe / Adaptive-RAG classifier from the same split when no train split exists.
    """
    config, default_split, hops = QA_DATASETS[name]
    split = split or default_split
    path = _hf_jsonl(config, split, cache_dir)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if exclude_ids and str(r["id"]) in exclude_ids:
                continue
            meta = dict(r.get("metadata") or {})
            meta["hops"] = hops
            meta["split"] = split
            rows.append(
                Example(
                    id=f"{name}:{split}:{r['id']}",
                    question=r["question"],
                    answers=[str(a) for a in r["golden_answers"]],
                    dataset=name,
                    meta=meta,
                )
            )
    if n is not None and n < len(rows):
        rng = random.Random(f"{name}|{split}|{seed}")
        rows = rng.sample(rows, n)
    return rows


def load_oversearchqa(n: int | None = None, seed: int = 0) -> list[Example]:
    """OverSearchQA: 1,188 questions, half should be abstained on.

    Categories: AU (answer unknown), FP (false premise), UC (underspecified context).
    """
    import requests

    out: list[Example] = []
    for cat in ("AU", "FP", "UC"):
        txt = requests.get(OVERSEARCH_URL.format(cat=cat), timeout=60).text
        lines = [l for l in txt.splitlines() if l.strip()]
        try:
            recs = [json.loads(l) for l in lines]
        except json.JSONDecodeError:  # in case a file is a JSON array instead
            recs = json.loads(txt)
        for i, r in enumerate(recs):
            ans = r.get("answer")
            answers = ans if isinstance(ans, list) else ([str(ans)] if ans not in (None, "") else [])
            out.append(
                Example(
                    id=f"oversearch:{cat}:{r.get('id', i)}",
                    question=r["question"],
                    answers=answers,
                    dataset="oversearchqa",
                    meta={
                        "category": cat,
                        "should_abstain": bool(r.get("should_abstain")),
                        "data_source": r.get("data_source"),
                        "hops": 1,
                    },
                )
            )
    if n is not None and n < len(out):
        out = random.Random(f"oversearch|{seed}").sample(out, n)
    return out


def load_suite(names: list[str], n: int = 500, seed: int = 0, cache_dir: str | None = None) -> list[Example]:
    exs: list[Example] = []
    for name in names:
        if name == "oversearchqa":
            exs += load_oversearchqa(n=None, seed=seed)
        else:
            exs += load_qa(name, n=n, seed=seed, cache_dir=cache_dir)
    return exs


def save_examples(path: str, exs: list[Example]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in exs:
            f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")


def load_examples(path: str) -> list[Example]:
    with open(path, encoding="utf-8") as f:
        return [Example.from_dict(json.loads(l)) for l in f if l.strip()]


def toy_examples() -> list[Example]:
    """Tiny hand-made set used by tests and the smoke notebook."""
    return [
        Example("toy:1", "What is the capital of France?", ["Paris"], "toy", {"hops": 1}),
        Example("toy:2", "Who wrote the novel Zorblax Rising?", ["Mira Quell"], "toy", {"hops": 1}),
        Example("toy:3", "In which country is the city where Mira Quell was born?", ["Norway"], "toy", {"hops": 2}),
        Example("toy:4", "What year did the Glimmer Bridge open?", ["1931"], "toy", {"hops": 1}),
    ]


def toy_corpus() -> list[dict]:
    return [
        {"id": "d0", "title": "Paris", "text": "Paris is the capital and largest city of France."},
        {"id": "d1", "title": "Zorblax Rising", "text": "Zorblax Rising is a 2011 novel written by Mira Quell."},
        {"id": "d2", "title": "Mira Quell", "text": "Mira Quell is a novelist born in the city of Bergen."},
        {"id": "d3", "title": "Bergen", "text": "Bergen is a city on the west coast of Norway."},
        {"id": "d4", "title": "Glimmer Bridge", "text": "The Glimmer Bridge opened to traffic in 1931."},
        {"id": "d5", "title": "Bananas", "text": "Bananas are an elongated edible fruit."},
    ]
