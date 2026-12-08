"""Shared types for all methods."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..data import Example
from ..llm import Backend, Gen
from ..retrieval import Retriever


@dataclass
class Ctx:
    llm: Backend
    retriever: Retriever | None
    k: int | None = None              # override each method's default top-k (None = method default)
    max_calls: int | None = None      # search budget (E4); None = method default
    abstain_prompt: bool = False      # allow "I don't know" in prompted baselines (E5)
    temperature: float = 0.0
    seed: int = 0


@dataclass
class Trajectory:
    id: str
    method: str
    answer: str = ""
    n_calls: int = 0
    queries: list[str] = field(default_factory=list)
    doc_ids: list[list[str]] = field(default_factory=list)
    prompt_tokens: int = 0          # sum over all LLM calls (re-fed context counted each turn)
    gen_tokens: int = 0
    turns: int = 0
    finished: bool = True
    forced: bool = False            # answer forced after budget/turn limit
    transcript: str = ""
    extra: dict = field(default_factory=dict)

    def add_gen(self, g: Gen) -> None:
        self.prompt_tokens += g.n_prompt
        self.gen_tokens += g.n_gen
        self.turns += 1

    def to_dict(self) -> dict:
        return asdict(self)


class Method:
    name = "base"
    needs_retriever = True

    def run(self, examples: list[Example], ctx: Ctx) -> list[Trajectory]:
        raise NotImplementedError


def fmt_docs_plain(docs: list[dict]) -> str:
    return "\n".join(f"Doc {i+1}(Title: {d.get('title','')}) {d['text']}" for i, d in enumerate(docs))
