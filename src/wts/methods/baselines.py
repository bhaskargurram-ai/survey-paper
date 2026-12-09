"""Prompted baselines: closed-book (with gate signals), single-shot RAG, IRCoT."""
from __future__ import annotations

import math
import re

from .. import prompts as P
from ..data import Example
from .base import Ctx, Method, Trajectory, fmt_docs_plain

ANS_RE = re.compile(r"(?:so the answer is|the answer is|answer)\s*[:\-]?\s*(.+)", re.IGNORECASE)


# Self-RAG reflection tokens. Text after "[Retrieval]"/"<paragraph>" is a hallucinated passage,
# not the answer, so it is cut off before scoring (cover-match would otherwise credit it).
_SELFRAG_CUT = re.compile(r"\[Retrieval\]|<paragraph>")
_SELFRAG_TOK = re.compile(r"\[(No Retrieval|Utility:\d|Relevant|Irrelevant|Fully supported|Partially supported|"
                          r"No support / Contradictory|Continue to Use Evidence)\]|</?paragraph>|</s>")


def strip_selfrag(text: str) -> str:
    t = _SELFRAG_CUT.split(text or "", maxsplit=1)[0]
    return _SELFRAG_TOK.sub("", t)


def clean_short(text: str) -> str:
    t = strip_selfrag(text).strip()
    t = re.sub(r"^(final )?answer\s*[:\-]\s*", "", t, flags=re.IGNORECASE)
    t = t.split("\n")[0].strip()
    return t.rstrip(".").strip()


def extract_cot_answer(text: str) -> str | None:
    m = None
    for m in ANS_RE.finditer(text or ""):
        pass
    return clean_short(m.group(1)) if m else None


def _yes_prob(gen) -> float:
    """P(Yes) from the first-token top-k distribution (0.5 if unavailable)."""
    if not gen.top:
        return 0.5
    top = gen.top[0]
    py = sum(math.exp(v) for k, v in top.items() if k.strip().lower().startswith("yes"))
    pn = sum(math.exp(v) for k, v in top.items() if k.strip().lower().startswith("no"))
    return py / (py + pn) if py + pn > 0 else (1.0 if gen.text.strip().lower().startswith("yes") else 0.0)


class ClosedBook(Method):
    """No retrieval. Also records the signals used by the post-hoc gates (E1/E2):

    * ``mean_logprob`` / ``min_prob`` / ``mean_entropy`` of the greedy answer (B2)
    * ``verbal_conf`` 0-1, a second prompt asking for confidence (B3)
    * ``p_need`` P(Yes) to "do you need to search?" (B3, SKR-style)
    """

    name = "closed_book"
    needs_retriever = False

    def __init__(self, signals: bool = True, max_tokens: int = 32):
        self.signals, self.max_tokens = signals, max_tokens

    def run(self, examples, ctx):
        llm = ctx.llm
        ps = [llm.chat([{"role": "system", "content": P.SYSTEM},
                        {"role": "user", "content": P.closed_book(e.question, ctx.abstain_prompt)}]) for e in examples]
        gens = [g[0] for g in llm.generate(ps, max_tokens=self.max_tokens, temperature=ctx.temperature,
                                           stop=["\n"], logprobs=5, seed=ctx.seed)]
        trajs = []
        for e, g in zip(examples, gens):
            t = Trajectory(id=e.id, method=self.name, answer=clean_short(g.text))
            t.add_gen(g)
            t.extra.update(mean_logprob=g.mean_logprob, min_prob=g.min_prob, mean_entropy=g.mean_entropy)
            trajs.append(t)
        if self.signals:
            vp = [llm.chat([{"role": "user", "content": P.verbalized_confidence(e.question, t.answer)}])
                  for e, t in zip(examples, trajs)]
            sp = [llm.chat([{"role": "user", "content": P.self_ask_need(e.question)}]) for e in examples]
            vg = [g[0] for g in llm.generate(vp, max_tokens=6, temperature=0.0, logprobs=None)]
            sg = [g[0] for g in llm.generate(sp, max_tokens=2, temperature=0.0, logprobs=10)]
            for t, a, b in zip(trajs, vg, sg):
                m = re.search(r"\d+(\.\d+)?", a.text)
                t.extra["verbal_conf"] = min(100.0, float(m.group())) / 100 if m else 0.5
                t.extra["p_need"] = _yes_prob(b)
                # signal cost is tracked separately so gates can choose to pay for it
                t.extra["signal_prompt_tokens"] = a.n_prompt + b.n_prompt
                t.extra["signal_gen_tokens"] = a.n_gen + b.n_gen
        return trajs


class SingleRAG(Method):
    """Always retrieve once with the question as query, then answer."""

    name = "single_rag"

    def __init__(self, k: int = 5, max_tokens: int = 32):
        self.k, self.max_tokens = k, max_tokens

    def run(self, examples, ctx):
        k = ctx.k or self.k
        docs = ctx.retriever.search([e.question for e in examples], k, examples)
        ps = [ctx.llm.chat([{"role": "system", "content": P.SYSTEM},
                            {"role": "user", "content": P.rag(e.question, fmt_docs_plain(d), ctx.abstain_prompt)}])
              for e, d in zip(examples, docs)]
        gens = [g[0] for g in ctx.llm.generate(ps, max_tokens=self.max_tokens, temperature=ctx.temperature,
                                               stop=["\n"], logprobs=5, seed=ctx.seed)]
        out = []
        for e, d, g in zip(examples, docs, gens):
            t = Trajectory(id=e.id, method=self.name, answer=clean_short(g.text), n_calls=1,
                           queries=[e.question], doc_ids=[[x["id"] for x in d]])
            t.add_gen(g)
            t.extra.update(mean_logprob=g.mean_logprob, min_prob=g.min_prob)
            out.append(t)
        return out


class IRCoT(Method):
    """Interleaving Retrieval with Chain-of-Thought (Trivedi et al., ACL 2023), zero-shot variant.

    Retrieve with the question, then after every generated reasoning sentence retrieve
    again using that sentence, until "So the answer is:" or ``max_steps``.
    """

    name = "ircot"

    def __init__(self, k: int = 3, max_steps: int = 5, max_docs: int = 12):
        self.k, self.max_steps, self.max_docs = k, max_steps, max_docs

    def run(self, examples, ctx):
        k = ctx.k or self.k
        max_calls = ctx.max_calls if ctx.max_calls is not None else self.max_steps
        st = {e.id: {"docs": [], "seen": set(), "cot": "", "t": Trajectory(id=e.id, method=self.name)} for e in examples}

        def add_docs(batch, queries):
            res = ctx.retriever.search(queries, k, batch)
            for e, q, ds in zip(batch, queries, res):
                s = st[e.id]
                s["t"].n_calls += 1
                s["t"].queries.append(q)
                s["t"].doc_ids.append([d["id"] for d in ds])
                for d in ds:
                    if d["id"] not in s["seen"] and len(s["docs"]) < self.max_docs:
                        s["seen"].add(d["id"])
                        s["docs"].append(d)

        active = [e for e in examples if max_calls > 0]
        if active:
            add_docs(active, [e.question for e in active])
        active = list(examples)
        for _ in range(self.max_steps):
            if not active:
                break
            ps = [ctx.llm.chat([{"role": "user", "content": P.ircot(e.question, fmt_docs_plain(st[e.id]["docs"]), st[e.id]["cot"])}])
                  for e in active]
            gens = [g[0] for g in ctx.llm.generate(ps, max_tokens=64, temperature=0.0, stop=["\n"])]
            nxt, queries = [], []
            for e, g in zip(active, gens):
                s = st[e.id]
                s["t"].add_gen(g)
                sent = g.text.strip()
                s["cot"] = (s["cot"] + " " + sent).strip()
                a = extract_cot_answer(sent)
                if a:
                    s["t"].answer = a
                    continue
                if s["t"].n_calls < max_calls and sent:
                    nxt.append(e)
                    queries.append(sent)
                else:
                    nxt.append(e)
                    queries.append(None)
            ret = [(e, q) for e, q in zip(nxt, queries) if q]
            if ret:
                add_docs([e for e, _ in ret], [q for _, q in ret])
            active = nxt
        # force an answer for unfinished
        if active:
            ps = [ctx.llm.chat([{"role": "user", "content": P.rag(e.question, fmt_docs_plain(st[e.id]["docs"]))
                                 + "\nReasoning so far: " + st[e.id]["cot"]}]) for e in active]
            gens = [g[0] for g in ctx.llm.generate(ps, max_tokens=32, temperature=0.0, stop=["\n"])]
            for e, g in zip(active, gens):
                s = st[e.id]
                s["t"].add_gen(g)
                s["t"].answer = clean_short(g.text)
                s["t"].forced = True
        for e in examples:
            st[e.id]["t"].transcript = st[e.id]["cot"]
        return [st[e.id]["t"] for e in examples]
