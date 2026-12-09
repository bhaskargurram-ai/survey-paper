"""Self-RAG (Asai et al., ICLR 2024), short-form inference with selfrag/selfrag_llama2_7b.

Follows retrieval_lm/run_short_form.py: prompt "### Instruction:\\n{q}\\n\\n### Response:\\n";
retrieve if p([Retrieval]) / (p([Retrieval]) + p([No Retrieval])) > threshold at the first
generated position (README setting: threshold 0.2); when retrieving, generate once per
paragraph "[Retrieval]<paragraph>{title}\\n{text}</paragraph>" and pick the best by
w_rel*rel + w_sup*support + w_use*utility + exp(mean token logprob) (weights 1, 1, 0.5).

Deviations (documented in the paper's appendix):
* The official code applies the ratio to raw log-probs; we use probabilities as in the paper.
* Paragraphs come from the shared retriever (default e5/wiki-18, k=5) instead of the
  pre-retrieved Contriever passages shipped with Self-RAG's eval files.
* Both branches (no-retrieval and retrieval) are generated for every question so the
  retrieval threshold can be swept post hoc. Cost is charged only for the branch the
  chosen threshold would have run.
"""
from __future__ import annotations

import math
import re

from .base import Ctx, Method, Trajectory

PROMPT = "### Instruction:\n{q}\n\n### Response:\n"
REL = ["[Relevant]", "[Irrelevant]"]
SUP = ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]"]
UTIL = [f"[Utility:{i}]" for i in range(1, 6)]
_STRIP = re.compile(r"\[[^\]]*\]|</?paragraph>|</s>|<\|endoftext\|>")


def strip_reflection(s: str) -> str:
    s = re.split(r"\[Retrieval\]|<paragraph>", s or "", maxsplit=1)[0]   # the rest is a hallucinated passage
    return _STRIP.sub("", s).strip().split("\n")[0].strip()


def _group_probs(top: dict, names: list[str]) -> list[float] | None:
    vals = [top.get(n) for n in names]
    if all(v is None for v in vals):
        return None
    ps = [math.exp(v) if v is not None else 0.0 for v in vals]
    z = sum(ps) or 1.0
    return [p / z for p in ps]


def _score_paragraph_gen(g, w_rel=1.0, w_sup=1.0, w_use=0.5) -> float:
    rel = sup = use = None
    for top in g.top:
        if rel is None:
            p = _group_probs(top, REL)
            if p:
                rel = p[0]
        if sup is None:
            p = _group_probs(top, SUP)
            if p:
                sup = p[0] + 0.5 * p[1]
        if use is None:
            p = _group_probs(top, UTIL)
            if p:
                use = sum(w * x for w, x in zip([-1, -0.5, 0, 0.5, 1], p))
    seq = math.exp(g.mean_logprob) if g.logprobs else 0.0
    return w_rel * (rel or 0) + w_sup * (sup or 0) + w_use * (use or 0) + seq


class SelfRAG(Method):
    name = "selfrag"

    def __init__(self, threshold: float = 0.2, k: int = 5, max_tokens: int = 100):
        self.threshold, self.k, self.max_tokens = threshold, k, max_tokens

    def run(self, examples, ctx: Ctx):
        llm, k = ctx.llm, ctx.k or self.k
        ret_id, noret_id = llm.token_id("[Retrieval]"), llm.token_id("[No Retrieval]")
        ids = [i for i in (ret_id, noret_id) if i is not None] or None
        base = [PROMPT.format(q=e.question) for e in examples]
        first = [g[0] for g in llm.generate(base, max_tokens=1, temperature=0.0, logprobs=20, logprob_token_ids=ids)]
        p_ret = []
        for g in first:
            top = g.top[0] if g.top else {}
            pr = _group_probs(top, ["[Retrieval]", "[No Retrieval]"])
            p_ret.append(pr[0] if pr else (1.0 if "[Retrieval]" in g.text else 0.0))
        # branch A: no retrieval
        noret = [g[0] for g in llm.generate([b + "[No Retrieval]" for b in base], max_tokens=self.max_tokens,
                                            temperature=0.0, logprobs=None)]
        # branch B: retrieval, one generation per paragraph
        docs = ctx.retriever.search([e.question for e in examples], k, examples)
        flat, owner = [], []
        for i, (b, ds) in enumerate(zip(base, docs)):
            for d in ds:
                flat.append(b + f"[Retrieval]<paragraph>{d.get('title','')}\n{d['text']}</paragraph>")
                owner.append(i)
        pg = [g[0] for g in llm.generate(flat, max_tokens=self.max_tokens, temperature=0.0, logprobs=20)] if flat else []
        best = {}
        for i, g in zip(owner, pg):
            sc = _score_paragraph_gen(g)
            cost = best.get(i, (None, None, 0, 0))
            pt, gt = cost[2] + g.n_prompt, cost[3] + g.n_gen
            if i not in best or sc > best[i][0]:
                best[i] = (sc, strip_reflection(g.text), pt, gt)
            else:
                best[i] = (best[i][0], best[i][1], pt, gt)
        out = []
        for i, e in enumerate(examples):
            t = Trajectory(id=e.id, method=self.name)
            t.add_gen(first[i])
            a_no = strip_reflection(noret[i].text)
            _, a_ret, rp, rg = best.get(i, (0, a_no, 0, 0))
            t.extra.update(p_ret=p_ret[i], ans_noret=a_no, ans_ret=a_ret,
                           cost_noret=[noret[i].n_prompt, noret[i].n_gen], cost_ret=[rp, rg],
                           ret_query=e.question, ret_doc_ids=[d["id"] for d in docs[i]],
                           first_prompt_tokens=first[i].n_prompt)
            if p_ret[i] > self.threshold:
                t.answer, t.n_calls = a_ret, 1
                t.queries, t.doc_ids = [e.question], [[d["id"] for d in docs[i]]]
                t.prompt_tokens += rp
                t.gen_tokens += rg
            else:
                t.answer = a_no
                t.prompt_tokens += noret[i].n_prompt
                t.gen_tokens += noret[i].n_gen
            out.append(t)
        return out
