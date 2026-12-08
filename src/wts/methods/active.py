"""Step-level active retrieval (taxonomy A2): FLARE and a DRAGIN-style trigger.

Both generate an answer sentence by sentence. Before committing a sentence they
inspect the token distribution of a tentative draft and decide whether to retrieve.

* FLARE-direct (Jiang et al., EMNLP 2023): retrieve if any token in the draft has
  probability < ``theta``; query = draft with low-probability tokens masked out.
* DRAGIN-lite: retrieve if max over content tokens of (entropy x position weight)
  exceeds ``theta``; query = question + content words preceding the uncertain token.
  The original DRAGIN (Su et al., ACL 2024) also weights tokens by attention, which
  needs eager attention outputs; vLLM does not expose them, so this variant drops
  the attention term. Report it as "DRAGIN-lite" and, if you want the exact method,
  run the official repo on a subset to estimate the gap (notebook 04, optional cell).
"""
from __future__ import annotations

import math
import re

from .. import prompts as P
from .base import Ctx, Method, Trajectory, fmt_docs_plain
from .baselines import clean_short, extract_cot_answer

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being this that
these those it its as which who whom what when where why how do does did has have had not no yes so than then
there their they he she his her i you we me my our your also into over under about after before""".split())

_SENT_END = re.compile(r"(?<=[.!?])\s")


def first_sentence(gen):
    """Cut a generation to its first sentence; return (text, n_tokens_kept)."""
    text = gen.text.strip("\n")
    m = _SENT_END.search(text)
    cut = m.start() if m else len(text)
    sent = text[:cut].strip()
    if not gen.tokens:
        return sent, 0
    acc, n = 0, 0
    for tok in gen.tokens:
        if acc >= cut:
            break
        acc += len(tok)
        n += 1
    return sent, n


class ActiveRAG(Method):
    name = "active"

    def __init__(self, theta: float, k: int = 3, max_sentences: int = 6, max_calls: int = 6):
        self.theta, self.k, self.max_sentences, self.max_calls = theta, k, max_sentences, max_calls

    # hooks -----------------------------------------------------------------
    def trigger(self, gen, n_keep) -> tuple[bool, float]:
        raise NotImplementedError

    def query(self, question, gen, n_keep, sent) -> str:
        raise NotImplementedError

    # loop ------------------------------------------------------------------
    def run(self, examples, ctx):
        k = ctx.k or self.k
        max_calls = ctx.max_calls if ctx.max_calls is not None else self.max_calls
        st = {e.id: {"cot": "", "docs": [], "t": Trajectory(id=e.id, method=self.name), "scores": []} for e in examples}
        active = list(examples)
        for _ in range(self.max_sentences):
            if not active:
                break
            ps = [ctx.llm.chat([{"role": "user", "content": P.cot_answer(e.question, fmt_docs_plain(st[e.id]["docs"]), st[e.id]["cot"])}])
                  for e in active]
            drafts = [g[0] for g in ctx.llm.generate(ps, max_tokens=64, temperature=0.0, stop=["\n"], logprobs=5)]
            need, queries, keep = [], [], []
            for e, g in zip(active, drafts):
                s = st[e.id]
                s["t"].add_gen(g)
                sent, n_keep = first_sentence(g)
                fire, score = self.trigger(g, n_keep)
                s["scores"].append(score)
                if fire and s["t"].n_calls < max_calls:
                    need.append(e)
                    queries.append(self.query(e.question, g, n_keep, sent))
                else:
                    keep.append((e, sent))
            if need:
                res = ctx.retriever.search(queries, k, need)
                ps2 = []
                for e, q, ds in zip(need, queries, res):
                    s = st[e.id]
                    s["docs"] = ds
                    s["t"].n_calls += 1
                    s["t"].queries.append(q)
                    s["t"].doc_ids.append([d["id"] for d in ds])
                    ps2.append(ctx.llm.chat([{"role": "user", "content": P.cot_answer(e.question, fmt_docs_plain(ds), s["cot"])}]))
                regen = [g[0] for g in ctx.llm.generate(ps2, max_tokens=64, temperature=0.0, stop=["\n"], logprobs=5)]
                for e, g in zip(need, regen):
                    st[e.id]["t"].add_gen(g)
                    keep.append((e, first_sentence(g)[0]))
            nxt = []
            order = {e.id: i for i, e in enumerate(active)}
            for e, sent in sorted(keep, key=lambda x: order[x[0].id]):
                s = st[e.id]
                s["cot"] = (s["cot"] + " " + sent).strip()
                a = extract_cot_answer(sent)
                if a:
                    s["t"].answer = a
                elif sent:
                    nxt.append(e)
                else:  # empty sentence: stop and force
                    nxt.append(e)
                    s["stall"] = s.get("stall", 0) + 1
            active = [e for e in nxt if st[e.id].get("stall", 0) < 2]
        unfinished = [e for e in examples if not st[e.id]["t"].answer]
        if unfinished:
            ps = [ctx.llm.chat([{"role": "user", "content": P.rag(e.question, fmt_docs_plain(st[e.id]["docs"]) or "(none)")
                                 + "\nReasoning so far: " + st[e.id]["cot"]}]) for e in unfinished]
            for e, g in zip(unfinished, [g[0] for g in ctx.llm.generate(ps, max_tokens=32, temperature=0.0, stop=["\n"])]):
                st[e.id]["t"].add_gen(g)
                st[e.id]["t"].answer = clean_short(g.text)
                st[e.id]["t"].forced = True
        for e in examples:
            s = st[e.id]
            s["t"].transcript = s["cot"]
            s["t"].extra["trigger_scores"] = s["scores"]
        return [st[e.id]["t"] for e in examples]


class FLARE(ActiveRAG):
    def __init__(self, theta: float = 0.4, beta: float = 0.4, **kw):
        super().__init__(theta, **kw)
        self.beta = beta
        self.name = f"flare@{theta}"

    def trigger(self, gen, n_keep):
        lps = gen.logprobs[: max(1, n_keep)]
        if not lps:
            return False, 1.0
        mp = math.exp(min(lps))
        return mp < self.theta, mp

    def query(self, question, gen, n_keep, sent):
        toks = gen.tokens[:n_keep] if n_keep else gen.tokens
        kept = "".join(t for t, lp in zip(toks, gen.logprobs) if math.exp(lp) >= self.beta).strip()
        return kept if len(kept.split()) >= 3 else f"{question} {kept}".strip()


class DRAGINLite(ActiveRAG):
    def __init__(self, theta: float = 1.2, **kw):
        super().__init__(theta, **kw)
        self.name = f"dragin_lite@{theta}"

    @staticmethod
    def _content(tok: str) -> bool:
        w = re.sub(r"[^\w]", "", tok).lower()
        return bool(w) and w not in STOP and not w.isdigit() or (w.isdigit() and len(w) >= 3)

    def trigger(self, gen, n_keep):
        n = max(1, n_keep)
        best, pos = 0.0, -1
        for i, (tok, h) in enumerate(zip(gen.tokens[:n], gen.entropies[:n])):
            if self._content(tok) and h > best:
                best, pos = h, i
        self._pos = pos
        return best > self.theta, best

    def query(self, question, gen, n_keep, sent):
        pos = getattr(self, "_pos", -1)
        prefix = gen.tokens[:pos] if pos > 0 else []
        words = [re.sub(r"[^\w\-]", "", t) for t in prefix if self._content(t)]
        return f"{question} {' '.join(w for w in words if w)}".strip()
