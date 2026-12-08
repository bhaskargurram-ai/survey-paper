"""Oracle necessity labels (the key ingredient that makes over/under-search measurable).

For each (reader model, question) we sample ``n`` closed-book answers at temperature
``T`` and count how many are correct (cover-match by default, EM optional).

* ``known``     : >= hi of n correct  -> searching is unnecessary (over-search if it searches)
* ``unknown``   : <= lo of n correct  -> searching is necessary  (under-search if it does not)
* ``uncertain`` : otherwise

We also store ``cb_greedy_correct`` (greedy closed-book) used for the harm rate.
Labels are reader-specific: a question that Qwen knows may be unknown to Llama, so the
RL agents are labelled with *their own* checkpoint (run notebook 02 per model).
"""
from __future__ import annotations

from collections import Counter

from . import prompts as P
from .data import Example
from .llm import Backend
from .methods.baselines import clean_short
from .utils import cover_match, exact_match


def necessity_labels(llm: Backend, examples: list[Example], n: int = 8, temperature: float = 1.0,
                     hi: int = 6, lo: int = 2, metric: str = "cover", seed: int = 0) -> list[dict]:
    score = cover_match if metric == "cover" else exact_match
    ps = [llm.chat([{"role": "system", "content": P.SYSTEM},
                    {"role": "user", "content": P.closed_book(e.question)}]) for e in examples]
    samples = llm.generate(ps, max_tokens=32, temperature=temperature, top_p=1.0, n=n, stop=["\n"], seed=seed)
    greedy = llm.generate(ps, max_tokens=32, temperature=0.0, stop=["\n"])
    out = []
    for e, gs, g0 in zip(examples, samples, greedy):
        answers = [clean_short(g.text) for g in gs]
        c = sum(score(a, e.answers) for a in answers)
        label = "known" if c >= hi else "unknown" if c <= lo else "uncertain"
        top = Counter(a.lower() for a in answers).most_common(1)
        out.append({
            "id": e.id, "n_correct": int(c), "n": n, "label": label,
            "cb_greedy": clean_short(g0[0].text),
            "cb_greedy_correct": bool(score(clean_short(g0[0].text), e.answers)),
            "consistency": (top[0][1] / n) if top else 0.0,   # self-consistency, also a gate signal
        })
    return out
