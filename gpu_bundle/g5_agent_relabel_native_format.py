"""G5 - re-label each RL agent with a closed-book prompt in its OWN trained format.

The released agent labels come from each checkpoint's closed-book run with the generic reader prompt
(wts.prompts.closed_book). A reviewer asked whether OSR near 1 is an artefact of that format mismatch.
Here each agent gets its own agent prompt (wts.methods.agents.SPECS[...].build), followed by a short
thought stating that it will answer from its own knowledge and the opening <answer> tag, so it answers
in its trained format without searching. Same protocol as the paper's labels: 8 samples at T=1, top-p 1,
at most 32 new tokens, cover match; K if >=6/8, U if <=2/8; plus one greedy answer.

Usage: python g5_agent_relabel_native_format.py --config configs/e1_main.yaml --out RUNS [--only-model TAG]
Outputs: RUNS/labels_native/<agent>/<dataset>.jsonl   (same fields as RUNS/labels/<model>/<dataset>.jsonl)
Analysis (CPU): python g5_summarize.py --runs RUNS_E1 --new RUNS  -> |K|,|A|,|U| per agent and OSR under both labels.
Cost: estimate only; closed-book sampling is short (8 x 32 tokens), about 5-10 minutes per agent on one A100.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter

import yaml

from wts.methods import agents as AG
from wts.methods.base import Ctx
from wts.methods.baselines import clean_short
from wts.runner import build_llm, load_data
from wts.utils import cover_match

FORCE = "<think> I can answer this from my own knowledge without searching. </think>\n<answer>"
FORCE_HIPRAG = " I can answer this from my own knowledge without searching.</reasoning>\n</step>\n</think>\n<answer>"


def prompt_for(spec, ctx, q):
    base = spec.build(ctx, q)
    if spec.name == "hiprag":
        return base + FORCE_HIPRAG
    if base.rstrip().endswith("<think>"):          # prompt already opened the thought (e.g. R1-Searcher, ASearcher)
        return base.rstrip() + FORCE[len("<think>"):]
    return base + ("" if base.endswith("\n") else "\n") + FORCE


def post(spec, text):
    a = text.split("</answer>")[0]
    return clean_short(spec.answer_post(AG._strip_answer(a)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-model", default=None)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    agents = [m for m in cfg["models"] if any(x in AG.SPECS for x in m["methods"]) and m["tag"] != "selfrag-7b"
              and not any(x == "single_rag" for x in m["methods"])]
    if a.only_model is None:
        for m in agents:
            subprocess.run([sys.executable, *sys.argv, "--only-model", m["tag"]])
        sys.exit(0)
    m = next(x for x in agents if x["tag"] == a.only_model)
    spec = AG.SPECS[next(x for x in m["methods"] if x in AG.SPECS)]
    llm = build_llm(m)
    ctx = Ctx(llm=llm, retriever=None)
    data = load_data(cfg["data"])
    for ds, exs in data.items():
        p = os.path.join(a.out, "labels_native", m["tag"], ds + ".jsonl")
        if os.path.exists(p):
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        ps = [prompt_for(spec, ctx, e.question) for e in exs]
        samples = llm.generate(ps, max_tokens=32, temperature=1.0, top_p=1.0, n=a.n, stop=["</answer>", "<search>"], seed=0)
        greedy = llm.generate(ps, max_tokens=32, temperature=0.0, stop=["</answer>", "<search>"])
        with open(p, "w") as f:
            for e, gs, g0 in zip(exs, samples, greedy):
                ans = [post(spec, g.text) for g in gs]
                c = sum(bool(cover_match(x, e.answers)) for x in ans)
                top = Counter(x.lower() for x in ans).most_common(1)
                f.write(json.dumps({"id": e.id, "n_correct": int(c), "n": a.n,
                                    "label": "known" if c >= 6 else "unknown" if c <= 2 else "uncertain",
                                    "cb_greedy": post(spec, g0[0].text), "cb_greedy_correct": bool(cover_match(post(spec, g0[0].text), e.answers)),
                                    "consistency": (top[0][1] / a.n) if top else 0.0, "samples": ans,
                                    "prompt_format": "agent-native"}) + "\n")
        print(m["tag"], ds, "done", flush=True)
