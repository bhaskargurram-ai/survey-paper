"""G1 - balanced 2x2 abstention study (instruction x policy) for the missing-evidence study (E5).

In the released E5 runs the "I don't know" instruction (wts.prompts.ABSTAIN_HINT) reached only the
closed-book and single-call prompts. This script runs every policy in both arms:
  --arm with     : the same instruction appended for every policy (prompted baselines, IRCoT, prompted
                   agent and the RL agents' question text)
  --arm without  : no instruction for any policy (including the closed-book and single-call baselines)
on OverSearchQA (all items) and gold-removed NQ and PopQA (300 each), with the E1 retriever.

Usage:  python g1_abstention_2x2.py --arm with    --index IVF --corpus WIKI18 --flat FLAT --out RUNS
        python g1_abstention_2x2.py --arm without --index IVF --corpus WIKI18 --flat FLAT --out RUNS
Outputs: RUNS/e5_abst2x2/<model>/<retriever>/<dataset>/<method>{_abst}.jsonl
Analysis (CPU): python -c "from wts.analysis import analyze; print(analyze('RUNS', 'e5_abst2x2'))"
Cost: estimate only, from the repository timing table (E5 about 3 h on one A100 per arm).
"""
import argparse
import sys

from wts import prompts as P
from wts.methods import agents as AG
from _common import run_models

HINT = P.ABSTAIN_HINT.strip()


def patch_all():
    _cot, _ircot, _rag = P.cot_answer, P.ircot, P.rag
    P.cot_answer = lambda q, d, c: _cot(q + " " + HINT, d, c)
    P.ircot = lambda q, d, c: _ircot(q + " " + HINT, d, c)
    P.rag = lambda q, d, abstain=False: _rag(q, d, True)
    for spec in AG.SPECS.values():
        spec.build = (lambda b_: (lambda ctx, q: b_(ctx, q.rstrip() + " " + HINT)))(spec.build)


def cfg_for(a, gold_removed: bool):
    return {
        "exp": "e5_abst2x2", "out_dir": a.out, "batch": 256, "seed": 0,
        "abstain_prompt": a.arm == "with", "suffix": "_abst" if a.arm == "with" else "",
        "data": ({"datasets": ["nq", "popqa"], "n": 300, "seed": 0} if gold_removed
                 else {"datasets": ["oversearchqa"], "n_oversearch": None, "seed": 0}),
        "retriever": {"kind": "e5", "name": "e5", "index": a.index, "corpus": a.corpus, "gold_removed": gold_removed,
                      "flat_index": a.flat, "cache": a.cache},
        "models": [
            {"tag": "qwen2.5-7b-it", "hf": "Qwen/Qwen2.5-7B-Instruct", "methods": ["closed_book", "single_rag", "prompted_searchr1", "ircot", "flare@0.5"]},
            {"tag": "searchr1-7b", "hf": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo", "methods": ["searchr1"]},
            {"tag": "r1searcher-7b", "hf": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL", "methods": ["r1searcher"]},
            {"tag": "research-7b", "hf": "agentrl/ReSearch-Qwen-7B-Instruct", "methods": ["research"]},
            {"tag": "stepsearch-7b", "hf": "Zill1/StepSearch-7B-Base", "methods": ["stepsearch"]},
        ]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["with", "without"], required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--flat", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold-removed", choices=["no", "yes", "both"], default="both")
    ap.add_argument("--only-model", default=None)
    a = ap.parse_args()
    if a.arm == "with":
        patch_all()
    for gr in {"no": [False], "yes": [True], "both": [False, True]}[a.gold_removed]:
        argv = [x for x in sys.argv]
        if a.gold_removed == "both":   # child processes handle one gold-removed setting each
            argv = argv + ["--gold-removed", "yes" if gr else "no"]
            if a.only_model is None:
                run_models(cfg_for(a, gr), None, argv)
                continue
        run_models(cfg_for(a, gr), a.only_model, argv)
