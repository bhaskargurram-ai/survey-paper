"""G1 - E5 abstention prompt equalisation (2x2: with / without the abstention instruction).

NOT RUN in the v4 revision (no GPU in the revision environment). Turnkey on one A100-40GB/80GB
or L4-24GB (vLLM, fp16/bf16), with the SEARCHCAL repository installed (`pip install -e .`)
and the E5 index built by notebook 01.

Why: in v3/v4 E5 the "I don't know" instruction (wts.prompts.ABSTAIN_HINT) reaches only the
closed-book and single-call RAG prompts (wts/methods/baselines.py). IRCoT, FLARE, the prompted
agent and the released RL agents never see it, so the E5 abstention gap is confounded with the
prompt. This script re-runs every multi-step policy with the same sentence appended to the
question, leaving everything else unchanged, and writes runs under exp "e5_abst2x2".

Usage (Colab / single GPU):
  python g1_abstention_2x2.py --index /path/e5_ivfpq.index --corpus /path/wiki-18.jsonl \
      --flat /path/e5_Flat.index --out /path/runs --arm with      # then --arm without
Outputs: runs/e5_abst2x2/<model>/e5[+goldrm]/<dataset>/<method>{_abst,}.jsonl
Analysis: python ../run_cpu_analyses.py style summary via wts.analysis.analyze(runs, "e5_abst2x2").
Estimated cost (from the v3 E5 run, README timing table "E5 ~3 h A100"): about 3-4 h on one A100
(~US$5-8 at typical 2026 single-GPU rental prices; estimate, not measured). Peak VRAM ~ 18-22 GB (7B fp16 + KV cache).
"""
import argparse
import copy

from wts import prompts as P
from wts.methods import agents as AG
from wts.runner import run_config

HINT = P.ABSTAIN_HINT.strip()


def patch_all():
    """Append the abstention instruction to every multi-step prompt and agent question."""
    _cot, _ircot, _rag = P.cot_answer, P.ircot, P.rag
    P.cot_answer = lambda q, d, c: _cot(q + " " + HINT, d, c)
    P.ircot = lambda q, d, c: _ircot(q + " " + HINT, d, c)
    P.rag = lambda q, d, abstain=False: _rag(q, d, True)
    for name, spec in AG.SPECS.items():
        b = spec.build
        spec.build = (lambda b_: (lambda ctx, q: b_(ctx, q.rstrip() + " " + HINT)))(b)


def cfg_for(args, gold_removed: bool):
    return {
        "exp": "e5_abst2x2", "out_dir": args.out, "batch": 256, "seed": 0,
        "abstain_prompt": args.arm == "with", "suffix": "_abst" if args.arm == "with" else "",
        "data": {"datasets": ["oversearchqa"] if not gold_removed else ["nq", "popqa"], "n": 300, "n_oversearch": None, "seed": 0},
        "retriever": {"kind": "e5", "name": "e5", "index": args.index, "corpus": args.corpus, "gold_removed": gold_removed,
                      "flat_index": args.flat, "cache": args.cache},
        "models": [
            {"tag": "qwen2.5-7b-it", "hf": "Qwen/Qwen2.5-7B-Instruct", "methods": ["closed_book", "single_rag", "prompted_searchr1", "ircot"]},
            {"tag": "searchr1-7b", "hf": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo", "methods": ["searchr1"]},
            {"tag": "r1searcher-7b", "hf": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL", "methods": ["r1searcher"]},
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
    a = ap.parse_args()
    if a.arm == "with":
        patch_all()
    for gr in (False, True):
        # isolate=False keeps the monkey-patch in this process (one model loaded at a time)
        run_config(copy.deepcopy(cfg_for(a, gr)), isolate=False)
